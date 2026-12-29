#!/usr/bin/env python3
"""Web run controller for the AutoRace live panel.

Pure standard-library Python (no ROS imports) so it can be unit-tested offline.
It starts/stops the blackbox recorder and calls web_robot.py for the actual
ArduPilot/mission services.

Run directory: <runs_dir>/run_YYYYMMDD_HHMMSS/
  samples.csv, events.csv, frames/   - blackbox recording
  mission_run.log                    - mission stdout (if launched here / copied)
  blackbox.log                       - recorder stdout/stderr
  run.json                           - metadata + timings
  summary.txt                        - analyze_run_timing.py report
  READY                              - marker for the local watcher / agent
"""
import hashlib
import json
import os
import shlex
import shutil
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path


def md5_file(path):
    try:
        h = hashlib.md5()
        with open(path, 'rb') as f:
            for chunk in iter(lambda: f.read(1 << 20), b''):
                h.update(chunk)
        return h.hexdigest()
    except Exception:
        return None


class WebController:
    def __init__(self, base_dir='/home/orangepi/autorace_ws',
                 runs_dir='/home/orangepi/autorace_runs',
                 blackbox_script=None, robot_script=None, analyzer_script=None,
                 python=None, tmux='tmux', log=None, mission_launch=True,
                 restart_on_start=True):
        # START from the web panel restarts both robocar_runtime and mission:
        # this resets AP odometry continuity (so a hand-placed robot never fails
        # with 'Discontinuous AP pose') and gives mission a clean state.
        self.restart_on_start = bool(restart_on_start) and bool(tmux) and bool(mission_launch)
        self.base = Path(os.path.expanduser(str(base_dir)))
        self.runs = Path(os.path.expanduser(str(runs_dir)))
        self.runs.mkdir(parents=True, exist_ok=True)
        self.blackbox = Path(blackbox_script) if blackbox_script else self.base / 'blackbox.py'
        self.robot = Path(robot_script) if robot_script else self.base / 'web_robot.py'
        self.analyzer = Path(analyzer_script) if analyzer_script else self.base / 'analyze_run_timing.py'
        self.python = python or sys.executable
        self.tmux = tmux
        self.mission_launch = bool(mission_launch)
        self._log = log or (lambda msg: None)
        self.lock = threading.RLock()
        self.cancel_event = threading.Event()
        self.state = 'idle'          # idle | starting | running | stopping | error
        self.run_id = None
        self.run_dir = None
        self.run = {}
        self.proc = None
        self._bb_log = None
        self.started_wall = None
        self.stopped_wall = None
        self.message = ''
        self.respect_light = True
        self.last_run = None
        self._load_last_run()

    # ----------------------------------------------------------------- utils
    def log(self, msg):
        self._log(msg)

    def _sleep_cancel(self, seconds):
        """Sleep in small steps; returns False when STOP/cancel was requested."""
        end = time.monotonic() + float(seconds)
        while time.monotonic() < end:
            if self.cancel_event.is_set():
                return False
            time.sleep(min(0.1, max(0.0, end - time.monotonic())))
        return not self.cancel_event.is_set()

    def _env(self):
        env = os.environ.copy()
        env.setdefault('ROS_DOMAIN_ID', '14')
        env.setdefault('ROS_AUTOMATIC_DISCOVERY_RANGE', 'LOCALHOST')
        env.pop('ROS_STATIC_PEERS', None)
        env.pop('ROS_DISCOVERY_SERVER', None)
        return env

    def _write_json(self, path, obj):
        tmp = Path(str(path) + '.tmp')
        tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding='utf-8')
        os.replace(tmp, path)

    def _load_last_run(self):
        p = self.runs / 'last_run.json'
        try:
            self.last_run = json.loads(p.read_text(encoding='utf-8'))
            self.last_run.setdefault('summary', '')
        except Exception:
            self.last_run = None

    def _new_run_dir(self):
        base = time.strftime('run_%Y%m%d_%H%M%S')
        name = base
        i = 2
        while (self.runs / name).exists():
            name = f'{base}_{i}'
            i += 1
        d = self.runs / name
        d.mkdir(parents=True, exist_ok=False)
        return name, d

    def _config_md5(self):
        names = ['mission.py', 'perception.py', 'params_robot.yaml',
                 'live_view.py', 'web_robot.py', 'blackbox.py']
        out = {}
        for name in names:
            for d in (self.base, self.base / 'src' / 'robocar_autorace' / 'config',
                      self.base / 'src' / 'robocar_autorace' / 'scripts'):
                p = d / name
                if p.is_file():
                    out[name] = md5_file(p)
                    break
        return out

    # ------------------------------------------------------------- recording
    def _start_blackbox(self, run_dir):
        log_path = run_dir / 'blackbox.log'
        self._bb_log = open(log_path, 'w', encoding='utf-8')
        cmd = [self.python, str(self.blackbox), '--run-dir', str(run_dir),
               '--frames', '2', '--image-topic', '/perception/debug_image']
        kw = dict(cwd=str(self.base), env=self._env(),
                  stdout=self._bb_log, stderr=subprocess.STDOUT)
        if os.name != 'nt':
            kw['start_new_session'] = True
        self.proc = subprocess.Popen(cmd, **kw)
        self.log(f'blackbox started pid={self.proc.pid} -> {run_dir}')
        time.sleep(0.25)
        if self.proc.poll() is not None:
            raise RuntimeError(f'blackbox exited immediately ({self.proc.returncode}); '
                               f'see {log_path}')

    def _stop_blackbox(self, timeout=4.0):
        p = self.proc
        self.proc = None
        if p is not None and p.poll() is None:
            try:
                p.terminate()
            except Exception:
                pass
            end = time.monotonic() + timeout
            while p.poll() is None and time.monotonic() < end:
                time.sleep(0.05)
            if p.poll() is None:
                try:
                    p.kill()
                except Exception:
                    pass
                try:
                    p.wait(timeout=1.0)
                except Exception:
                    pass
        if self._bb_log is not None:
            try:
                self._bb_log.flush()
                self._bb_log.close()
            except Exception:
                pass
            self._bb_log = None

    # --------------------------------------------------------------- mission
    def _mission_tmux_exists(self):
        if not self.tmux or shutil.which(self.tmux) is None:
            return False
        try:
            r = subprocess.run([self.tmux, 'has-session', '-t', 'autorace_mission'],
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                               timeout=3.0)
            return r.returncode == 0
        except Exception:
            return False

    def _kill_mission_tmux(self):
        if not self.tmux or shutil.which(self.tmux) is None:
            return
        try:
            subprocess.run([self.tmux, 'kill-session', '-t', 'autorace_mission'],
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                           timeout=3.0)
        except Exception:
            pass

    def _launch_mission_tmux(self, run_dir):
        if not self.mission_launch or not self.tmux or shutil.which(self.tmux) is None:
            return False
        base = shlex.quote(str(self.base))
        log = shlex.quote(str(run_dir / 'mission_run.log'))
        env_sh = shlex.quote(str(self.base / 'env_autorace.sh'))
        cmd = (f'cd {base} || exit 1; '
               f'export ROS_DOMAIN_ID=14 ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST; '
               f'unset ROS_STATIC_PEERS ROS_DISCOVERY_SERVER; '
               f'source {env_sh}; '
               f'exec ros2 launch robocar_autorace robot.launch.py '
               f'perception:=false start_mode:=service level:=4 record:=true '
               f'2>&1 | tee {log}')
        try:
            subprocess.run([self.tmux, 'set-option', '-g', 'default-shell', '/bin/bash'],
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=3.0)
            subprocess.run([self.tmux, 'new-session', '-d', '-s', 'autorace_mission', cmd],
                           cwd=str(self.base), stdout=subprocess.DEVNULL,
                           stderr=subprocess.DEVNULL, timeout=5.0)
            self.log('mission tmux started')
            time.sleep(2.5)
            alive = self._mission_tmux_exists()
            if not alive:
                self.log('mission process exited immediately after launch')
            return alive
        except Exception as exc:
            self.log(f'launch mission failed: {exc}')
            return False

    def _ensure_mission(self, run_dir):
        if self._mission_tmux_exists():
            return False
        return self._launch_mission_tmux(run_dir)

    def _kill_runtime_tmux(self):
        if not self.tmux or shutil.which(self.tmux) is None:
            return
        try:
            subprocess.run([self.tmux, 'kill-session', '-t', 'robocar_runtime'],
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                           timeout=3.0)
        except Exception:
            pass

    def _launch_runtime_tmux(self):
        if not self.tmux or shutil.which(self.tmux) is None:
            return False
        env_sh = shlex.quote(str(self.base / 'env_autorace.sh'))
        cmd = (f'export ROS_DOMAIN_ID=14 ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST; '
               f'unset ROS_STATIC_PEERS ROS_DISCOVERY_SERVER; '
               f'source {env_sh}; '
               f'exec ros2 launch robocar_runtime bringup.launch.py '
               f'ap_estimator_verified:=true')
        try:
            subprocess.run([self.tmux, 'set-option', '-g', 'default-shell', '/bin/bash'],
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=3.0)
            subprocess.run([self.tmux, 'new-session', '-d', '-s', 'robocar_runtime', cmd],
                           cwd=str(self.base), stdout=subprocess.DEVNULL,
                           stderr=subprocess.DEVNULL, timeout=5.0)
            self.log('robocar_runtime tmux restarted')
            return True
        except Exception as exc:
            self.log(f'restart robocar_runtime failed: {exc}')
            return False

    def _restart_stack_for_start(self, run_dir):
        """Restart runtime (fresh /odom continuity) and mission (fresh state).
        Returns True only if mission is alive after launch; sleeps are
        cancelable so STOP is not blocked behind a failed start."""
        self._kill_runtime_tmux()
        if not self._sleep_cancel(0.8):
            return False
        self._launch_runtime_tmux()
        if not self._sleep_cancel(3.5):
            return False
        self._kill_mission_tmux()
        if not self._sleep_cancel(1.0):
            return False
        ok = self._launch_mission_tmux(run_dir)
        if not ok:
            return False
        if not self._sleep_cancel(2.0):
            return False
        return self._mission_tmux_exists()

    def _call_robot(self, args, timeout=20.0):
        cmd = [self.python, str(self.robot)] + list(args)
        try:
            r = subprocess.run(cmd, cwd=str(self.base), env=self._env(),
                               capture_output=True, text=True, timeout=timeout)
        except subprocess.TimeoutExpired:
            return {'ok': False, 'error': f'web_robot timeout ({timeout:.0f} s)'}
        out = (r.stdout or '').strip().splitlines()
        err = (r.stderr or '').strip()
        data = None
        for line in reversed(out):
            line = line.strip()
            if line.startswith('{') and line.endswith('}'):
                try:
                    data = json.loads(line)
                    break
                except Exception:
                    pass
        if data is None:
            return {'ok': False, 'error': (err or '\n'.join(out) or
                                           f'web_robot exit {r.returncode}')[:1200]}
        if err and data.get('ok'):
            data.setdefault('log', err[-800:])
        if not data.get('ok') and not data.get('error'):
            data['error'] = (err or '\n'.join(out))[-1200:]
        return data

    def _robot_start(self, respect_light):
        args = ['start'] + (['--respect-light'] if respect_light else [])
        return self._call_robot(args, timeout=20.0)

    def _robot_stop(self, keep_armed):
        args = ['stop'] + (['--keep-armed'] if keep_armed else [])
        return self._call_robot(args, timeout=15.0)

    # ---------------------------------------------------------------- public
    def snapshot(self):
        # Status must answer even while start() holds the lock for retries:
        # a busy lock returns the last known state instead of hanging the page.
        if not self.lock.acquire(timeout=1.0):
            return {'state': self.state, 'busy': True, 'run_id': self.run_id,
                    'message': self.message, 'last_run': self.last_run}
        try:
            now = time.time()
            elapsed = None
            if self.started_wall is not None:
                end = self.stopped_wall if self.stopped_wall is not None else now
                if self.state in ('running', 'stopping', 'starting'):
                    elapsed = end - self.started_wall
                elif self.state == 'idle' and self.stopped_wall is not None:
                    elapsed = self.stopped_wall - self.started_wall
            return {
                'state': self.state,
                'recording': self.state in ('starting', 'running', 'stopping'),
                'run_id': self.run_id,
                'run_dir': str(self.run_dir) if self.run_dir else None,
                'started_wall': self.started_wall,
                'stopped_wall': self.stopped_wall,
                'elapsed': elapsed,
                'respect_light': self.respect_light,
                'message': self.message,
                'last_run': self.last_run,
            }
        finally:
            self.lock.release()

    def start(self, respect_light=True):
        with self.lock:
            if self.state in ('starting', 'running', 'stopping'):
                res = self.snapshot()
                res.update(ok=False, error='already running')
                return res
            self.respect_light = bool(respect_light)
            run_id, run_dir = self._new_run_dir()
            self.run_id = run_id
            self.run_dir = run_dir
            self.started_wall = time.time()
            self.stopped_wall = None
            self.run = {
                'run_id': run_id,
                'phase': 'starting',
                'started_wall': self.started_wall,
                'respect_light': self.respect_light,
                'md5': self._config_md5(),
            }
            self._write_json(run_dir / 'run.json', self.run)
            self.state = 'starting'
            self.message = 'запуск...'
            self.cancel_event.clear()
            launched_here = False
            try:
                if self.restart_on_start:
                    self.message = 'перезапуск runtime и mission...'
                    self._robot_stop(False)      # best effort: disarm/Hold first
                    if self.cancel_event.is_set():
                        raise RuntimeError('start cancelled')
                    launched_here = self._restart_stack_for_start(run_dir)
                    if not launched_here:
                        raise RuntimeError('mission не запустилась (см. mission_run.log); '
                                           'СТАРТ отменён, робот не армится')
                self._start_blackbox(run_dir)
            except Exception as exc:
                self._stop_blackbox()
                self._robot_stop(False)          # failed start: leave robot safe/disarmed
                self.state = 'error'
                self.message = f'ошибка старта: {exc}'
                self.run.update(phase='error', error=str(exc), stopped_wall=time.time())
                self._write_json(run_dir / 'run.json', self.run)
                res = self.snapshot()
                res.update(ok=False, error=str(exc))
                return res
            if not self.restart_on_start:
                launched_here = self._ensure_mission(run_dir)
            robot = self._robot_start(self.respect_light)
            # At most two quick retries; fail fast if mission/runtime is really down.
            for _ in range(2):
                if robot.get('ok') or self.cancel_event.is_set():
                    break
                err_s = str(robot.get('error', '')).lower()
                if not any(tok in err_s for tok in ('unavailable', 'timeout',
                                                    'no response', 'not ready')):
                    break
                if not self._sleep_cancel(1.0):
                    break
                robot = self._robot_start(self.respect_light)
            if not robot.get('ok') and launched_here and not self.cancel_event.is_set():
                if self._sleep_cancel(1.0):
                    robot = self._robot_start(self.respect_light)
            if not robot.get('ok') and 'unavailable' in str(robot.get('error', '')):
                # a stale tmux session without live services: restart mission once
                self._kill_mission_tmux()
                self._launch_mission_tmux(run_dir)
                robot = self._robot_start(self.respect_light)
            if not robot.get('ok'):
                err = robot.get('error') or 'start failed'
                self.log(f'start failed: {err}')
                self._stop_blackbox()
                self._robot_stop(False)       # failed start: leave robot safe/disarmed
                self.state = 'error'
                self.message = f'ошибка старта: {err}'
                self.run.update(phase='error', error=err, stopped_wall=time.time(),
                                robot=robot)
                self._write_json(run_dir / 'run.json', self.run)
                res = self.snapshot()
                res.update(ok=False, error=err)
                return res
            self.state = 'running'
            self.message = 'едет'
            self.run.update(phase='running', robot=robot)
            self._write_json(run_dir / 'run.json', self.run)
            res = self.snapshot()
            res.update(ok=True, robot=robot)
            return res

    def _finalize_run(self, run_dir):
        summary = ''
        if self.analyzer.is_file():
            try:
                r = subprocess.run([self.python, str(self.analyzer), str(run_dir)],
                                   cwd=str(self.base), env=self._env(),
                                   capture_output=True, text=True, timeout=20.0)
                summary = ((r.stdout or '') + ('\n' + (r.stderr or '') if r.stderr else '')).strip()
            except Exception as exc:
                summary = f'analyze failed: {exc}'
        if not summary:
            summary = 'analyze_run_timing.py did not produce output\n'
        (run_dir / 'summary.txt').write_text(summary + '\n', encoding='utf-8')
        # copy the shared mission log too, if this mission was launched earlier
        shared = self.base / 'mission_run.log'
        target = run_dir / 'mission_run.log'
        if shared.is_file() and not target.exists():
            try:
                shutil.copy2(shared, target)
            except Exception:
                pass
        return summary

    def stop(self, disarm=False):
        # Wake any in-progress start() (cancelable sleeps/retries) before
        # waiting for the lock, so STOP is never stuck behind a failed START.
        self.cancel_event.set()
        if not self.lock.acquire(timeout=3.0):
            # A stuck start() must not block STOP: send the robot stop directly.
            robot = self._robot_stop(keep_armed=not disarm)
            res = self.snapshot()
            res.update(ok=bool(robot.get('ok')), robot=robot,
                       warning='lock busy: robot stop sent without state update')
            if not robot.get('ok'):
                res['error'] = robot.get('error') or 'robot stop failed'
            return res
        try:
            run_dir = self.run_dir
            active = self.state in ('starting', 'running', 'stopping') and run_dir is not None
            if self.state == 'stopping':
                res = self.snapshot()
                res.update(ok=False, error='already stopping')
                return res
            self.state = 'stopping' if active else self.state
            self.message = 'остановка...'
            robot = self._robot_stop(keep_armed=not disarm)
            self._stop_blackbox()
            if active:
                self.stopped_wall = time.time()
                summary = self._finalize_run(run_dir)
                self.run.update(phase='complete', stopped_wall=self.stopped_wall,
                                duration=self.stopped_wall - (self.started_wall or self.stopped_wall),
                                robot=robot, disarm=bool(disarm))
                self._write_json(run_dir / 'run.json', self.run)
                (run_dir / 'READY').write_text(
                    f'{self.run_id}\n{self.stopped_wall:.3f}\n{run_dir}\n', encoding='utf-8')
                last = {
                    'run_id': self.run_id,
                    'run_dir': str(run_dir),
                    'started_wall': self.started_wall,
                    'stopped_wall': self.stopped_wall,
                    'duration': self.run.get('duration'),
                    'respect_light': self.respect_light,
                    'summary': summary,
                }
                self._write_json(self.runs / 'last_run.json', last)
                self.last_run = last
                self.state = 'idle'
                self.message = 'остановлен, прогон сохранён' if robot.get('ok') else \
                    f'остановлен (ошибка stop: {robot.get("error", "?")})'
            else:
                self.state = 'idle'
                self.message = 'остановлен' if robot.get('ok') else \
                    f'ошибка stop: {robot.get("error", "?")}'
            res = self.snapshot()
            res.update(ok=bool(robot.get('ok')), robot=robot)
            if not robot.get('ok'):
                res['error'] = robot.get('error') or 'robot stop failed'
            return res
        finally:
            self.lock.release()

    def disarm(self):
        return self.stop(disarm=True)

    def close(self):
        with self.lock:
            self._stop_blackbox()
