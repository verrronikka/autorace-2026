#!/usr/bin/env python3
"""Live annotated view of camera, lane estimates and lidar obstacles.

Serves an HTML page on http://<robot>:8080/ ; overwrites frame.jpg, debug.jpg
and status.txt (no video recording).
"""
import argparse
import http.server
import json
import math
import os
import socketserver
import sys
import threading
import time
import urllib.parse
from collections import deque
from pathlib import Path

import cv2
import numpy as np
import yaml
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, DurabilityPolicy, qos_profile_sensor_data
from sensor_msgs.msg import Image, LaserScan
from nav_msgs.msg import Odometry
from geometry_msgs.msg import TwistStamped
from std_msgs.msg import Float64MultiArray, String
from ardupilot_msgs.msg import Status

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))
from web_control import WebController
from web_ui import INDEX_HTML

PARAMS_FILE = '/home/orangepi/autorace_ws/src/robocar_autorace/config/params_robot.yaml'


def rpy_to_mat(r, p, y):
    cr, sr = math.cos(r), math.sin(r)
    cp, sp = math.cos(p), math.sin(p)
    cy, sy = math.cos(y), math.sin(y)
    return np.array([
        [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
        [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
        [-sp, cp * sr, cp * cr]])


def arc_at(c, d):
    cx, cy, r = c
    dist = math.hypot(cx, cy)
    if dist < 1e-9:
        return (d, 0.0, 1.0, 0.0, 0.0, 1.0)
    ux, uy = -cx / dist, -cy / dist
    a = (r * r - d * d + dist * dist) / (2.0 * dist)
    h2 = r * r - a * a
    if h2 < 0.0:
        return None
    h = math.sqrt(h2)
    mx, my = cx + a * ux, cy + a * uy
    left = cy > 0
    th0 = math.atan2(-cy, -cx)
    best = None
    for px, py in ((mx - h * uy, my + h * ux), (mx + h * uy, my - h * ux)):
        fwd = math.atan2(math.sin(math.atan2(py - cy, px - cx) - th0),
                         math.cos(math.atan2(py - cy, px - cx) - th0))
        if (left and fwd >= 0) or ((not left) and fwd <= 0):
            if best is None or abs(fwd) < abs(best[0]):
                best = (fwd, px, py)
    if best is None:
        return None
    _, px, py = best
    ux2, uy2 = (px - cx) / r, (py - cy) / r
    if left:
        tx, ty = -uy2, ux2
    else:
        tx, ty = uy2, -ux2
    return (px, py, tx, ty, -ty, tx)


class Live(Node):
    def __init__(self, out: Path, host: str, port: int,
                 autorace_dir: str = '/home/orangepi/autorace_ws',
                 runs_dir: str = '/home/orangepi/autorace_runs'):
        super().__init__('live_view')
        self.out = out
        self.out.mkdir(parents=True, exist_ok=True)
        self.host = host
        self.port = port
        self.lock = threading.Lock()
        self.raw = None
        self.debug = None
        self.lane = None
        self.lane_t = 0.0
        self.obs = []
        self.light = []
        self.light_t = 0.0
        self.land = []
        self.land_t = 0.0
        self.state = ''
        self.state_t = 0.0
        self.event = ''
        self.event_t = 0.0
        self.status = None
        self.status_t = 0.0
        self.odom = None
        self.odom_t = 0.0
        self.cmd = None
        self.cmd_t = 0.0
        self.last_render = 0.0
        self.frame_count = 0
        self.events = deque(maxlen=80)
        self.hist = deque(maxlen=400)
        self.trail = deque(maxlen=1500)
        self._last_trail_xy = None
        self._last_trail_t = 0.0
        self.ctl = WebController(base_dir=autorace_dir, runs_dir=runs_dir,
                                 log=lambda m: self.get_logger().info(f'web_ctl: {m}'))
        self.load_calib()
        sensor = qos_profile_sensor_data
        reliable = QoSProfile(depth=5, reliability=ReliabilityPolicy.RELIABLE,
                              durability=DurabilityPolicy.VOLATILE)
        latch = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE,
                           durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.create_subscription(Image, '/camera/image_raw', self.on_raw, sensor)
        self.create_subscription(Image, '/perception/debug_image', self.on_debug, sensor)
        self.create_subscription(Float64MultiArray, '/perception/lane', self.on_lane, reliable)
        self.create_subscription(Float64MultiArray, '/perception/obstacles', self.on_obs, reliable)
        self.create_subscription(Float64MultiArray, '/perception/light', self.on_light, reliable)
        self.create_subscription(Float64MultiArray, '/perception/landmarks', self.on_land, reliable)
        self.create_subscription(String, '/mission/state', self.on_state, latch)
        self.create_subscription(String, '/mission/event', self.on_event, reliable)
        self.create_subscription(Status, '/ap/status', self.on_status, sensor)
        self.create_subscription(Odometry, '/odom', self.on_odom, reliable)
        self.create_subscription(TwistStamped, '/cmd_vel', self.on_cmd, reliable)
        self.create_timer(0.1, self.render)
        self.create_timer(0.2, self.telemetry_tick)
        self.write_index()
        threading.Thread(target=self.serve_http, daemon=True).start()
        self.get_logger().info(f'live view: http://{host}:{port}/ output={out}')

    def load_calib(self):
        try:
            p = yaml.safe_load(open(PARAMS_FILE))['/perception']['ros__parameters']
            k = p['fallback_camera_k']
            d = p['fallback_camera_d']
            self.K = np.array([[k[0], 0, k[2]], [0, k[1], k[3]], [0, 0, 1]], float)
            self.k1, self.k2 = float(d[0]), float(d[1])
            self.cam_xyz = np.array(p['fallback_camera_xyz'], float)
            r, pi, y = [float(v) for v in p['fallback_camera_rpy']]
            self.R_base_opt = rpy_to_mat(r, pi, y) @ rpy_to_mat(-math.pi / 2, 0, -math.pi / 2)
            self.get_logger().info(f'live view: camera xyz={self.cam_xyz.tolist()} rpy={[r,pi,y]}')
        except Exception as exc:
            self.get_logger().error(f'calib load failed: {exc}')
            self.K = np.array([[256.6376, 0, 307.8138], [0, 256.7958, 213.5759], [0, 0, 1]], float)
            self.k1, self.k2 = -0.0284638, 0.0736819
            self.cam_xyz = np.array([0.0373, -0.0119, 0.0896])
            self.R_base_opt = rpy_to_mat(-0.01615, 0.05866, -0.02742) @ rpy_to_mat(-math.pi / 2, 0, -math.pi / 2)

    def project(self, P):
        Pc = self.R_base_opt.T @ (np.array(P, float) - self.cam_xyz)
        if Pc[2] <= 0.02:
            return None
        xn, yn = Pc[0] / Pc[2], Pc[1] / Pc[2]
        r2 = xn * xn + yn * yn
        fr = 1.0 + self.k1 * r2 + self.k2 * r2 * r2
        u = self.K[0, 0] * xn * fr + self.K[0, 2]
        v = self.K[1, 1] * yn * fr + self.K[1, 2]
        return (int(round(u)), int(round(v))) if 0 <= u < 2000 and 0 <= v < 2000 else None

    def decode(self, msg):
        raw = np.frombuffer(msg.data, dtype=np.uint8)
        c = 3 if msg.encoding in ('rgb8', 'bgr8') else 1
        arr = raw.reshape(msg.height, msg.step)[:, :msg.width * c].reshape(msg.height, msg.width, c)
        if c == 1:
            arr = cv2.cvtColor(arr[:, :, 0], cv2.COLOR_GRAY2BGR)
        elif msg.encoding == 'rgb8':
            arr = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
        return arr.copy()

    def on_raw(self, msg):
        try:
            self.raw = self.decode(msg)
        except Exception:
            pass

    def on_debug(self, msg):
        try:
            self.debug = self.decode(msg)
        except Exception:
            pass

    def on_lane(self, msg):
        if len(msg.data) >= 12:
            self.lane = list(msg.data)
            self.lane_t = time.monotonic()

    def on_obs(self, msg):
        d = msg.data
        self.obs = [d[i:i + 8] for i in range(0, len(d) - 7, 8)]

    def on_light(self, msg):
        self.light = list(msg.data)
        self.light_t = time.monotonic()

    def on_land(self, msg):
        self.land = list(msg.data)
        self.land_t = time.monotonic()

    def on_state(self, msg):
        st = msg.data
        prev = self.state
        if st != prev and st in ('WAIT_GREEN', 'ACCEL') and prev in ('IDLE', 'DONE', ''):
            self.trail.clear()
            self._last_trail_xy = None
        self.state = st
        self.state_t = time.monotonic()

    def on_event(self, msg):
        now = time.time()
        self.event = msg.data
        self.event_t = time.monotonic()
        tstr = time.strftime('%H:%M:%S', time.localtime(now)) + f'.{int((now % 1) * 1000):03d}'
        self.events.append({'t': now, 't_str': tstr, 'text': msg.data})

    def on_status(self, msg):
        self.status = msg
        self.status_t = time.monotonic()

    def on_odom(self, msg):
        self.odom = msg
        self.odom_t = time.monotonic()
        p = msg.pose.pose.position
        now = time.monotonic()
        if self._last_trail_xy is None or now - self._last_trail_t > 0.25 or \
                math.hypot(p.x - self._last_trail_xy[0], p.y - self._last_trail_xy[1]) > 0.04:
            self.trail.append([round(p.x, 3), round(p.y, 3)])
            self._last_trail_xy = (p.x, p.y)
            self._last_trail_t = now

    def on_cmd(self, msg):
        self.cmd = msg
        self.cmd_t = time.monotonic()

    def telemetry_tick(self):
        now = time.time()
        speed = 0.0
        if self.odom is not None:
            tw = self.odom.twist.twist
            speed = math.hypot(tw.linear.x, tw.linear.y)
        cmd_v = self.cmd.twist.linear.x if self.cmd is not None else None
        e = psi = kappa = None
        if self.lane is not None and len(self.lane) >= 9:
            e, psi, kappa = self.lane[2], self.lane[3], self.lane[4]
        obs_r = None
        for cl in self.obs:
            if len(cl) >= 4 and cl[3] >= 3:
                r = cl[1]
                if math.isfinite(r) and (obs_r is None or r < obs_r):
                    obs_r = r
        row = {'t': round(now, 3),
               'v': round(float(speed), 3),
               'cmd': round(float(cmd_v), 3) if cmd_v is not None else None,
               'e': round(float(e), 3) if e is not None else None,
               'psi': round(float(psi), 3) if psi is not None else None,
               'k': round(float(kappa), 3) if kappa is not None else None,
               'obs': round(float(obs_r), 3) if obs_r is not None else None}
        self.hist.append(row)

    def status_json(self):
        now_mono = time.monotonic()
        s = self.status
        ap = {'mode': int(s.mode), 'armed': bool(s.armed), 'flying': bool(s.flying),
              'failsafe': [int(v) for v in s.failsafe]} if s is not None else {}
        od = {}
        if self.odom is not None:
            p = self.odom.pose.pose.position
            q = self.odom.pose.pose.orientation
            tw = self.odom.twist.twist
            try:
                yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
            except Exception:
                yaw = 0.0
            od = {'x': round(p.x, 3), 'y': round(p.y, 3), 'yaw': round(yaw, 3),
                  'vx': round(tw.linear.x, 3), 'vy': round(tw.linear.y, 3),
                  'wz': round(tw.angular.z, 3), 'age': round(now_mono - self.odom_t, 2)}
        cmd = {}
        if self.cmd is not None:
            cmd = {'v': round(self.cmd.twist.linear.x, 3),
                   'w': round(self.cmd.twist.angular.z, 3),
                   'age': round(now_mono - self.cmd_t, 2)}
        lane = {}
        if self.lane is not None and len(self.lane) >= 12:
            d = self.lane
            age = round(now_mono - self.lane_t, 2)
            lane = {'valid': bool(d[0] >= 0.5 and age < 1.0), 'ok': float(d[0]),
                    'conf': round(float(d[1]), 2), 'e': round(float(d[2]), 3),
                    'psi': round(float(d[3]), 3), 'kappa': round(float(d[4]), 3),
                    'quality': round(float(d[5]), 2), 'width': round(float(d[6]), 2),
                    'okL': bool(d[7] >= 0.5), 'okR': bool(d[8] >= 0.5),
                    'age': age}
        lm = [float(v) for v in self.land[:6]] if len(self.land) >= 6 else []
        landmarks = {'stop': lm[0], 'check': lm[1], 'brake': lm[2], 'gap': lm[3],
                     'blue': lm[4], 'shield': lm[5]} if lm else {}
        if len(self.land) >= 10:
            landmarks['shield_seen'] = round(float(self.land[6]), 2)
            landmarks['shield_stop'] = bool(self.land[7] >= 0.5)
            landmarks['shield_px'] = [round(float(self.land[8]), 1),
                                          round(float(self.land[9]), 1)]
        light = {}
        if len(self.light) >= 2:
            light = {'state': int(round(self.light[0])), 'conf': round(float(self.light[1]), 2),
                     'age': round(now_mono - self.light_t, 2)}
        obs = []
        for cl in self.obs:
            if len(cl) < 4:
                continue
            try:
                b, r, w, n = float(cl[0]), float(cl[1]), float(cl[2]), float(cl[3])
            except Exception:
                continue
            if not (math.isfinite(b) and math.isfinite(r)) or r > 3.0 or abs(b) > 1.6:
                continue
            span = None
            if len(cl) >= 8:
                try:
                    b1, r1, b2, r2 = [float(v) for v in cl[4:8]]
                    x1, y1 = r1 * math.cos(b1), r1 * math.sin(b1)
                    x2, y2 = r2 * math.cos(b2), r2 * math.sin(b2)
                    span = round(math.hypot(x2 - x1, y2 - y1), 3)
                except Exception:
                    pass
            kind = 'WIDE'
            if n >= 3 and w < 0.45:
                kind = 'BLOCK'
            if r < 0.35 and abs(b) < 0.45:
                kind = 'NEAR'
            obs.append({'bearing_deg': round(math.degrees(b), 0), 'range': round(r, 2),
                        'width': round(w, 2), 'points': int(n), 'span': span,
                        'x': round(r * math.cos(b), 2), 'y': round(r * math.sin(b), 2),
                        'kind': kind})
        obs.sort(key=lambda o: o['range'])
        events = list(self.events)[-40:]
        return {
            't': time.time(),
            'mission': self.state,
            'event': self.event,
            'events': events,
            'ap': ap,
            'odom': od,
            'cmd': cmd,
            'lane': lane,
            'landmarks': landmarks,
            'light': light,
            'obstacles': obs,
            'history': list(self.hist),
            'trail': list(self.trail),
            'control': self.ctl.snapshot(),
        }

    def render(self):
        now = time.monotonic()
        if now - self.last_render < 0.1 or self.raw is None:
            return
        self.last_render = now
        img = self.raw.copy()
        h, w = img.shape[:2]
        # lane overlay
        lane = self.lane
        lane_notes = []
        if lane is not None and len(lane) >= 12 and now - self.lane_t < 1.0:
            ok, conf, e, psi, kappa, quality, width, okL, okR = lane[:9]
            ok = opened = float(ok)
            c = (lane[9], lane[10], lane[11])
            col_c = (255, 180, 0)
            col_l = (0, 220, 255) if okL >= 0.5 else (120, 120, 120)
            col_r = (255, 255, 255) if okR >= 0.5 else (120, 120, 120)
            pts_c, pts_l, pts_r = [], [], []
            for d in np.arange(0.15, 1.05, 0.04):
                st = arc_at(c, float(d))
                if st is None:
                    continue
                px, py, tx, ty, nx, ny = st
                pc = self.project([px, py, 0.0])
                pl = self.project([px + 0.5 * width * nx, py + 0.5 * width * ny, 0.0])
                pr = self.project([px - 0.5 * width * nx, py - 0.5 * width * ny, 0.0])
                if pc: pts_c.append(pc)
                if pl: pts_l.append(pl)
                if pr: pts_r.append(pr)
            for pts, col in ((pts_c, col_c), (pts_l, col_l), (pts_r, col_r)):
                for a, b in zip(pts, pts[1:]):
                    cv2.line(img, a, b, col, 2, cv2.LINE_AA)
            dl = 0.5 * width + e
            dr = 0.5 * width - e
            lane_notes.append(f'LANE ok={int(ok)} okL={int(okL>=0.5)} okR={int(okR>=0.5)} '
                              f'conf={conf:.2f} q={quality:.2f} width={width:.2f}m e={e:+.2f}m '
                              f'L={dl:.2f}m R={dr:.2f}m psi={psi:+.2f} k={kappa:+.2f}')
            if ok < 0.5:
                lane_notes[0] += '  [LANE LOST]'
        else:
            lane_notes.append('LANE: no data')
        land_note = ''
        if self.land and len(self.land) >= 6:
            stop, check, brake, gap, blue, shield = self.land[:6]

            def lm(v):
                return f'{v:.2f}m' if v is not None and v > 0 else '-'
            land_note = (f'BARRIER shield={lm(shield)} stop={lm(stop)} check={lm(check)} '
                         f'brake={lm(brake)} blue={lm(blue)} gap={int(gap >= 0.5)}')
            if len(self.land) >= 10 and float(self.land[6]) > 0.0:
                land_note += ('  [shield STOP]' if float(self.land[7]) >= 0.5
                              else '  [shield seen, lane-gated: IGNORED]')
        # obstacles: the lidar cluster gives a face (two end points) + its width;
        # draw the segment between the ends, the centre and the width so the
        # measured size is visible (the obstacle avoidance uses the centre/width).
        obs_sorted = []
        for cl in self.obs:
            if len(cl) < 5:
                continue
            b, r, wdt, n = cl[:4]
            if not (math.isfinite(b) and math.isfinite(r)) or r > 2.2 or abs(b) > 1.25:
                continue
            ends = cl[4:8] if len(cl) >= 8 else None
            obs_sorted.append((r, b, wdt, n, ends))
        obs_sorted.sort()
        labels = []
        for r, b, wdt, n, ends in obs_sorted[:6]:
            kind = 'BLOCK' if (n >= 3 and wdt < 0.45) else 'WIDE'
            if r < 0.35 and abs(b) < 0.45:
                kind = 'NEAR/STOP'
            X, Y = r * math.cos(b), r * math.sin(b)
            col = (0, 0, 255) if kind == 'NEAR/STOP' else ((0, 180, 255) if kind == 'BLOCK' else (180, 180, 0))
            cx, cy, span = X, Y, None
            if ends is not None and all(math.isfinite(v) for v in ends):
                b1, r1, b2, r2 = ends
                x1, y1 = r1 * math.cos(b1), r1 * math.sin(b1)
                x2, y2 = r2 * math.cos(b2), r2 * math.sin(b2)
                cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
                span = math.hypot(x2 - x1, y2 - y1)
                p1 = self.project([x1, y1, 0.10])
                p2 = self.project([x2, y2, 0.10])
                if p1 is not None and p2 is not None:
                    cv2.line(img, p1, p2, col, 3, cv2.LINE_AA)
                    cv2.circle(img, p1, 3, col, -1, cv2.LINE_AA)
                    cv2.circle(img, p2, 3, col, -1, cv2.LINE_AA)
            p = self.project([cx, cy, 0.10])
            if p is not None:
                cv2.circle(img, p, 6, col, 2, cv2.LINE_AA)
                size = f'{r:.2f}m w={wdt:.2f}m' + (f' span={span:.2f}' if span is not None else '')
                cv2.putText(img, size, (p[0] + 8, p[1] - 6),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.40, col, 1, cv2.LINE_AA)
            labels.append(f'{kind} d={r:.2f}m b={math.degrees(b):+.0f}deg w={wdt:.2f}m n={int(n)}'
                          + (f' span={span:.2f}m' if span is not None else ''))
        # barrier shield marker: green square = confirmed shield in our lane
        # (a stop reason), red square = seen but ignored (outside the lane path)
        if self.land and len(self.land) >= 10 and now - self.land_t < 0.5:
            seen_d, stop_flag, su, sv = [float(v) for v in self.land[6:10]]
            if (seen_d > 0.0 and su >= 0.0 and sv >= 0.0
                    and math.isfinite(su) and math.isfinite(sv)):
                col = (0, 200, 0) if stop_flag >= 0.5 else (0, 0, 255)
                rr = 20
                p0 = (int(max(0, su - rr)), int(max(0, sv - rr)))
                p1 = (int(min(w - 1, su + rr)), int(min(h - 1, sv + rr)))
                cv2.rectangle(img, p0, p1, col, 3, cv2.LINE_AA)
                tag = 'BARRIER STOP' if stop_flag >= 0.5 else 'barrier ignored'
                cv2.putText(img, f'{tag} {seen_d:.2f}m',
                            (p0[0], max(14, p0[1] - 6)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 1, cv2.LINE_AA)
        # status bars
        s = self.status
        st = f'AP: mode={s.mode} armed={s.armed} flying={s.flying} fs={list(s.failsafe)}' if s else 'AP: no status'
        odom_v = ''
        if self.odom is not None:
            p = self.odom.pose.pose.position
            vx = self.odom.twist.twist.linear.x
            vy = self.odom.twist.twist.linear.y
            odom_v = f'odom x={p.x:+.2f} y={p.y:+.2f} v={math.hypot(vx,vy):.2f}m/s'
        cmdv = ''
        if self.cmd is not None:
            cmdv = f'cmd v={self.cmd.twist.linear.x:+.2f} w={self.cmd.twist.angular.z:+.2f}'
        light = ''
        if self.light:
            light = 'light=' + ','.join(f'{v:.1f}' for v in self.light[:2])
        lines = [
            f'mission={self.state}   {st}   {odom_v}   {cmdv}   {light}',
            lane_notes[0],
            land_note,
            '  '.join(labels[:2]),
            '  '.join(labels[2:4]),
        ]
        y = 0
        for i, line in enumerate(lines):
            if not line:
                continue
            (tw, th), _ = cv2.getTextSize(line, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
            cv2.rectangle(img, (0, y), (w, y + th + 8), (20, 20, 20), -1)
            cv2.putText(img, line, (6, y + th + 3), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                        (230, 230, 230), 1, cv2.LINE_AA)
            y += th + 8
        if self.event:
            cv2.rectangle(img, (0, h - 26), (w, h), (20, 20, 20), -1)
            cv2.putText(img, self.event[:95], (6, h - 7), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                        (0, 220, 255), 1, cv2.LINE_AA)
        self.frame_count += 1
        try:
            tmp = self.out / 'frame_tmp.jpg'
            cv2.imwrite(str(tmp), img, [int(cv2.IMWRITE_JPEG_QUALITY), 82])
            os.replace(tmp, self.out / 'frame.jpg')
            if self.debug is not None:
                dbg = self.debug
                if dbg.shape[1] > 900:
                    sc = 900.0 / dbg.shape[1]
                    dbg = cv2.resize(dbg, None, fx=sc, fy=sc, interpolation=cv2.INTER_AREA)
                tmp = self.out / 'debug_tmp.jpg'
                cv2.imwrite(str(tmp), dbg, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
                os.replace(tmp, self.out / 'debug.jpg')
            txt = '\n'.join(lines)
            (self.out / 'status.txt').write_text(txt, encoding='utf-8')
        except Exception as exc:
            self.get_logger().warning(f'render write failed: {exc}')

    def write_index(self):
        (self.out / 'index.html').write_text(INDEX_HTML, encoding='utf-8')

    def serve_http(self):
        directory = str(self.out)
        node = self

        class H(http.server.SimpleHTTPRequestHandler):
            def __init__(self, *a, **kw):
                super().__init__(*a, directory=directory, **kw)

            def log_message(self, *args):
                pass

            def _send_json(self, code, obj):
                data = json.dumps(obj, ensure_ascii=False).encode('utf-8')
                self.send_response(code)
                self.send_header('Content-Type', 'application/json; charset=utf-8')
                self.send_header('Cache-Control', 'no-store')
                self.send_header('Content-Length', str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self):
                path = urllib.parse.urlparse(self.path).path
                if path == '/api/status':
                    try:
                        self._send_json(200, node.status_json())
                    except Exception as exc:
                        self._send_json(500, {'error': str(exc)})
                    return
                if path == '/api/agents':
                    try:
                        import hashlib
                        p = Path(node.ctl.base) / 'AGENTS.md'
                        text = p.read_text(encoding='utf-8')
                        self._send_json(200, {
                            'md5': hashlib.md5(text.encode('utf-8')).hexdigest(),
                            'mtime': p.stat().st_mtime,
                            'lines': len(text.splitlines()),
                            'text': text,
                        })
                    except Exception as exc:
                        self._send_json(500, {'error': str(exc)})
                    return
                return super().do_GET()

            def do_POST(self):
                path = urllib.parse.urlparse(self.path).path
                try:
                    n = int(self.headers.get('Content-Length') or 0)
                    raw = self.rfile.read(n) if n > 0 else b'{}'
                    body = json.loads(raw.decode('utf-8') or '{}')
                except Exception as exc:
                    return self._send_json(400, {'ok': False, 'error': f'bad request: {exc}'})
                try:
                    if path == '/api/start':
                        res = node.ctl.start(bool(body.get('respect_light', True)))
                    elif path == '/api/stop':
                        res = node.ctl.stop(False)
                    elif path == '/api/disarm':
                        res = node.ctl.disarm()
                    else:
                        return self._send_json(404, {'ok': False, 'error': 'not found'})
                    out = dict(res)
                    out['ok'] = bool(res.get('ok', True))
                    out['status'] = node.status_json()
                    self._send_json(200, out)
                except Exception as exc:
                    node.get_logger().error(f'API {path} failed: {exc}')
                    self._send_json(500, {'ok': False, 'error': str(exc)})
        socketserver.ThreadingTCPServer.allow_reuse_address = True
        try:
            srv = socketserver.ThreadingTCPServer((self.host, self.port), H)
            srv.serve_forever()
        except Exception as exc:
            self.get_logger().error(f'http server failed: {exc}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default='/home/orangepi/autorace_ws/live_view')
    ap.add_argument('--host', default='0.0.0.0')
    ap.add_argument('--port', type=int, default=8080)
    ap.add_argument('--autorace-dir', default='/home/orangepi/autorace_ws')
    ap.add_argument('--runs-dir', default='/home/orangepi/autorace_runs')
    args = ap.parse_args()
    rclpy.init()
    node = Live(Path(args.out), args.host, args.port,
                autorace_dir=args.autorace_dir, runs_dir=args.runs_dir)
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        try:
            node.ctl.close()
        except Exception:
            pass
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
