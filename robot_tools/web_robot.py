#!/usr/bin/env python3
"""Arm/start/stop helper for the web panel (called by web_control.py).

  web_robot.py start [--respect-light]
  web_robot.py stop [--keep-armed]
  web_robot.py disarm

Prints one JSON line with the result. No ARMING_SKIPCHK changes.
"""
import argparse
import json
import sys
import time

import rclpy
from rclpy.node import Node
from rclpy.qos import (DurabilityPolicy, QoSProfile, ReliabilityPolicy,
                       qos_profile_sensor_data)
from ardupilot_msgs.msg import Status
from ardupilot_msgs.srv import ModeSwitch, ArmMotors
from std_msgs.msg import String
from std_srvs.srv import Trigger, SetBool
from rcl_interfaces.msg import Parameter, ParameterType, ParameterValue
from rcl_interfaces.srv import SetParameters


class WebRobot(Node):
    def __init__(self):
        super().__init__('web_robot')
        self.status = None
        self.state = None
        latch = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE,
                           durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.create_subscription(Status, '/ap/status',
                                 lambda m: setattr(self, 'status', m),
                                 qos_profile_sensor_data)
        self.create_subscription(String, '/mission/state',
                                 lambda m: setattr(self, 'state', m.data), latch)
        self.cli = {
            'mode': self.create_client(ModeSwitch, '/ap/mode_switch'),
            'arm': self.create_client(ArmMotors, '/ap/arm_motors'),
            'prearm': self.create_client(Trigger, '/ap/prearm_check'),
            'ready': self.create_client(Trigger, '/robocar/check_ready'),
            'enable': self.create_client(SetBool, '/robocar/enable_control'),
            'm_ready': self.create_client(Trigger, '/mission/ready'),
            'm_enable': self.create_client(SetBool, '/mission/enable'),
            'm_set': self.create_client(SetParameters, '/mission/set_parameters'),
        }

    def spin_for(self, seconds):
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            rclpy.spin_once(self, timeout_sec=0.01)

    def wait_status(self, pred, timeout):
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            rclpy.spin_once(self, timeout_sec=0.02)
            if self.status is not None and pred(self.status):
                return True
        return False

    def wait_state(self, pred, timeout):
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            rclpy.spin_once(self, timeout_sec=0.02)
            if pred(self.state):
                return True
        return False

    def call(self, name, req, timeout=4.0, wait=2.0):
        cli = self.cli[name]
        if not cli.wait_for_service(timeout_sec=wait):
            return None
        fut = cli.call_async(req)
        end = time.monotonic() + timeout
        while not fut.done() and time.monotonic() < end:
            rclpy.spin_once(self, timeout_sec=0.01)
        return fut.result() if fut.done() else None

    def set_mission_double(self, name, value):
        pv = ParameterValue(type=ParameterType.PARAMETER_DOUBLE, double_value=float(value))
        return self.call('m_set', SetParameters.Request(
            parameters=[Parameter(name=name, value=pv)]), timeout=3.0)

    def status_dict(self):
        s = self.status
        if s is None:
            return {'mode': None, 'armed': None, 'flying': None, 'failsafe': []}
        return {'mode': int(s.mode), 'armed': bool(s.armed), 'flying': bool(s.flying),
                'failsafe': [int(v) for v in s.failsafe]}

    def do_start(self, respect_light):
        for key in ('mode', 'arm', 'prearm', 'ready', 'enable', 'm_ready', 'm_enable', 'm_set'):
            if not self.cli[key].wait_for_service(timeout_sec=3.0):
                raise RuntimeError(f'{self.cli[key].srv_name} unavailable')
        self.spin_for(0.4)
        # reset mission state (from DONE/LANE of a previous run to IDLE)
        self.call('m_enable', SetBool.Request(data=False), timeout=3.0, wait=1.0)
        # Guided
        r = self.call('mode', ModeSwitch.Request(mode=15), wait=2.0)
        if r is None:
            raise RuntimeError('/ap/mode_switch failed')
        if self.status is None or self.status.mode != 15:
            self.wait_status(lambda s: s.mode == 15, 2.0)
        if self.status is None or self.status.mode != 15:
            raise RuntimeError('failed to enter Guided')
        pre_msg = ''
        if not self.status.armed:
            r = self.call('prearm', Trigger.Request(), wait=1.5)
            if r is not None:
                pre_msg = r.message
            r = self.call('arm', ArmMotors.Request(arm=True), wait=1.5)
            if r is None or not r.result:
                raise RuntimeError('arm rejected' + (f' (prearm: {pre_msg})' if pre_msg else ''))
            if not self.wait_status(lambda s: s.armed, 5.0):
                raise RuntimeError('status did not report armed')
        else:
            # keep already armed (physical button / previous session)
            self.spin_for(0.2)
        if not self.wait_status(lambda s: s.flying, 2.5):
            raise RuntimeError('Safety not released (armed=true, flying=false): '
                               'release hardware safety switch')
        r = self.call('ready', Trigger.Request(), wait=2.0)
        if r is None or not r.success:
            raise RuntimeError('runtime not ready: ' +
                               (r.message if r is not None else 'unavailable'))
        r = self.call('enable', SetBool.Request(data=True), wait=2.0)
        if r is None or not r.success:
            raise RuntimeError('enable_control failed: ' +
                               (r.message if r is not None else 'unavailable'))
        r = self.call('m_ready', Trigger.Request(), wait=2.0)
        if r is None or not r.success:
            raise RuntimeError('mission not ready: ' +
                               (r.message if r is not None else 'unavailable'))
        s_start = 0.0 if respect_light else 0.01
        pr = self.set_mission_double('s_start', s_start)
        if pr is None or not getattr(pr, 'results', None) or not pr.results[0].successful:
            raise RuntimeError('set mission s_start failed')
        r = self.call('m_enable', SetBool.Request(data=True), wait=2.0)
        if r is None or not r.success:
            raise RuntimeError('mission_enable failed: ' +
                               (r.message if r is not None else 'unavailable'))
        if respect_light:
            # mission waits for the green light in WAIT_GREEN; that is success
            self.wait_state(lambda st: st in ('WAIT_GREEN', 'ACCEL', 'BRAKE_HOLD', 'LANE'),
                            2.0)
            ok_state = self.state in ('WAIT_GREEN', 'ACCEL', 'BRAKE_HOLD', 'LANE')
        else:
            self.wait_state(lambda st: st not in (None, 'IDLE', 'WAIT_GREEN'), 4.0)
            ok_state = self.state not in (None, 'IDLE', 'WAIT_GREEN')
        self.set_mission_double('s_start', 0.0)
        if not ok_state:
            raise RuntimeError(f'mission did not leave the start state (state={self.state})')
        self.spin_for(0.3)
        return {'ok': True, 'state': self.state, 'respect_light': bool(respect_light),
                'prearm': pre_msg, 'ap': self.status_dict()}

    def do_stop(self, keep_armed):
        errors = []
        self.spin_for(0.25)
        # 1) runtime control off, 2) mission off, 3) Hold, 4) optional disarm
        for key, req in (
                ('enable', SetBool.Request(data=False)),
                ('m_enable', SetBool.Request(data=False)),
                ('mode', ModeSwitch.Request(mode=4))):
            r = self.call(key, req, timeout=2.5, wait=1.0)
            if r is None:
                errors.append(f'{self.cli[key].srv_name} no response')
        if not keep_armed:
            r = self.call('arm', ArmMotors.Request(arm=False), timeout=3.0, wait=1.0)
            if r is None:
                errors.append('/ap/arm_motors no response')
        self.spin_for(0.4)
        ok = True
        st = self.status_dict()
        if not keep_armed and st.get('armed'):
            ok = False
            errors.append('still armed after disarm')
        if st.get('mode') not in (4, None) and st.get('armed'):
            # Hold is the safety stop; if mode could not be set, runtime still
            # has enable_control=false and mission disabled.
            errors.append(f'mode is {st.get("mode")} (expected 4)')
        return {'ok': ok and not (not keep_armed and st.get('armed')),
                'keep_armed': bool(keep_armed), 'ap': st, 'state': self.state,
                'errors': errors}


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    st = sub.add_parser('start')
    st.add_argument('--respect-light', action='store_true')
    sp = sub.add_parser('stop')
    sp.add_argument('--keep-armed', action='store_true')
    sub.add_parser('disarm')
    args = ap.parse_args()
    rclpy.init()
    node = WebRobot()
    result = {'ok': False}
    rc = 0
    try:
        if args.cmd == 'start':
            result = node.do_start(bool(args.respect_light))
        elif args.cmd == 'stop':
            result = node.do_stop(bool(args.keep_armed))
        elif args.cmd == 'disarm':
            result = node.do_stop(False)
    except Exception as exc:
        result = {'ok': False, 'error': str(exc), 'state': node.state,
                  'ap': node.status_dict()}
        rc = 1
    finally:
        try:
            node.destroy_node()
        except Exception:
            pass
        rclpy.try_shutdown()
    print(json.dumps(result, ensure_ascii=False), flush=True)
    sys.exit(rc)


if __name__ == '__main__':
    main()
