#!/usr/bin/env python3
"""Arm Pixhawk in Guided, enable runtime control, then enable the mission.

Bypasses the traffic-light WAIT_GREEN once via mission s_start, then restores
s_start to 0.0. ARMING_SKIPCHK is left untouched (not -1).
"""
import argparse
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
from rcl_interfaces.srv import GetParameters, SetParameters


class Starter(Node):
    def __init__(self):
        super().__init__('start_mission')
        self.status = None
        self.state = None
        latch = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE,
                           durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.create_subscription(Status, '/ap/status', self.on_status, qos_profile_sensor_data)
        self.create_subscription(String, '/mission/state', self.on_state, latch)
        self.cli = {
            'mode': self.create_client(ModeSwitch, '/ap/mode_switch'),
            'arm': self.create_client(ArmMotors, '/ap/arm_motors'),
            'prearm': self.create_client(Trigger, '/ap/prearm_check'),
            'ready': self.create_client(Trigger, '/robocar/check_ready'),
            'enable': self.create_client(SetBool, '/robocar/enable_control'),
            'm_ready': self.create_client(Trigger, '/mission/ready'),
            'm_enable': self.create_client(SetBool, '/mission/enable'),
            'ap_get': self.create_client(GetParameters, '/ap/get_parameters'),
            'ap_set': self.create_client(SetParameters, '/ap/set_parameters'),
            'm_get': self.create_client(GetParameters, '/mission/get_parameters'),
            'm_set': self.create_client(SetParameters, '/mission/set_parameters'),
        }

    def on_status(self, msg):
        self.status = msg

    def on_state(self, msg):
        self.state = msg.data

    def spin(self, seconds):
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            rclpy.spin_once(self, timeout_sec=0.01)

    def call(self, name, req, timeout=8.0):
        cli = self.cli[name]
        if not cli.wait_for_service(timeout_sec=3.0):
            raise RuntimeError(f'{cli.srv_name} unavailable')
        fut = cli.call_async(req)
        end = time.monotonic() + timeout
        while not fut.done() and time.monotonic() < end:
            rclpy.spin_once(self, timeout_sec=0.01)
        if not fut.done():
            raise RuntimeError(f'{cli.srv_name} timeout')
        res = fut.result()
        if res is None:
            raise RuntimeError(f'{cli.srv_name} failed')
        return res

    def set_param(self, which, name, ptype, value):
        pv = ParameterValue(type=ptype, **(
            {'integer_value': int(value)} if ptype == ParameterType.PARAMETER_INTEGER
            else {'double_value': float(value)} if ptype == ParameterType.PARAMETER_DOUBLE
            else {'string_value': str(value)}))
        service_key = {'ap': 'ap_set', 'mission': 'm_set'}[which]
        r = self.call(service_key, SetParameters.Request(
            parameters=[Parameter(name=name, value=pv)]))
        if not r.results or not r.results[0].successful:
            reason = r.results[0].reason if r.results else '?'
            raise RuntimeError(f'set {which} {name}={value} failed: {reason}')

    def summary(self):
        s = self.status
        if s is None:
            return 'status=None'
        return f'mode={s.mode} armed={s.armed} flying={s.flying} failsafe={list(s.failsafe)}'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--s-start', type=float, default=0.01)
    args = ap.parse_args()
    rclpy.init()
    n = Starter()
    bypassed = False
    try:
        for key in ('mode', 'arm', 'prearm', 'ready', 'enable', 'm_ready', 'm_enable',
                    'ap_set', 'm_set'):
            cli = n.cli[key]
            if not cli.wait_for_service(timeout_sec=3.0):
                raise RuntimeError(f'{cli.srv_name} unavailable')
        n.spin(0.5)
        print('initial:', n.summary(), 'mission_state=', n.state, flush=True)
        r = n.call('mode', ModeSwitch.Request(mode=15))
        print(f'Guided: status={r.status} curr_mode={r.curr_mode}', flush=True)
        n.spin(0.5)
        r = n.call('prearm', Trigger.Request())
        print(f'prearm: success={r.success} message={r.message!r}', flush=True)
        if not r.success:
            raise RuntimeError('prearm failed: ' + r.message)
        r = n.call('arm', ArmMotors.Request(arm=True))
        print(f'arm: result={r.result}', flush=True)
        end = time.monotonic() + 6.0
        while time.monotonic() < end:
            rclpy.spin_once(n, timeout_sec=0.02)
            if n.status is not None and n.status.armed and n.status.flying:
                break
        print('after arm:', n.summary(), flush=True)
        if n.status is None or not n.status.armed:
            raise RuntimeError('Pixhawk not armed')
        if not n.status.flying:
            raise RuntimeError('Safety not released (flying=false)')
        r = n.call('ready', Trigger.Request())
        print(f'check_ready: success={r.success} message={r.message!r}', flush=True)
        if not r.success:
            raise RuntimeError('runtime not ready: ' + r.message)
        r = n.call('enable', SetBool.Request(data=True))
        print(f'enable_control: success={r.success} message={r.message!r}', flush=True)
        if not r.success:
            raise RuntimeError('enable_control failed: ' + r.message)
        r = n.call('m_ready', Trigger.Request())
        print(f'mission_ready: success={r.success} message={r.message!r}', flush=True)
        if not r.success:
            raise RuntimeError('mission not ready: ' + r.message)
        n.set_param('mission', 's_start', ParameterType.PARAMETER_DOUBLE, args.s_start)
        bypassed = True
        r = n.call('m_enable', SetBool.Request(data=True))
        print(f'mission_enable: success={r.success} message={r.message!r}', flush=True)
        end = time.monotonic() + 4.0
        while time.monotonic() < end and n.state in (None, 'IDLE', 'WAIT_GREEN'):
            rclpy.spin_once(n, timeout_sec=0.02)
        print('mission state after enable:', n.state, flush=True)
        if n.state in (None, 'IDLE', 'WAIT_GREEN'):
            raise RuntimeError('mission did not leave WAIT_GREEN')
        n.set_param('mission', 's_start', ParameterType.PARAMETER_DOUBLE, 0.0)
        bypassed = False
        print('s_start restored to 0.0', flush=True)
        n.spin(1.0)
        print('started:', n.summary(), 'state=', n.state, flush=True)
    except Exception as exc:
        print(f'ERROR: {exc}', flush=True)
        if bypassed:
            try:
                n.set_param('mission', 's_start', ParameterType.PARAMETER_DOUBLE, 0.0)
            except Exception as e2:
                print('restore s_start error:', e2, flush=True)
        raise
    finally:
        n.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
