#!/usr/bin/env python3
"""Emergency stop: disable mission/drive, switch Hold, disarm."""
import time
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from ardupilot_msgs.msg import Status
from ardupilot_msgs.srv import ModeSwitch, ArmMotors
from std_srvs.srv import SetBool


class Stopper(Node):
    def __init__(self):
        super().__init__('stop_robot')
        self.status = None
        self.create_subscription(Status, '/ap/status', lambda m: setattr(self, 'status', m), qos_profile_sensor_data)
        self.disable = self.create_client(SetBool, '/robocar/enable_control')
        self.m_disable = self.create_client(SetBool, '/mission/enable')
        self.mode = self.create_client(ModeSwitch, '/ap/mode_switch')
        self.arm = self.create_client(ArmMotors, '/ap/arm_motors')

    def spin(self, seconds):
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            rclpy.spin_once(self, timeout_sec=0.01)

    def call(self, cli, req, timeout=3.0):
        if not cli.wait_for_service(timeout_sec=1.0):
            return None
        fut = cli.call_async(req)
        end = time.monotonic() + timeout
        while not fut.done() and time.monotonic() < end:
            rclpy.spin_once(self, timeout_sec=0.01)
        return fut.result() if fut.done() else None


def main():
    rclpy.init()
    n = Stopper()
    try:
        r = n.call(n.disable, SetBool.Request(data=False))
        print('enable_control(false):', r.success if r else None, getattr(r, 'message', ''), flush=True)
        r = n.call(n.m_disable, SetBool.Request(data=False))
        print('mission_enable(false):', r.success if r else None, getattr(r, 'message', ''), flush=True)
        r = n.call(n.mode, ModeSwitch.Request(mode=4))
        print('Hold:', r.status if r else None, getattr(r, 'curr_mode', ''), flush=True)
        n.spin(0.5)
        r = n.call(n.arm, ArmMotors.Request(arm=False))
        print('disarm:', r.result if r else None, flush=True)
        n.spin(0.5)
        if n.status:
            print(f'status mode={n.status.mode} armed={n.status.armed} flying={n.status.flying} failsafe={list(n.status.failsafe)}', flush=True)
    finally:
        n.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
