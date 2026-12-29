#!/usr/bin/env python3
"""Read-only preflight check for the robot stack.

Prints latest values of key topics and readiness services.  Never arms or
enables control.  Optionally saves one current debug image.

  python3 quick_check.py --image /home/orangepi/autorace_ws/preflight_view.jpg
"""
import argparse
import math
import sys
import time
from pathlib import Path

import rclpy
from rclpy.node import Node
from rclpy.qos import (DurabilityPolicy, QoSProfile, ReliabilityPolicy,
                       qos_profile_sensor_data)
from geometry_msgs.msg import PoseStamped, TwistStamped
from nav_msgs.msg import Odometry
from sensor_msgs.msg import Image, LaserScan
from std_msgs.msg import Float64MultiArray, String
from ardupilot_msgs.msg import Status
from std_srvs.srv import Trigger


class Check(Node):
    def __init__(self):
        super().__init__('preflight_check')
        self.latest = {}
        self.times = {}
        sensor = qos_profile_sensor_data
        reliable = QoSProfile(depth=10, reliability=ReliabilityPolicy.RELIABLE,
                              durability=DurabilityPolicy.VOLATILE)
        latched = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE,
                             durability=DurabilityPolicy.TRANSIENT_LOCAL)
        def sub(cls, topic, key, qos):
            self.create_subscription(cls, topic, lambda m, k=key: self.grab(k, m), qos)
        sub(Status, '/ap/status', 'status', sensor)
        sub(PoseStamped, '/ap/pose/filtered', 'ap_pose', sensor)
        sub(TwistStamped, '/ap/twist/filtered', 'ap_twist', sensor)
        sub(TwistStamped, '/ap/cmd_vel', 'ap_cmd', sensor)
        sub(TwistStamped, '/cmd_vel', 'cmd', reliable)
        sub(Odometry, '/odom', 'odom', reliable)
        sub(LaserScan, '/scan', 'scan', sensor)
        sub(Float64MultiArray, '/perception/lane', 'lane', reliable)
        sub(Float64MultiArray, '/perception/landmarks', 'land', reliable)
        sub(Float64MultiArray, '/perception/obstacles', 'obs', reliable)
        sub(Float64MultiArray, '/perception/light', 'light', reliable)
        sub(String, '/mission/state', 'state', latched)
        sub(Image, '/camera/image_raw', 'image', sensor)
        self.ready_cli = self.create_client(Trigger, '/robocar/check_ready')
        self.prearm_cli = self.create_client(Trigger, '/ap/prearm_check')
        self.mission_ready_cli = self.create_client(Trigger, '/mission/ready')
        self.image_msg = None
        self.save_image = None

    def grab(self, key, msg):
        self.latest[key] = msg
        self.times[key] = time.monotonic()
        if key == 'image' and self.save_image is not None and self.image_msg is None:
            self.image_msg = msg

    def spin(self, seconds):
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            rclpy.spin_once(self, timeout_sec=0.02)

    def call(self, cli, timeout=3.0):
        if not cli.wait_for_service(timeout_sec=1.0):
            return None
        fut = cli.call_async(Trigger.Request())
        end = time.monotonic() + timeout
        while not fut.done() and time.monotonic() < end:
            rclpy.spin_once(self, timeout_sec=0.02)
        return fut.result() if fut.done() else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--image', default='')
    args = ap.parse_args()
    rclpy.init()
    n = Check()
    n.save_image = args.image or None
    try:
        n.spin(3.0)
        now = time.monotonic()
        print('--- preflight (read-only) ---')
        for key in ('status', 'ap_pose', 'ap_twist', 'cmd', 'odom', 'scan',
                    'lane', 'land', 'obs', 'light', 'state', 'image'):
            if key not in n.latest:
                print(f'{key}: MISSING')
        st = n.latest.get('status')
        if st is not None:
            print(f"status: mode={st.mode} armed={st.armed} flying={st.flying} "
                  f"failsafe={list(st.failsafe)} age={now - n.times['status']:.2f}s")
        od = n.latest.get('odom')
        if od is not None:
            p = od.pose.pose.position
            print(f"odom: x={p.x:.3f} y={p.y:.3f} age={now - n.times['odom']:.2f}s")
        lane = n.latest.get('lane')
        if lane is not None and len(lane.data) >= 9:
            d = lane.data
            print(f"lane: ok={d[0]:.0f} conf={d[1]:.2f} e={d[2]:+.3f} psi={d[3]:+.3f} "
                  f"kappa={d[4]:+.3f} quality={d[5]:.2f} width={d[6]:.3f} "
                  f"okL={d[7]:.0f} okR={d[8]:.0f} age={now - n.times['lane']:.2f}s")
        lt = n.latest.get('light')
        if lt is not None:
            print('light:', ' '.join(f'{float(v):.2f}' for v in lt.data[:8]))
        obs = n.latest.get('obs')
        if obs is not None:
            print(f'obs clusters: {len(obs.data) // 8} age={now - n.times["obs"]:.2f}s')
        scan = n.latest.get('scan')
        if scan is not None:
            ok = sum(1 for r in scan.ranges if math.isfinite(r) and scan.range_min <= r <= scan.range_max)
            print(f'scan: frame={scan.header.frame_id!r} valid={ok}/{len(scan.ranges)} '
                  f'age={now - n.times["scan"]:.2f}s')
        state = n.latest.get('state')
        if state is not None:
            print(f'mission state: {state.data}')
        for name, cli in (('robocar/check_ready', n.ready_cli),
                          ('ap/prearm_check', n.prearm_cli),
                          ('mission/ready', n.mission_ready_cli)):
            r = n.call(cli, timeout=2.0)
            if r is None:
                print(f'{name}: unavailable')
            else:
                print(f'{name}: success={r.success} message={r.message!r}')
        if n.save_image and n.image_msg is not None:
            try:
                import cv2
                import numpy as np
                m = n.image_msg
                raw = np.frombuffer(m.data, dtype=np.uint8)
                arr = raw.reshape(m.height, m.step)[:, :m.width * 3].reshape(m.height, m.width, 3)
                if m.encoding == 'rgb8':
                    arr = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
                cv2.imwrite(n.save_image, arr, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
                print('saved image:', n.save_image)
            except Exception as exc:
                print('image save failed:', exc)
    finally:
        n.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
