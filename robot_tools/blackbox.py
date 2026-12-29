#!/usr/bin/env python3
"""AutoRace black-box logger.

Writes a 10 Hz CSV snapshot of drive, odometry, lane, mission, status and
events to ~/autorace_runs/blackbox_<timestamp>/.  Optionally saves JPEG
/perception/debug_image frames at a low rate.

Run on the robot:
  ros2 run ... (not needed; plain python after sourcing env)
  source ~/autorace_ws/env_autorace.sh
  export ROS_DOMAIN_ID=23 ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST
  unset ROS_STATIC_PEERS ROS_DISCOVERY_SERVER
  python3 ~/autorace_ws/blackbox.py --frames 2
"""
import argparse
import csv
import math
import os
import signal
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

try:
    import cv2
    import numpy as np
except Exception:  # pragma: no cover - optional image saving
    cv2 = None
    np = None


def yaw_from_quat(q):
    return math.atan2(2.0 * (q.w * q.z + q.x * q.y),
                      1.0 - 2.0 * (q.y * q.y + q.z * q.z))


class Blackbox(Node):
    def __init__(self, out_dir: Path, frames_hz: float, image_topic: str):
        super().__init__('autorace_blackbox')
        self.out_dir = out_dir
        self.frames_hz = frames_hz
        self.frame_dir = out_dir / 'frames'
        self.frame_dir.mkdir(parents=True, exist_ok=True)
        self.next_frame = 0.0
        self.last_frame_time = 0.0
        self.latest = {}
        self.events = []
        self.sample_count = 0
        self.start = time.monotonic()

        sensor = qos_profile_sensor_data
        reliable = QoSProfile(depth=10, reliability=ReliabilityPolicy.RELIABLE,
                              durability=DurabilityPolicy.VOLATILE)
        latched = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE,
                             durability=DurabilityPolicy.TRANSIENT_LOCAL)

        self.create_subscription(Status, '/ap/status', lambda m: self.set('status', m), sensor)
        self.create_subscription(PoseStamped, '/ap/pose/filtered', lambda m: self.set('ap_pose', m), sensor)
        self.create_subscription(TwistStamped, '/ap/twist/filtered', lambda m: self.set('ap_twist', m), sensor)
        self.create_subscription(TwistStamped, '/ap/cmd_vel', lambda m: self.set('ap_cmd', m), sensor)
        self.create_subscription(TwistStamped, '/cmd_vel', lambda m: self.set('cmd_vel', m), reliable)
        self.create_subscription(Odometry, '/odom', lambda m: self.set('odom', m), reliable)
        self.create_subscription(LaserScan, '/scan', lambda m: self.set('scan', m), sensor)
        self.create_subscription(Float64MultiArray, '/perception/lane', lambda m: self.set('lane', m), reliable)
        self.create_subscription(Float64MultiArray, '/perception/landmarks', lambda m: self.set('land', m), reliable)
        self.create_subscription(Float64MultiArray, '/perception/obstacles', lambda m: self.set('obs', m), reliable)
        self.create_subscription(Float64MultiArray, '/perception/light', lambda m: self.set('light', m), reliable)
        self.create_subscription(String, '/mission/state', lambda m: self.set('state', m), latched)
        self.create_subscription(String, '/mission/event', self.on_event, reliable)
        if image_topic:
            self.create_subscription(Image, image_topic, self.on_image, reliable)

        self.sample_file = open(out_dir / 'samples.csv', 'w', newline='', encoding='utf-8')
        self.event_file = open(out_dir / 'events.csv', 'w', newline='', encoding='utf-8')
        self.fields = [
            'wall_s', 'mono_s', 'state', 'event_last',
            'lane_ok', 'lane_conf', 'lane_e', 'lane_psi', 'lane_kappa',
            'lane_quality', 'lane_width', 'lane_okL', 'lane_okR', 'lane_age',
            'cmd_v', 'cmd_w', 'ap_cmd_v', 'ap_cmd_w', 'ap_cmd_age',
            'odom_x', 'odom_y', 'odom_yaw', 'odom_vx', 'odom_vy', 'odom_wz', 'odom_age',
            'ap_pose_x', 'ap_pose_y', 'ap_pose_yaw', 'ap_vx', 'ap_vy', 'ap_wz',
            'ap_mode', 'ap_armed', 'ap_flying', 'ap_failsafe',
            'scan_min_front', 'obs_count', 'light',
            'fin_cx', 'fin_y', 'fin_slope', 'fin_span',
        ]
        self.writer = csv.DictWriter(self.sample_file, fieldnames=self.fields)
        self.writer.writeheader()
        self.event_writer = csv.writer(self.event_file)
        self.event_writer.writerow(['wall_s', 'mono_s', 'topic', 'data'])
        self.event_file.flush()
        self.last_event = ''
        self.create_timer(0.1, self.tick)
        self.get_logger().info(f'blackbox: writing to {out_dir}, frames={frames_hz} Hz')

    def set(self, key, msg):
        self.latest[key] = (time.monotonic(), msg)

    def on_event(self, msg):
        mono = time.monotonic()
        self.last_event = msg.data
        self.event_writer.writerow([f'{time.time():.3f}', f'{mono:.3f}', '/mission/event', msg.data])
        self.event_file.flush()
        self.get_logger().info(f'EVENT {msg.data}')

    def age(self, key):
        item = self.latest.get(key)
        if not item:
            return ''
        return f'{time.monotonic() - item[0]:.3f}'

    def val(self, key):
        item = self.latest.get(key)
        return item[1] if item else None

    def on_image(self, msg):
        if self.frames_hz <= 0 or cv2 is None or np is None:
            return
        now = time.monotonic()
        if now < self.next_frame:
            return
        self.next_frame = now + 1.0 / self.frames_hz
        try:
            raw = np.frombuffer(msg.data, dtype=np.uint8)
            arr = raw.reshape(msg.height, msg.step)
            channels = 3 if msg.encoding in ('rgb8', 'bgr8') else 1
            arr = arr[:, :msg.width * channels].reshape(msg.height, msg.width, channels)
            if msg.encoding == 'rgb8':
                arr = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
            elif channels == 1:
                arr = cv2.cvtColor(arr[:, :, 0], cv2.COLOR_GRAY2BGR)
            stamp = int((time.time() - self.start) * 1000)
            cv2.imwrite(str(self.frame_dir / f'frame_{stamp:08d}.jpg'), arr,
                        [int(cv2.IMWRITE_JPEG_QUALITY), 85])
        except Exception as exc:
            self.get_logger().warning(f'frame save failed: {exc}')

    def tick(self):
        now = time.monotonic()
        wall = time.time()
        row = {k: '' for k in self.fields}
        row['wall_s'] = f'{wall:.3f}'
        row['mono_s'] = f'{now - self.start:.3f}'
        state = self.val('state')
        row['state'] = state.data if state is not None else ''
        row['event_last'] = self.last_event

        lane = self.val('lane')
        if lane is not None and len(lane.data) >= 9:
            d = lane.data
            vals = {'lane_ok': 0, 'lane_conf': 1, 'lane_e': 2, 'lane_psi': 3,
                    'lane_kappa': 4, 'lane_quality': 5, 'lane_width': 6,
                    'lane_okL': 7, 'lane_okR': 8}
            for name, idx in vals.items():
                if idx < len(d):
                    row[name] = f'{float(d[idx]):.5f}'
            row['lane_age'] = self.age('lane')

        land = self.val('land')
        if land is not None and len(land.data) >= 13:
            d = land.data
            row['fin_cx'] = f'{float(d[1]):.4f}'
            row['fin_y'] = f'{float(d[10]):.4f}'
            row['fin_slope'] = f'{float(d[11]):.4f}'
            row['fin_span'] = f'{float(d[12]):.4f}'

        cmd = self.val('cmd_vel')
        if cmd is not None:
            row['cmd_v'] = f'{cmd.twist.linear.x:.5f}'
            row['cmd_w'] = f'{cmd.twist.angular.z:.5f}'
        ap_cmd = self.val('ap_cmd')
        if ap_cmd is not None:
            row['ap_cmd_v'] = f'{ap_cmd.twist.linear.x:.5f}'
            row['ap_cmd_w'] = f'{ap_cmd.twist.angular.z:.5f}'
            row['ap_cmd_age'] = self.age('ap_cmd')

        odom = self.val('odom')
        if odom is not None:
            p = odom.pose.pose.position
            q = odom.pose.pose.orientation
            row['odom_x'] = f'{p.x:.5f}'
            row['odom_y'] = f'{p.y:.5f}'
            row['odom_yaw'] = f'{yaw_from_quat(q):.5f}'
            row['odom_vx'] = f'{odom.twist.twist.linear.x:.5f}'
            row['odom_vy'] = f'{odom.twist.twist.linear.y:.5f}'
            row['odom_wz'] = f'{odom.twist.twist.angular.z:.5f}'
            row['odom_age'] = self.age('odom')

        pose = self.val('ap_pose')
        if pose is not None:
            p = pose.pose.position
            q = pose.pose.orientation
            row['ap_pose_x'] = f'{p.x:.5f}'
            row['ap_pose_y'] = f'{p.y:.5f}'
            row['ap_pose_yaw'] = f'{yaw_from_quat(q):.5f}'
        tw = self.val('ap_twist')
        if tw is not None:
            row['ap_vx'] = f'{tw.twist.linear.x:.5f}'
            row['ap_vy'] = f'{tw.twist.linear.y:.5f}'
            row['ap_wz'] = f'{tw.twist.angular.z:.5f}'

        st = self.val('status')
        if st is not None:
            row['ap_mode'] = st.mode
            row['ap_armed'] = bool(st.armed)
            row['ap_flying'] = bool(st.flying)
            row['ap_failsafe'] = ';'.join(str(x) for x in st.failsafe)

        scan = self.val('scan')
        if scan is not None:
            rmin = None
            n = len(scan.ranges)
            for i, r in enumerate(scan.ranges):
                if not math.isfinite(r) or r < scan.range_min or r > scan.range_max:
                    continue
                a = scan.angle_min + i * scan.angle_increment
                if abs(math.atan2(math.sin(a), math.cos(a))) <= 0.35:
                    rmin = r if rmin is None else min(rmin, r)
            row['scan_min_front'] = '' if rmin is None else f'{rmin:.4f}'

        obs = self.val('obs')
        if obs is not None:
            # published as 8 values per cluster
            row['obs_count'] = len(obs.data) // 8

        light = self.val('light')
        if light is not None:
            row['light'] = ';'.join(f'{float(x):.2f}' for x in light.data[:8])

        self.writer.writerow(row)
        self.event_file.flush()
        self.sample_count += 1
        if self.sample_count % 20 == 0:
            self.sample_file.flush()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', default='~/autorace_runs')
    parser.add_argument('--run-dir', default='',
                        help='exact run directory (web panel); overrides --out')
    parser.add_argument('--frames', type=float, default=2.0,
                        help='debug-image JPEG rate, Hz (0 disables frames)')
    parser.add_argument('--image-topic', default='/perception/debug_image')
    args = parser.parse_args()
    if args.run_dir:
        out = Path(os.path.expanduser(args.run_dir))
    else:
        out = Path(os.path.expanduser(args.out)) / time.strftime('blackbox_%Y%m%d_%H%M%S')
    out.mkdir(parents=True, exist_ok=True)

    def _stop(signum, frame):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, _stop)
    rclpy.init()
    node = Blackbox(out, args.frames, args.image_topic)
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, SystemExit):
        pass
    finally:
        try:
            node.sample_file.flush()
            node.event_file.flush()
            node.sample_file.close()
            node.event_file.close()
            node.destroy_node()
        except Exception:
            pass
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
