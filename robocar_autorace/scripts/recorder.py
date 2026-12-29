#!/usr/bin/env python3
"""Recorder: one MP4 per run with the robot camera on the left and a bird's-eye
view of the track on the right (true scale, robot footprint 279 x 220.5 mm),
plus a CSV log and a summary of mission events.

  /perception/debug_image (fallback /camera/image_raw)   left panel
  /odom + /mission/odom_origin                            robot pose on the map
  true pose from gz (parameter truth_world, simulator)    instead of /odom there
  /mission/state, /mission/event                          overlays and summary
  /adapter/applied                                        commanded (v, w) in the CSV

Output: <out_dir>/run_YYYYmmdd_HHMMSS/{run.mp4, log.csv, events.txt, snap/*.jpg}
The bird's-eye map is the bundled track image (120 px/m) with a grey border
(margin_m) around it.

Where the trail comes from - it matters:
  * simulator (truth_world set): the true pose of the model from Gazebo. The
    simulated /odom ran away from the true pose during a lap (the most after
    spins and hairpins) and drew the trail off the track while the robot
    drove correctly;
  * real robot: /odom of the robot, counted from where the mission was armed.
"""
import csv
import math
import signal
import threading
import time
from pathlib import Path

import cv2
import numpy as np
import rclpy
from cv_bridge import CvBridge
from geometry_msgs.msg import TwistStamped
from nav_msgs.msg import Odometry
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import Image
from std_msgs.msg import Float64MultiArray, String

SENSOR = QoSProfile(reliability=ReliabilityPolicy.BEST_EFFORT, depth=5)
LATCH = QoSProfile(reliability=ReliabilityPolicy.RELIABLE, depth=1,
                   durability=DurabilityPolicy.TRANSIENT_LOCAL)


def yaw_of(q):
    return math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))


class Recorder(Node):

    def __init__(self):
        super().__init__('recorder')
        self.declare_parameters('', [
            ('image_topic', '/perception/debug_image'), ('fallback_image_topic', '/camera/image_raw'),
            ('odom_topic', '/odom'), ('map_png', ''), ('out_dir', '~/autorace_runs'),
            ('fps', 15.0), ('bird_ppm', 120.0), ('banner', [5.2, 4.7]),
            ('start_pose', [-1.525, -1.69, 0.0]), ('robot_size', [0.297, 0.216]),
            ('robot_center_offset', -0.0825), ('trail', True), ('cmd_topic', '/cmd_vel'),
            ('done_stop_s', 3.0),            # the recording ends this long after the mission is DONE
            ('truth_world', ''),             # simulator: gz world name -> the trail is the true pose
            ('margin_m', 0.5),               # grey border around the map, m
            ('snap_every_s', 0.0),           # one JPEG of the video frame every N s (0 = off)
        ])
        gp = lambda k: self.get_parameter(k).value
        self.gp = gp
        self.bridge = CvBridge()
        stamp = time.strftime('%Y%m%d_%H%M%S')
        self.dir = Path(gp('out_dir')).expanduser() / f'run_{stamp}'
        self.dir.mkdir(parents=True, exist_ok=True)
        self.bppm = float(gp('bird_ppm'))
        bw_m, bh_m = [float(v) for v in gp('banner')]
        base = cv2.imread(gp('map_png'))
        if base is None:
            base = np.full((int(round(bh_m * self.bppm)), int(round(bw_m * self.bppm)), 3), 90, np.uint8)
            self.get_logger().warning('map image not found: plain bird view')
        m = int(round(float(gp('margin_m')) * self.bppm))           # the map inside a wider panel
        self.ox = self.oy = m
        panel = np.full((base.shape[0] + 2 * m, base.shape[1] + 2 * m, 3), 60, np.uint8)
        panel[m:m + base.shape[0], m:m + base.shape[1]] = base
        cv2.rectangle(panel, (m - 1, m - 1), (m + base.shape[1], m + base.shape[0]), (110, 110, 110), 1)
        self.bird_base = panel
        bh, bw = panel.shape[:2]
        self.cam_w = int(round(bh * 4 / 3))
        self.writer = None
        self.frame_img = None
        self.frame_t = 0.0
        self.odom = None
        self.origin = None
        self.truth = None
        self.state = 'IDLE'
        self.done_t = None
        self.applied = (0.0, 0.0)
        self.events = []
        self.trail = []
        self.snap_t = -1e9
        self.csv = open(self.dir / 'log.csv', 'w', newline='', encoding='utf-8')
        self.csv_w = csv.writer(self.csv)
        self.csv_w.writerow(['t', 'state', 'odom_x', 'odom_y', 'yaw', 'track_x', 'track_y', 'v_cmd', 'w_cmd',
                             'true_x', 'true_y', 'true_yaw'])
        world = str(gp('truth_world') or '')
        if world:                             # no true pose ever received -> drawn by the odometry
            threading.Thread(target=self.gz_truth, args=(world,), daemon=True).start()
        self.create_subscription(Image, gp('image_topic'), self.on_image, SENSOR)
        self.create_subscription(Image, gp('fallback_image_topic'), self.on_fallback, SENSOR)
        self.create_subscription(Odometry, gp('odom_topic'), self.on_odom, SENSOR)
        self.create_subscription(Float64MultiArray, '/mission/odom_origin', self.on_origin, LATCH)
        self.create_subscription(String, '/mission/state', self.on_state, LATCH)
        self.create_subscription(String, '/mission/event', self.on_event, 50)
        self.create_subscription(Float64MultiArray, '/adapter/applied', self.on_applied, 5)
        self.create_subscription(TwistStamped, gp('cmd_topic'), self.on_cmd, 5)
        self.create_timer(1.0 / float(gp('fps')), self.tick)
        self.get_logger().info(f'recorder: writing to {self.dir}')

    def gz_truth(self, world):
        """true pose of the model robocar from gz (/world/<world>/pose/info); own thread"""
        try:
            from gz.msgs10.pose_v_pb2 import Pose_V
            from gz.transport13 import Node as GzNode
            node = GzNode()

            def cb(msg):
                for p in msg.pose:
                    if p.name == 'robocar':
                        self.truth = (p.position.x, p.position.y, yaw_of(p.orientation))
            node.subscribe(Pose_V, f'/world/{world}/pose/info', cb)
            while rclpy.ok():
                time.sleep(0.2)
        except Exception as e:                # no gz python there: the trail is drawn by the odometry
            self.get_logger().warning(f'recorder: no true pose from gz ({e!r})')

    def on_cmd(self, msg):
        self.applied = (float(msg.twist.linear.x), float(msg.twist.angular.z))

    def now(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def on_image(self, msg):
        try:
            self.frame_img = self.bridge.imgmsg_to_cv2(msg, 'bgr8')
            self.frame_t = self.now()
        except Exception as e:
            self.get_logger().error(f'recorder image: {e!r}', throttle_duration_sec=2.0)

    def on_fallback(self, msg):
        if self.frame_img is None or self.now() - self.frame_t > 1.0:
            self.on_image(msg)

    def on_origin(self, msg):
        if self.origin is None and len(msg.data) >= 3:
            self.origin = tuple(float(v) for v in msg.data[:3])
            self.get_logger().info('recorder: odometry origin set by the mission')

    def on_odom(self, msg):
        self.odom = (msg.pose.pose.position.x, msg.pose.pose.position.y, yaw_of(msg.pose.pose.orientation))
        if self.origin is None:
            self.origin = self.odom          # robot switched on at the start line

    def on_state(self, msg):
        if msg.data != self.state:
            self.state = msg.data
            self.events.append((self.now(), f'STATE {msg.data}'))
            (self.dir / 'events.txt').write_text(
                '\n'.join(f'{t:8.2f}  {e}' for t, e in self.events), encoding='utf-8')

    def on_event(self, msg):
        self.events.append((self.now(), msg.data))
        (self.dir / 'events.txt').write_text(
            '\n'.join(f'{t:8.2f}  {e}' for t, e in self.events), encoding='utf-8')

    def on_applied(self, msg):
        if len(msg.data) >= 2:
            self.applied = (float(msg.data[0]), float(msg.data[1]))

    def track_pose(self):
        """robot on the map: the true pose (simulator), else odom counted from where the mission
        was armed (origin) placed at start_pose."""
        if self.truth is not None:
            return self.truth                 # world frame = track frame in the simulator
        if self.odom is None or self.origin is None:
            return None
        ox, oy, oyaw = self.origin
        x, y, yaw = self.odom
        dx, dy = x - ox, y - oy
        c, s = math.cos(-oyaw), math.sin(-oyaw)
        rx, ry = c * dx - s * dy, s * dx + c * dy
        ryaw = yaw - oyaw
        sx, sy, syaw = [float(v) for v in self.gp('start_pose')]
        cc, ss = math.cos(syaw), math.sin(syaw)
        return sx + cc * rx - ss * ry, sy + ss * rx + cc * ry, ryaw + syaw

    def w2px(self, x, y):
        """track metres -> panel pixels"""
        return (self.ox + int(round((x + float(self.gp('banner')[0]) / 2) * self.bppm)),
                self.oy + int(round((float(self.gp('banner')[1]) / 2 - y) * self.bppm)))

    def draw_bird(self, tp):
        img = self.bird_base.copy()
        if tp is not None:
            px = self.w2px(tp[0], tp[1])
            if self.gp('trail'):
                if not self.trail or math.hypot(px[0] - self.trail[-1][0], px[1] - self.trail[-1][1]) > 3:
                    self.trail.append(px)
                cv2.polylines(img, [np.array(self.trail, np.int32)], False, (0, 0, 230), 2)
            x, y, yaw = tp
            c, s = math.cos(yaw), math.sin(yaw)
            L, Wd = [float(v) for v in self.gp('robot_size')]
            off = float(self.gp('robot_center_offset'))
            pts = []
            for lx, ly in ((off + L / 2, Wd / 2), (off + L / 2, -Wd / 2), (off - L / 2, -Wd / 2), (off - L / 2, Wd / 2)):
                pts.append(self.w2px(x + c * lx - s * ly, y + s * lx + c * ly))
            cv2.polylines(img, [np.array(pts, np.int32)], True, (0, 220, 0), 2)
            cv2.circle(img, px, 3, (0, 0, 255), -1)
        h, w = img.shape[:2]
        cv2.rectangle(img, (0, 0), (w, 26), (30, 30, 30), -1)
        src = 'ground truth (Gazebo)' if self.truth is not None else 'odometry'
        cv2.putText(img, f'{self.state}  t={self.now():6.1f}s   trail: {src}', (8, 19),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (240, 240, 240), 1)
        return img

    def tick(self):
        if self.state == 'DONE':                    # the lap is over: close the file and leave
            self.done_t = self.now() if self.done_t is None else self.done_t
            if self.now() - self.done_t >= float(self.gp('done_stop_s')):
                raise SystemExit
        else:
            self.done_t = None
        tp = self.track_pose()
        left = np.zeros((self.bird_base.shape[0], self.cam_w, 3), np.uint8)
        if self.frame_img is not None and self.now() - self.frame_t < 1.0:
            h = left.shape[0]
            scale = h / self.frame_img.shape[0]
            small = cv2.resize(self.frame_img, (int(self.frame_img.shape[1] * scale), h))
            w = min(left.shape[1], small.shape[1])
            left[:, :w] = small[:, :w]
        else:
            cv2.putText(left, 'no camera frame', (20, left.shape[0] // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (200, 200, 200), 2)
        frame = np.hstack([left, self.draw_bird(tp)])
        if self.writer is None:
            self.writer = cv2.VideoWriter(str(self.dir / 'run.mp4'), cv2.VideoWriter_fourcc(*'mp4v'),
                                          float(self.gp('fps')), (frame.shape[1], frame.shape[0]))
            if not self.writer.isOpened():
                self.get_logger().error('VideoWriter could not be opened (no ffmpeg backend?): video disabled')
                self.writer = False
        if self.writer:
            self.writer.write(frame)
        every = float(self.gp('snap_every_s'))
        if every > 0 and self.frame_img is not None and self.now() - self.snap_t >= every:
            self.snap_t = self.now()
            try:
                (self.dir / 'snap').mkdir(exist_ok=True)
                cv2.imwrite(str(self.dir / 'snap' / f'{self.now():07.1f}.jpg'), frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
            except Exception as e:
                self.get_logger().error(f'recorder snapshot: {e!r}', throttle_duration_sec=5.0)
        if self.odom is not None:
            tx, ty = (tp[0], tp[1]) if tp else (float('nan'), float('nan'))
            gx, gy, gyaw = self.truth if self.truth is not None else (float('nan'),) * 3
            self.csv_w.writerow([f'{self.now():.3f}', self.state, f'{self.odom[0]:.4f}', f'{self.odom[1]:.4f}',
                                 f'{self.odom[2]:.4f}', f'{tx:.4f}', f'{ty:.4f}',
                                 f'{self.applied[0]:.3f}', f'{self.applied[1]:.3f}',
                                 f'{gx:.4f}', f'{gy:.4f}', f'{gyaw:.4f}'])

    def close(self):
        """finish the video file (its index is written only on release) and the log"""
        if self.writer:
            self.writer.release()
            self.writer = None
            print(f'[recorder] saved {self.dir}', flush=True)      # print, not the logger: ROS may be down already
        if not self.csv.closed:
            self.csv.close()


def stopped(e):
    """Ctrl-C / shutdown as seen inside spin(): KeyboardInterrupt, SystemExit (our SIGTERM handler),
    ExternalShutdownException, or an rcl error because the context is already down."""
    return isinstance(e, (KeyboardInterrupt, SystemExit, ExternalShutdownException)) or not rclpy.ok()


def main():
    def _stop(signum, frame):
        raise KeyboardInterrupt          # SIGTERM (ros2 launch shutdown): finish the file properly
    signal.signal(signal.SIGTERM, _stop)
    rclpy.init()
    node = Recorder()
    try:
        rclpy.spin(node)
    except BaseException as e:                 # Ctrl-C and the shutdown by ros2 launch show up as
        if not stopped(e):                     # different exceptions - all of them end the node here
            raise
    finally:
        signal.signal(signal.SIGINT, signal.SIG_IGN)       # a second Ctrl-C must not cut the closing
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        try:
            node.close()
        except Exception as e:
            print(f'recorder: closing failed: {e!r}')
        node.destroy_node()
        try:
            rclpy.shutdown()
        except Exception:
            pass


if __name__ == '__main__':
    main()
