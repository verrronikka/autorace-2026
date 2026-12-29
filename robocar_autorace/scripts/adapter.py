#!/usr/bin/env python3
"""Platform adapter for the SIMULATION profile (the kit contract boundary).

/robocar/check_ready   Trigger  : sensors fresh?
/robocar/enable_control SetBool : explicit drive permission
/cmd_vel  TwistStamped in  -> validated (stamp age, frame, finite, limits)
                           -> delayed by `control_latency_s`
                           -> Twist on /sim/cmd_vel (the gz bridge)

On the real robot robocar_runtime plays this role, so this node is sim-only.
"""
import math

import rclpy
from geometry_msgs.msg import Twist, TwistStamped
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
from std_msgs.msg import Float64MultiArray
from std_srvs.srv import SetBool, Trigger


class Adapter(Node):

    def __init__(self):
        super().__init__('sim_adapter')
        p = self.declare_parameters('', [
            ('cmd_in', '/cmd_vel'), ('cmd_out', '/sim/cmd_vel'),
            ('v_max', 0.40), ('w_max', 1.8), ('max_stamp_age', 0.30), ('control_latency_s', 0.0),
            ('auto_enable', True),
        ])
        gp = lambda k: self.get_parameter(k).value
        self.gp = gp
        self.pub = self.create_publisher(Twist, gp('cmd_out'), 5)
        self.pub_applied = self.create_publisher(Float64MultiArray, '/adapter/applied', 5)
        self.enabled = False
        self.queue = []                       # (release_time, v, w)
        self.last_valid = -1.0
        self.seen = {}
        from nav_msgs.msg import Odometry
        from rosgraph_msgs.msg import Clock
        from sensor_msgs.msg import Image, LaserScan
        best = QoSProfile(reliability=ReliabilityPolicy.BEST_EFFORT, depth=5)
        for msg_type, topic, key in ((LaserScan, '/scan', 'scan'), (Image, '/camera/image_raw', 'image'),
                                     (Odometry, '/odom', 'odom'), (Clock, '/clock', 'clock')):
            self.create_subscription(msg_type, topic,
                                     lambda m, k=key: self.seen.__setitem__(k, self.now()), best)
        self.create_subscription(TwistStamped, gp('cmd_in'), self.on_cmd, 5)
        self.create_service(Trigger, '/robocar/check_ready', self.on_ready)
        self.create_service(SetBool, '/robocar/enable_control', self.on_enable)
        self.create_timer(0.02, self.tick)
        self.get_logger().info(f'sim adapter: {gp("cmd_in")} -> {gp("cmd_out")} (limits v<{gp("v_max")} w<{gp("w_max")})')

    def on_ready(self, req, resp):
        t = self.now()
        missing = [k for k in ('scan', 'image', 'odom', 'clock') if t - self.seen.get(k, -1e9) > 1.0]
        resp.success = not missing
        resp.message = 'all sensor streams fresh' if not missing else 'stale: ' + ', '.join(missing)
        return resp

    def on_enable(self, req, resp):
        self.enabled = bool(req.data)
        if not self.enabled:
            self.send(0.0, 0.0)
        resp.success = True
        resp.message = 'control ' + ('enabled' if self.enabled else 'disabled')
        self.get_logger().info(resp.message)
        return resp

    def now(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def on_cmd(self, m):
        self.seen['cmd'] = self.now()
        if not self.enabled:
            return
        t = self.now()
        stamp = m.header.stamp.sec + m.header.stamp.nanosec * 1e-9
        age = t - stamp
        if stamp <= 0 or age > float(self.gp('max_stamp_age')) or age < -0.05:
            self.get_logger().warning(f'rejected cmd: stamp age {age:.3f}s', throttle_duration_sec=2.0)
            return
        if m.header.frame_id not in ('base_link',):
            self.get_logger().warning(f'rejected cmd: frame {m.header.frame_id!r}', throttle_duration_sec=2.0)
            return
        tw = m.twist
        vals = (tw.linear.x, tw.linear.y, tw.linear.z, tw.angular.x, tw.angular.y, tw.angular.z)
        if not all(math.isfinite(v) for v in vals):
            return
        if max(abs(tw.linear.y), abs(tw.linear.z), abs(tw.angular.x), abs(tw.angular.y)) > 1e-3:
            return
        v = max(-float(self.gp('v_max')), min(float(self.gp('v_max')), tw.linear.x))
        w = max(-float(self.gp('w_max')), min(float(self.gp('w_max')), tw.angular.z))
        self.last_valid = t
        self.queue.append((t + float(self.gp('control_latency_s')), v, w))

    def send(self, v, w):
        m = Twist()
        m.linear.x = float(v)
        m.angular.z = float(w)
        self.pub.publish(m)

    def tick(self):
        t = self.now()
        self.seen.setdefault('clock', t)
        if self.gp('auto_enable') and not self.enabled and \
                all(t - self.seen.get(k, -1e9) < 1.0 for k in ('scan', 'image', 'odom')):
            self.enabled = True
            self.get_logger().info('control enabled (auto: all sensor streams fresh)')
        while self.queue and self.queue[0][0] <= t:
            _, v, w = self.queue.pop(0)
            self.send(v, w)
            a = Float64MultiArray()
            a.data = [float(v), float(w)]
            self.pub_applied.publish(a)
        if len(self.queue) > 50:
            self.queue = self.queue[-50:]
        if self.enabled and self.last_valid > 0 and t - self.last_valid > float(self.gp('max_stamp_age')):
            self.send(0.0, 0.0)
            self.get_logger().warning('cmd timeout: zero command sent', throttle_duration_sec=2.0)


def main():
    rclpy.init()
    node = Adapter()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
