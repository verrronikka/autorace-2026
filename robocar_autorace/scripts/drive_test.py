#!/usr/bin/env python3
"""drive_test.py : first test of the real drive - a table "input -> speed".

The real drive is not a speed source: the same input gives different speeds and
below a dead band nothing moves. This node gives the drive a staircase of inputs
(each until the robot moved `dist` or `hold_s` passed), measures the speed with
odometry and prints a table. `speed_u_bias` of params_robot.yaml = the smallest
input that still moves the robot.

    ros2 run robocar_autorace drive_test.py                 # inputs 0.30 .. 1.00, commands to /cmd_vel
    ros2 run robocar_autorace drive_test.py 0.8 1.0         # own inputs, as plain numbers
    ros2 run robocar_autorace drive_test.py --rosargs -p cmd_topic:=/teleop07/drive
    (--rosargs -p inputs:="[0.7, 0.8]" also works where the ROS install honours -p on the command line)

Put the robot on the floor of the hall with >= 3 m of free straight track.
With the stock runtime the input is clamped to 0.10 m/s (robocar_runtime/core.py;
install_robot.sh raises the clamp, to 1.0 m/s). The drive answers over seconds: the
Pixhawk speed controller adds throttle base = input * CRUISE_THROTTLE / CRUISE_SPEED
(CRUISE_* are Pixhawk parameters) plus a slow integral term, so every input is held
up to hold_s; "started after" is the time until the robot moved.
"""
import math
import sys
import time

import rclpy
from geometry_msgs.msg import TwistStamped
from nav_msgs.msg import Odometry
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node, Parameter
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy

SENSOR = QoSProfile(reliability=ReliabilityPolicy.BEST_EFFORT, history=HistoryPolicy.KEEP_LAST, depth=5)


class DriveTest(Node):
    def __init__(self):
        super().__init__('drive_test')
        self.declare_parameters('', [
            ('cmd_topic', '/cmd_vel'), ('odom_topic', '/odom'),
            ('inputs', [0.30, 0.50, 0.70, 0.80, 0.85, 0.90, 0.95, 1.00]),
            ('dist', 0.40),            # stop an input when the robot moved this far, m
            ('hold_s', 8.0),           # ... or after this time, s (the drive answers over seconds, see above)
            ('settle_s', 1.5),         # stop between the inputs, s
            ('max_total_s', 150.0),    # whole test limit, s
        ])
        gp = lambda k: self.get_parameter(k).value
        self.gp = gp
        plain = [float(a) for a in sys.argv[1:] if a.replace('.', '', 1).isdigit()]   # e.g. "drive_test.py 0.8 1.0"
        if plain:
            self.set_parameters([Parameter('inputs', value=plain)])
        self.pub = self.create_publisher(TwistStamped, gp('cmd_topic'), 5)
        self.create_subscription(Odometry, gp('odom_topic'), self.on_odom, SENSOR)
        self.xy = None
        self.hist = []                               # (t, x, y)
        self.t0 = self.now()
        self.i = 0
        self.t_step = None
        self.settle_t = -9.0
        self.p0 = None
        self.rows = []
        self.done = False
        self.create_timer(0.05, self.tick)
        self.get_logger().info(f'drive_test: {len(gp("inputs"))} inputs on {gp("cmd_topic")}, '
                               f'odometry {gp("odom_topic")}; each up to {float(gp("hold_s")):.0f} s or '
                               f'{float(gp("dist")):.2f} m; Ctrl-C stops the robot')

    def now(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def on_odom(self, m):
        p = m.pose.pose.position
        t = self.now()
        self.hist.append((t, p.x, p.y))
        self.hist = self.hist[-200:]
        self.xy = (p.x, p.y)

    def speed(self):
        """path over the last 0.4 s, m/s (0 when there is no odometry)."""
        if not self.hist:
            return 0.0
        t, x, y = self.hist[-1]
        for h in self.hist:
            if t - h[0] >= 0.4:
                return math.hypot(x - h[1], y - h[2]) / max(1e-3, t - h[0])
        return 0.0

    def send(self, u):
        m = TwistStamped()
        m.header.frame_id = 'base_link'
        m.header.stamp = self.get_clock().now().to_msg()
        m.twist.linear.x = float(u)
        self.pub.publish(m)

    def tick(self):
        t = self.now()
        if self.done:
            self.send(0.0)
            return
        if t - self.t0 > float(self.gp('max_total_s')):
            self.finish('time limit')
            return
        if self.xy is None:
            if t - self.t0 > 5.0:
                self.finish('no odometry on the topic')
            return
        inputs = list(self.gp('inputs'))
        if self.i >= len(inputs):
            self.finish('all inputs done')
            return
        if self.t_step is None:                  # between the inputs: stand still for settle_s
            if t - self.settle_t < float(self.gp('settle_s')):
                self.send(0.0)
                return
            self.t_step, self.p0, self.v_samples, self.t_move = t, self.xy, [], None
            self.get_logger().info(f'input {inputs[self.i]:.2f} ...')
        moved = math.hypot(self.xy[0] - self.p0[0], self.xy[1] - self.p0[1])
        if t - self.t_step > 0.6:
            self.v_samples.append(self.speed())
        if self.t_move is None and self.speed() > 0.02:
            self.t_move = t - self.t_step               # the robot started to move
        if moved >= float(self.gp('dist')) or t - self.t_step >= float(self.gp('hold_s')):
            v = sum(self.v_samples) / max(1, len(self.v_samples)) if self.v_samples else 0.0
            self.rows.append((inputs[self.i], moved, t - self.t_step, v, self.t_move))
            self.i += 1
            self.t_step, self.settle_t = None, t
            self.send(0.0)
            return
        self.send(inputs[self.i])

    def finish(self, why):
        self.done = True
        self.get_logger().info(f'drive_test: {why}')
        print('\n input | moved, m | time, s | speed, m/s | started after, s')
        for u, d, dt, v, tm in self.rows:
            print(f'  {u:.2f} |   {d:.2f}  |  {dt:.1f}   |  {v:.3f}    |  {"-" if tm is None else format(tm, ".1f")}')
        if self.rows:
            moving = [r for r in self.rows if r[3] > 0.02]
            if moving:
                print(f'\nspeed_u_bias = {moving[0][0]:.2f} (the first input that moves the robot), '
                      f'speed_u_max = {max(r[0] for r in self.rows):.2f}')
            else:
                print('\nthe robot did not move at any input: the drive is not enabled (GUIDED, ARM, '
                      '/robocar/enable_control) or the runtime still clamps the input (run_robot.sh shows '
                      'the runtime limits; after install_robot.sh the runtime must be restarted)')


def main():
    rclpy.init()
    node = DriveTest()
    try:
        while rclpy.ok() and not node.done:                # until the table is printed or Ctrl-C
            rclpy.spin_once(node, timeout_sec=0.1)
    except (KeyboardInterrupt, ExternalShutdownException):   # Ctrl-C: rclpy turns the signal into a shutdown
        node.finish('interrupted')
    node.done = True
    try:
        for _ in range(4):                     # the last zero command should reach the runtime
            node.send(0.0)
            time.sleep(0.05)
        node.destroy_node()
    except Exception:                          # the context may be down already: the runtime stops by itself (0.3 s)
        pass


if __name__ == '__main__':
    main()
