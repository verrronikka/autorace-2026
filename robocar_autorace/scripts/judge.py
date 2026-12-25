#!/usr/bin/env python3
"""Sim-only judge: plays the referee.

  * traffic light: red + yellow for a random hold, then green,
  * barrier beam: raised 3.5 s after the robot reports BAR_WAIT,
  * parking: which cell is occupied, construction blocks layout.

Models are teleported with the Gazebo `set_pose` service (entity by name,
gz-transport Python bindings); every teleport is retried until Gazebo
confirms it, so the judge may start before the world is up.
"""
import math
import random
from pathlib import Path

import rclpy
import yaml
from gz.msgs10.boolean_pb2 import Boolean
from gz.msgs10.pose_pb2 import Pose
from gz.transport13 import Node as GzNode
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from std_msgs.msg import String

LATCH = QoSProfile(reliability=ReliabilityPolicy.RELIABLE, depth=1,
                   durability=DurabilityPolicy.TRANSIENT_LOCAL)


def rpy_to_quat(r, p, y):
    cr, sr = math.cos(r / 2), math.sin(r / 2)
    cp, sp = math.cos(p / 2), math.sin(p / 2)
    cy, sy = math.cos(y / 2), math.sin(y / 2)
    return (sr * cp * cy - cr * sp * sy, cr * sp * cy + sr * cp * sy,
            cr * cp * sy - sr * sp * cy, cr * cp * cy + sr * sp * sy)


class Judge(Node):

    def __init__(self):
        super().__init__('sim_judge')
        self.declare_parameters('', [
            ('world', 'autorace2026'), ('meta_file', ''),
            ('hold_min_s', 2.5), ('hold_max_s', 6.0), ('barrier_delay_s', 3.5),
            ('occupied_cell', 'left'), ('blocks', 'alt'), ('seed', -1),
        ])
        gp = lambda k: self.get_parameter(k).value
        self.gp = gp
        meta_path = gp('meta_file')
        self.meta = yaml.safe_load(Path(meta_path).read_text(encoding='utf-8')) if meta_path else {}
        self.pending = []                 # [(name, pose_str)] teleports to deliver
        self.t_try = 0.0
        self.t0 = None                    # when the layout is complete
        self.started = False
        self.wait_t = None
        self.arrow_up = False
        self.gz = GzNode()
        self.create_subscription(String, '/mission/state', self.on_state, LATCH)
        seed = int(gp('seed'))
        self.rng = random.Random(seed if seed >= 0 else None)
        self.hold = self.rng.uniform(float(gp('hold_min_s')), float(gp('hold_max_s')))
        self.layout()
        self.create_timer(0.1, self.tick)
        self.get_logger().info(
            f"judge: green {self.hold:.1f} s after the layout, occupied cell={gp('occupied_cell')}, "
            f"blocks={gp('blocks')}")

    def now(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def set_pose(self, name, pose):
        """queue a teleport (delivered and confirmed in tick())."""
        self.pending.append((name, pose))
        if len(self.pending) > 40:
            self.pending = self.pending[-40:]

    def send(self, name, pose):
        vals = [float(v) for v in pose.split()]
        x, y, z = vals[:3]
        r, p, yaw = vals[3:6] if len(vals) >= 6 else (0.0, 0.0, 0.0)
        qx, qy, qz, qw = rpy_to_quat(r, p, yaw)
        req = Pose()
        req.name = name
        req.position.x, req.position.y, req.position.z = x, y, z
        req.orientation.x, req.orientation.y, req.orientation.z, req.orientation.w = qx, qy, qz, qw
        try:
            ok, rep = self.gz.request(f"/world/{self.gp('world')}/set_pose", req, Pose, Boolean, 3000)
            ok = bool(ok and rep.data)
        except Exception as e:             # pragma: no cover
            ok = False
        if not ok:
            self.get_logger().warning(f'set_pose not confirmed for {name} (retrying)',
                                      throttle_duration_sec=5.0)
        return ok

    def light(self, name):
        m = self.meta
        self.set_pose(f'lit_{name}', m.get('lit_poses', {}).get(name, m.get('dock', '0 0 -1 0 0 0')))

    def dock(self, name):
        self.set_pose(name, self.meta.get('dock', '0 0 -1 0 0 0'))

    def layout(self):
        m = self.meta
        occ = self.gp('occupied_cell')
        self.set_pose('marker_left', m['markers']['marker_left'] if occ == 'left' else m['dock'])
        self.set_pose('marker_right', m['markers']['marker_right'] if occ == 'right' else m['dock'])
        poses = m.get(f"blocks_{self.gp('blocks')}", m.get('blocks_alt', []))
        for i, pose in enumerate(poses, 1):
            self.set_pose(f'block{i}', pose)
        self.set_pose('barrier_arrow', m.get('barrier_lowered', '0 0 -1 0 0 0'))
        self.set_pose('lit_green', m['dock'])
        self.light('red')
        self.light('yellow')

    def on_state(self, msg):
        if msg.data == 'BAR_WAIT' and self.wait_t is None:
            self.wait_t = self.now()
        elif msg.data != 'BAR_WAIT':
            self.wait_t = None

    def tick(self):
        t = self.now()
        if self.pending and t - self.t_try >= 0.3:
            self.t_try = t
            if self.send(*self.pending[0]):
                self.pending.pop(0)
                if not self.pending and not self.started:
                    self.started = True
                    self.t0 = t
                    self.get_logger().info('judge: layout set, red + yellow on')
            return
        if self.t0 is not None and t - self.t0 >= self.hold:
            self.t0 = None
            self.light('green')
            self.dock('lit_red')
            self.dock('lit_yellow')
            self.get_logger().info('judge: GREEN')
        if self.wait_t is not None and not self.arrow_up and t - self.wait_t >= float(self.gp('barrier_delay_s')):
            self.arrow_up = True
            self.set_pose('barrier_arrow', self.meta.get('barrier_raised'))
            self.get_logger().info('judge: barrier raised')


def main():
    rclpy.init()
    node = Judge()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
