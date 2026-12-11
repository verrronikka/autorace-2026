"""Plan a slow slalom through the surveyed AutoRace 2026 construction station."""

from dataclasses import dataclass
from heapq import heappop, heappush
from itertools import count
import math

import numpy as np


# Road coordinates are metres west and south of the first row's centreline.
BLOCK_LENGTH = 0.085
BLOCK_WIDTH = 0.180
BLOCK_SPACING = 0.49
ROW_OFFSET = 0.188
ROAD_HEADING = math.pi
EXIT_X = 1.35
BODY_REAR, BODY_FRONT, BODY_HALF_WIDTH = 0.213, 0.081, 0.084
WHEEL_RADIUS, WHEEL_HALF_WIDTH = 0.043, 0.111
BODY_OUTLINE = (
    (-BODY_REAR, BODY_FRONT, BODY_HALF_WIDTH),
    (-WHEEL_RADIUS, WHEEL_RADIUS, WHEEL_HALF_WIDTH),
)
PLAN_MARGIN = 0.035
COLLISION_MARGIN = 0.012
STEP = 0.04
LOOKAHEAD = 0.085


def yaw_of(quaternion):
    x, y, z, w = quaternion.x, quaternion.y, quaternion.z, quaternion.w
    return math.atan2(2 * (w*z + x*y), 1 - 2 * (y*y + z*z))


def road_yaw(imu):
    return math.remainder(yaw_of(imu.orientation) - ROAD_HEADING, math.tau)


@dataclass(frozen=True)
class Pose:
    x: float
    y: float
    yaw: float


def advance(pose, distance, angle):
    midpoint = pose.yaw + angle / 2
    chord = distance if not angle else distance * math.sin(angle / 2) / (angle / 2)
    return Pose(pose.x + chord * math.cos(midpoint), pose.y + chord * math.sin(midpoint),
                pose.yaw + angle)


def survey(points, heading):
    """Match the front faces of the first two staggered construction boxes."""
    c, s = math.cos(heading), math.sin(heading)
    aligned = points @ np.array(((c, s), (-s, c)))
    ahead = aligned[(aligned[:, 0] > 0.12) & (np.abs(aligned[:, 1]) < 0.48)]
    first = ahead[ahead[:, 0] < 0.42]
    if len(first) < 8:
        return None
    front = np.median(first[:, 0])
    first = first[np.abs(first[:, 0] - front) < 0.027]
    second = ahead[np.abs(ahead[:, 0] - (front + BLOCK_SPACING)) < 0.05]
    if len(first) < 8 or len(second) < 6:
        return None
    centres = []
    for face in (first, second):
        low, high = np.quantile(face[:, 1], [0.05, 0.95])
        if not 0.085 <= high - low <= 0.20:
            return None
        centres.append((low + high) / 2)
    left_right = centres[0] - centres[1]
    if not 0.28 <= abs(left_right) <= 0.46:
        return None
    first_side = 1 if left_right > 0 else -1
    return Pose(-front - BLOCK_LENGTH / 2, -sum(centres) / 2, heading), first_side


def road_bounds(x):
    """Inside edges of the tape through the entrance and straight work zone."""
    if x <= -0.34:
        return -0.239, 0.250
    if x < 0:
        if x < -0.24:
            width = 0.250 + 0.015 * (x + 0.34) / 0.10
        elif x < -0.14:
            width = 0.265 + 0.032 * (x + 0.24) / 0.10
        else:
            width = 0.297 + 0.027 * (x + 0.14) / 0.14
        return -width, width
    return -0.324, 0.324


def traversable(pose, first_side):
    c, s = math.cos(pose.yaw), math.sin(pose.yaw)
    bx = BLOCK_LENGTH / 2 + PLAN_MARGIN
    by = BLOCK_WIDTH / 2 + PLAN_MARGIN
    for rear, front, half_width in BODY_OUTLINE:
        half_length = (front - rear) / 2
        centre = (front + rear) / 2
        x = pose.x + centre*c
        y = pose.y + centre*s
        for longitudinal in (rear, front):
            for lateral in (-half_width, half_width):
                corner_x = pose.x + longitudinal*c - lateral*s
                corner_y = pose.y + longitudinal*s + lateral*c
                low, high = road_bounds(corner_x)
                if not low + PLAN_MARGIN <= corner_y <= high - PLAN_MARGIN:
                    return False
        for index in range(3):
            dx = index * BLOCK_SPACING - x
            dy = first_side * (-1)**index * ROW_OFFSET - y
            # Separating axes of the rotated footprint and axis-aligned box.
            if abs(dx) >= bx + abs(c)*half_length + abs(s)*half_width:
                continue
            if abs(dy) >= by + abs(s)*half_length + abs(c)*half_width:
                continue
            if abs(dx*c + dy*s) >= half_length + abs(c)*bx + abs(s)*by:
                continue
            if abs(-dx*s + dy*c) >= half_width + abs(s)*bx + abs(c)*by:
                continue
            return False
    return True


def plan(start, first_side):
    """Search forward differential-drive arcs while checking the swept footprint."""
    def key(pose):
        return round(pose.x / .022), round(pose.y / .016), round(pose.yaw / .115)

    def estimate(pose):
        return max(0.0, EXIT_X - pose.x) + 0.55*abs(pose.y) + 0.12*abs(pose.yaw)

    serial = count()
    queue = [(estimate(start), next(serial), 0.0, start, (start,))]
    best = {key(start): 0.0}
    for _ in range(7000):
        if not queue:
            break
        _, _, cost, pose, path = heappop(queue)
        if cost > best[key(pose)]:
            continue
        if pose.x >= EXIT_X and abs(pose.y) <= .055 and abs(pose.yaw) <= .19:
            return path
        if pose.x > EXIT_X + .14:
            continue
        for angle in (0.0, -0.11, 0.11, -0.22, 0.22):
            target = advance(pose, STEP, angle)
            if abs(target.yaw) > .90:
                continue
            node = key(target)
            next_cost = cost + STEP + 0.020*abs(angle) + 0.007*abs(target.yaw)
            if next_cost >= best.get(node, math.inf):
                continue
            if not traversable(advance(pose, STEP/2, angle/2), first_side):
                continue
            if not traversable(target, first_side):
                continue
            best[node] = next_cost
            heappush(queue, (next_cost + estimate(target), next(serial), next_cost, target, path+(target,)))
    return None


def swept_clear(points, speed, turn):
    """Check the latest laser hits along the next short arc, including the body."""
    for duration in (0.0, 0.16, 0.34):
        pose = advance(Pose(0.0, 0.0, 0.0), speed * duration, turn * duration)
        c, s = math.cos(pose.yaw), math.sin(pose.yaw)
        relative = (points - (pose.x, pose.y)) @ np.array(((c, -s), (s, c)))
        x, y = relative.T
        for rear, front, half_width in BODY_OUTLINE:
            if np.any((x > rear - COLLISION_MARGIN) & (x < front + COLLISION_MARGIN)
                      & (np.abs(y) < half_width + COLLISION_MARGIN)):
                return False
    return True


class Construction:
    def __init__(self, speed):
        if not math.isfinite(speed) or not 0 < speed <= 0.15:
            raise ValueError('construction_speed must be in (0, 0.15]')
        self.speed = speed
        self.path = None
        self.pose = None
        self.previous_odom = None
        self.done = False
        self.pose_jump = False

    def begin(self, pose, side, odometry):
        self.path = plan(pose, side)
        self.pose = pose
        self.previous_odom = odometry
        return self.path is not None

    def update_pose(self, odometry, heading):
        point = odometry.pose.pose.position
        last = self.previous_odom.pose.pose.position
        if odometry.header.stamp != self.previous_odom.header.stamp:
            travel = math.hypot(point.x - last.x, point.y - last.y)
            if travel > 0.15:
                self.pose_jump = True
                return
            if odometry.twist.twist.linear.x < 0:
                travel = -travel
            mid = (self.pose.yaw + heading) / 2
            self.pose = Pose(self.pose.x + travel*math.cos(mid),
                             self.pose.y + travel*math.sin(mid), heading)
            self.previous_odom = odometry

    def command(self, points, odometry, heading):
        self.update_pose(odometry, heading)
        if self.pose_jump:
            return 'construction_pose_jump', 0.0, 0.0
        if self.pose.x >= self.path[-1].x - .018:
            self.done = True
            return 'construction_complete', 0.0, 0.0
        target = next((p for p in self.path if p.x >= self.pose.x + LOOKAHEAD), self.path[-1])
        bearing = math.atan2(target.y - self.pose.y, target.x - self.pose.x)
        delta = math.remainder(bearing - self.pose.yaw, math.tau)
        turn = max(-.65, min(.65, 2.0*self.speed*math.sin(delta) / LOOKAHEAD))
        if not swept_clear(points, self.speed, turn):
            return 'construction_blocked', 0.0, 0.0
        return 'construction_bypass', self.speed, turn
