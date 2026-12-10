from enum import Enum
import math

import cv2
import numpy as np


class Stage(Enum):
    WAIT_GREEN = 'wait_green'
    ACCELERATE = 'accelerating'
    BRAKE = 'brake_stop'
    CRUISE = 'tracking'


class TrafficLight:
    def __init__(self, roi, green_low, green_high, min_pixels):
        left, top, right, bottom = roi
        if not (0 <= left < right <= 1 and 0 <= top < bottom <= 1):
            raise ValueError('signal_roi expects [left, top, right, bottom] within the frame')
        self.roi = roi
        self.green_low = np.array(green_low, dtype=np.uint8)
        self.green_high = np.array(green_high, dtype=np.uint8)
        self.min_pixels = min_pixels

    def box(self, frame):
        height, width = frame.shape[:2]
        left, top, right, bottom = self.roi
        return int(left * width), int(top * height), int(right * width), int(bottom * height)

    def is_green(self, frame):
        left, top, right, bottom = self.box(frame)
        hsv = cv2.cvtColor(frame[top:bottom, left:right], cv2.COLOR_BGR2HSV)
        green = cv2.inRange(hsv, self.green_low, self.green_high)
        red = cv2.inRange(hsv, (0, 140, 170), (10, 255, 255))
        red |= cv2.inRange(hsv, (170, 140, 170), (179, 255, 255))
        yellow = cv2.inRange(hsv, (12, 140, 170), (41, 255, 255))
        height, width = frame.shape[:2]
        minimum = max(3, round(self.min_pixels * width * height / (640 * 480)))

        def lit(mask):
            _, _, stats, _ = cv2.connectedComponentsWithStats(mask)
            return np.any(stats[1:, cv2.CC_STAT_AREA] >= minimum)

        return bool(lit(green) and not (lit(red) or lit(yellow)))


class StartBrakeMission:
    def __init__(self, *, green_frames, stop_distance, hold_seconds, approach_distance,
                 launch_speed, speed_limit):
        if green_frames < 1:
            raise ValueError('signal_confirm_frames must be at least one')
        limits = (stop_distance, hold_seconds, approach_distance, launch_speed, speed_limit)
        if any(not math.isfinite(value) or value <= 0 for value in limits):
            raise ValueError('Mission distances, timing, and speeds must be positive and finite')
        if not (approach_distance < stop_distance and launch_speed <= speed_limit):
            raise ValueError('Invalid braking distance or launch speed')
        self.stage = Stage.WAIT_GREEN
        self.green_frames = green_frames
        self.stop_distance = stop_distance
        self.hold_seconds = hold_seconds
        self.approach_distance = approach_distance
        self.launch_speed = launch_speed
        self.speed_limit = speed_limit
        self.green_count = 0
        self.last_frame_ns = None
        self.stationary_since = None
        self.origin = None

    def observe_light(self, green, stamp_ns):
        if self.stage != Stage.WAIT_GREEN or stamp_ns == self.last_frame_ns:
            return
        if self.last_frame_ns is not None and not 0 < stamp_ns - self.last_frame_ns <= 250_000_000:
            self.green_count = 0
        self.last_frame_ns = stamp_ns
        self.green_count = self.green_count + 1 if green else 0

    def interrupt(self):
        self.green_count = 0
        self.stationary_since = None

    def target_speed(self, odometry, now, cruise_speed):
        if self.stage == Stage.CRUISE:
            return self.stage.value, cruise_speed

        pose = odometry.pose.pose
        if self.stage == Stage.WAIT_GREEN:
            if self.green_count < self.green_frames:
                return self.stage.value, 0.0
            q = pose.orientation
            yaw = math.atan2(2.0 * (q.w*q.z + q.x*q.y), 1.0 - 2.0 * (q.y*q.y + q.z*q.z))
            self.origin = (pose.position.x, pose.position.y, math.cos(yaw), math.sin(yaw))
            self.stage = Stage.ACCELERATE

        if self.stage == Stage.ACCELERATE:
            x0, y0, forward_x, forward_y = self.origin
            distance = (pose.position.x - x0) * forward_x + (pose.position.y - y0) * forward_y
            remaining = self.stop_distance - distance
            if remaining > 0:
                fraction = min(1.0, max(0.0, distance) / self.approach_distance,
                               remaining / self.approach_distance)
                speed = self.launch_speed + (self.speed_limit - self.launch_speed) * fraction
                return self.stage.value, speed
            self.stage = Stage.BRAKE

        twist = odometry.twist.twist
        if abs(twist.linear.x) > 0.01 or abs(twist.angular.z) > 0.03:
            self.stationary_since = None
        elif self.stationary_since is None:
            self.stationary_since = now
        elif (now - self.stationary_since).nanoseconds * 1e-9 >= self.hold_seconds:
            self.stage = Stage.CRUISE
            return self.stage.value, cruise_speed
        return self.stage.value, 0.0
