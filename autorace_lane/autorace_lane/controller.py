import math

import cv2
from cv_bridge import CvBridge, CvBridgeError
from geometry_msgs.msg import TwistStamped
from nav_msgs.msg import Odometry
import numpy as np
from rcl_interfaces.msg import ParameterDescriptor
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import Image, Imu, LaserScan
from std_msgs.msg import Float32, String
from tf2_ros import Buffer, TransformException, TransformListener

from .construction import Construction, road_yaw, survey
from .detector import LaneDetector
from .start_brake import Stage, StartBrakeMission, TrafficLight


class LaneController(Node):
    def __init__(self):
        super().__init__('lane_controller')
        self.declare_parameter('drive_enabled', False)
        self.detector = LaneDetector(
            self.setting('roi_top', 0.445),
            self.setting('roi_bottom', 0.64),
            self.setting('sample_row', 0.54),
            self.setting('horizon', 0.413),
            self.setting('lane_width_slope', 4.9),
            self.setting('yellow_low', [15, 100, 120]),
            self.setting('yellow_high', [40, 255, 255]),
            self.setting('white_low', [0, 0, 180]),
            self.setting('white_high', [179, 65, 255]),
        )
        self.speed = self.setting('linear_speed', 0.14)
        self.single_edge_scale = self.setting('single_edge_speed_scale', 0.65)
        self.max_angular = self.setting('max_angular_speed', 0.85)
        self.kp = self.setting('kp', 1.25)
        self.ki = self.setting('ki', 0.0)
        self.kd = self.setting('kd', 0.0)
        self.integral_limit = self.setting('integral_limit', 0.35)
        self.camera_timeout = self.setting('camera_timeout', 0.4)
        self.scan_timeout = self.setting('scan_timeout', 0.4)
        self.obstacle_range = self.setting('obstacle_range', 0.35)
        self.front_half_angle = math.radians(self.setting('front_half_angle_deg', 25.0))
        self.base_frame = self.setting('base_frame', 'base_footprint')
        limits = (self.speed, self.max_angular, self.kp, self.ki, self.kd,
                  self.integral_limit, self.camera_timeout, self.scan_timeout,
                  self.obstacle_range, self.front_half_angle)
        if any(not math.isfinite(value) or value < 0 for value in limits):
            raise ValueError('Gains, limits and timeouts must be finite and nonnegative')
        if not 0 < self.single_edge_scale <= 1:
            raise ValueError('single_edge_speed_scale must be in (0, 1]')
        self.bridge = CvBridge()
        self.transforms = Buffer(node=self)
        self.transform_listener = TransformListener(self.transforms, self)
        self.image_time = None
        self.scan = None
        self.error = None
        self.paired = True
        self.previous_error = None
        self.previous_stamp = None
        self.integral = 0.0
        self.angular = 0.0
        self.last_status = None
        self.mission = None
        self.construction = None
        self.odometry = None
        self.imu = None
        if self.setting('start_brake_mission', False):
            self.signal = TrafficLight(
                self.setting('signal_roi', [0.24, 0.30, 0.40, 0.425]),
                self.setting('signal_green_low', [42, 150, 175]),
                self.setting('signal_green_high', [96, 255, 255]),
                self.setting('signal_min_pixels', 8),
            )
            self.mission = StartBrakeMission(
                green_frames=self.setting('signal_confirm_frames', 3),
                stop_distance=self.setting('brake_stop_distance', 2.72),
                hold_seconds=self.setting('brake_hold_seconds', 1.15),
                approach_distance=self.setting('brake_approach_distance', 0.32),
                launch_speed=self.setting('approach_speed', 0.11),
                speed_limit=self.setting('acceleration_speed', 0.30),
            )
        if self.setting('construction_bypass', False):
            self.construction = Construction(self.setting('construction_speed', 0.075))
            self.create_subscription(Imu, '/imu', self.on_imu, qos_profile_sensor_data)
        if self.mission or self.construction:
            self.odom_timeout = self.setting('odom_timeout', 0.4)
            self.create_subscription(Odometry, '/odom', self.on_odometry, qos_profile_sensor_data)

        self.command_publisher = self.create_publisher(TwistStamped, '/cmd_vel', 10)
        self.status_publisher = self.create_publisher(String, '~/status', 10)
        self.debug_publisher = self.create_publisher(Image, '~/debug_image', qos_profile_sensor_data)
        self.error_publisher = self.create_publisher(Float32, '~/tracking_error', 10)
        self.create_subscription(Image, '/camera/image_raw', self.on_image, qos_profile_sensor_data)
        self.create_subscription(LaserScan, '/scan', self.on_scan, qos_profile_sensor_data)
        self.create_timer(0.05, self.control)

    def setting(self, name, default):
        return self.declare_parameter(name, default, ParameterDescriptor(read_only=True)).value

    def on_image(self, message):
        self.image_time = Time.from_msg(message.header.stamp)
        try:
            frame = self.bridge.imgmsg_to_cv2(message, desired_encoding='bgr8')
            result = self.detector.detect(frame)
            if self.mission and self.mission.stage == Stage.WAIT_GREEN:
                green = self.signal.is_green(frame)
                self.mission.observe_light(green, self.image_time.nanoseconds)
                left, top, right, bottom = self.signal.box(frame)
                color = (0, 220, 0) if green else (0, 120, 255)
                cv2.rectangle(result.debug, (left, top), (right, bottom), color, 2)
        except (CvBridgeError, cv2.error, ValueError):
            self.image_time = None
            self.error = None
            return

        self.error = result.error
        self.paired = result.paired
        if self.debug_publisher.get_subscription_count():
            debug = self.bridge.cv2_to_imgmsg(result.debug, encoding='bgr8')
            debug.header = message.header
            self.debug_publisher.publish(debug)
        if self.error is not None:
            self.error_publisher.publish(Float32(data=self.error))

    def on_odometry(self, message):
        self.odometry = message

    def on_imu(self, message):
        self.imu = message

    def on_scan(self, message):
        self.scan = message

    def lidar_status(self, now):
        scan = self.scan
        if scan is None or not self.is_fresh(now, Time.from_msg(scan.header.stamp), self.scan_timeout):
            return 'scan_stale', None
        try:
            transform = self.transforms.lookup_transform(
                self.base_frame, scan.header.frame_id, Time()
            ).transform
            rotation = transform.rotation
        except TransformException:
            return 'scan_transform_unavailable', None

        # Rotate bearings into the robot frame before deciding what is in front.
        yaw = math.atan2(
            2 * (rotation.w * rotation.z + rotation.x * rotation.y),
            1 - 2 * (rotation.y ** 2 + rotation.z ** 2),
        )
        ranges = np.asarray(scan.ranges)
        bearings = scan.angle_min + scan.angle_increment * np.arange(ranges.size) + yaw
        front = ranges[np.cos(bearings) >= math.cos(self.front_half_angle)]
        valid = (front >= scan.range_min) & (front <= scan.range_max) & np.isfinite(front)
        if not (np.any(valid) or np.any(np.isposinf(front))):
            return 'scan_invalid', None
        status = 'obstacle' if np.any(front[valid] < self.obstacle_range) else None
        if self.construction and not self.construction.done:
            measured = np.isfinite(ranges) & (ranges >= scan.range_min) & (ranges <= scan.range_max)
            translation = transform.translation
            points = np.column_stack((
                ranges[measured]*np.cos(bearings[measured]) + translation.x,
                ranges[measured]*np.sin(bearings[measured]) + translation.y,
            ))
        else:
            points = None
        return status, points

    @staticmethod
    def is_fresh(now, stamp, timeout):
        if stamp is None:
            return False
        age = (now - stamp).nanoseconds * 1e-9
        return 0 <= age < timeout

    def steering(self):
        if self.image_time == self.previous_stamp:
            return self.angular
        derivative = 0.0
        if self.previous_stamp is not None:
            dt = (self.image_time - self.previous_stamp).nanoseconds * 1e-9
            if 0 < dt < self.camera_timeout:
                derivative = (self.error - self.previous_error) / dt
                candidate = max(-self.integral_limit, min(
                    self.integral_limit, self.integral + self.error * dt
                ))
                effort = self.kp * self.error + self.kd * derivative + self.ki * candidate
                if abs(effort) <= self.max_angular or effort * self.error < 0:
                    self.integral = candidate

        effort = self.kp * self.error + self.kd * derivative + self.ki * self.integral
        self.angular = max(-self.max_angular, min(self.max_angular, effort))
        self.previous_stamp = self.image_time
        self.previous_error = self.error
        return self.angular

    def stop_reason(self, now, lidar):
        if not self.is_fresh(now, self.image_time, self.camera_timeout):
            return 'camera_stale'
        if lidar is not None:
            return lidar
        if self.error is None:
            return 'lane_lost'
        if not self.get_parameter('drive_enabled').value:
            return 'preview'
        if self.mission and self.mission.stage != Stage.CRUISE:
            if not self.odom_fresh(now):
                return 'odom_stale'
        return None

    def odom_fresh(self, now):
        return self.odometry is not None and self.is_fresh(
            now, Time.from_msg(self.odometry.header.stamp), self.odom_timeout
        )

    def construction_command(self, now, lidar, points, stop_command):
        course = self.construction
        if not course or course.done or points is None or lidar not in (None, 'obstacle'):
            return None
        if self.mission and self.mission.stage != Stage.CRUISE:
            return None
        if not self.get_parameter('drive_enabled').value:
            return None
        if not self.is_fresh(now, self.image_time, self.camera_timeout):
            return None
        if (not self.odom_fresh(now) or self.imu is None
                or not self.is_fresh(now, Time.from_msg(self.imu.header.stamp), self.odom_timeout)):
            return ('construction_pose_stale', 0.0, 0.0) if course.pose else None
        heading = road_yaw(self.imu)
        position = self.odometry.pose.pose.position
        if not all(math.isfinite(value) for value in (heading, position.x, position.y)):
            return ('construction_pose_invalid', 0.0, 0.0) if course.pose else None
        if self.imu.orientation_covariance[0] == -1.0:
            return ('construction_pose_invalid', 0.0, 0.0) if course.pose else None
        if course.path:
            return course.command(points, self.odometry, heading)
        if course.pose is not None:
            return 'construction_no_path', 0.0, 0.0
        if abs(heading) > 0.33 or abs(self.odometry.twist.twist.angular.z) > 0.35:
            return None
        entry = survey(points, heading)
        if entry is None:
            return None

        self.command_publisher.publish(stop_command)
        pose, side = entry
        if not course.begin(pose, side, self.odometry):
            return 'construction_no_path', 0.0, 0.0
        self.get_logger().info(f'Construction layout: first box on robot {"left" if side > 0 else "right"}')
        return 'construction_ready', 0.0, 0.0

    def control(self):
        now = self.get_clock().now()
        command = TwistStamped()
        command.header.stamp = now.to_msg()
        command.header.frame_id = self.base_frame
        lidar, points = self.lidar_status(now)
        bypass = self.construction_command(now, lidar, points, command)
        if bypass is not None:
            status, command.twist.linear.x, command.twist.angular.z = bypass
            speed = 0.0  # The lane regulator is idle throughout the manoeuvre.
        else:
            status = self.stop_reason(now, lidar)
            speed = 0.0
            if status is None:
                if self.mission:
                    status, speed = self.mission.target_speed(self.odometry, now, self.speed)
                else:
                    status, speed = 'tracking', self.speed
            elif self.mission:
                self.mission.interrupt()

        if speed > 0.0:
            scale = 1.0 if self.paired else self.single_edge_scale
            command.twist.linear.x = scale * speed
            command.twist.angular.z = self.steering()
        else:
            self.previous_stamp = None
            self.previous_error = None
            self.integral = 0.0
            self.angular = 0.0
        self.command_publisher.publish(command)
        self.status_publisher.publish(String(data=status))
        if status != self.last_status:
            self.get_logger().info(f'Status: {status}')
            self.last_status = status


def main():
    rclpy.init()
    node = LaneController()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
