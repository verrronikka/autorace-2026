"""Camera, model and perception for stationary checks on Orange Pi."""
from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    project = Path(get_package_share_directory('robocar_autorace'))
    robot = Path(get_package_share_directory('robocar_description'))
    return LaunchDescription([
        DeclareLaunchArgument('video_device'),
        IncludeLaunchDescription(PythonLaunchDescriptionSource(
            str(robot / 'launch' / 'description.launch.py'))),
        Node(package='v4l2_camera', executable='v4l2_camera_node',
             namespace='camera', output='screen', parameters=[{
                 'video_device': LaunchConfiguration('video_device'),
                 'pixel_format': 'YUYV',
                 'output_encoding': 'rgb8',
                 'image_size': [640, 480],
                 'time_per_frame': [1, 30],
                 'camera_frame_id': 'camera_optical_frame',
                 'use_sim_time': False,
             }]),
        Node(package='robocar_autorace', executable='perception.py',
             name='perception', output='screen',
             parameters=[str(project / 'config' / 'params_robot.yaml'),
                         {'use_sim_time': False}]),
    ])
