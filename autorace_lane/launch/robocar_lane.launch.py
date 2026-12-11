from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    bringup_share = Path(get_package_share_directory('robot_bringup'))
    lane_share = Path(get_package_share_directory('autorace_lane'))
    return LaunchDescription([
        DeclareLaunchArgument('start_simulator', default_value='true'),
        DeclareLaunchArgument('drive', default_value='false'),
        DeclareLaunchArgument('start_brake', default_value='false'),
        DeclareLaunchArgument('construction', default_value='false'),
        DeclareLaunchArgument('camera_topic', default_value='/camera/image_raw'),
        DeclareLaunchArgument('rviz', default_value='false'),
        DeclareLaunchArgument('gz_args', default_value='-r autorace_2026.sdf'),
        DeclareLaunchArgument('params_file', default_value=str(lane_share / 'config/lane.yaml')),
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(
                str(bringup_share / 'launch/autorace_2026.launch.py')
            ),
            condition=IfCondition(LaunchConfiguration('start_simulator')),
            launch_arguments={
                'rviz': LaunchConfiguration('rviz'),
                'gz_args': LaunchConfiguration('gz_args'),
            }.items(),
        ),
        Node(
            package='autorace_lane',
            executable='lane_controller',
            name='lane_controller',
            remappings=[('/camera/image_raw', LaunchConfiguration('camera_topic'))],
            output='screen',
            parameters=[
                LaunchConfiguration('params_file'),
                {
                    'use_sim_time': True,
                    'drive_enabled': ParameterValue(LaunchConfiguration('drive'), value_type=bool),
                    'construction_bypass': ParameterValue(
                        LaunchConfiguration('construction'), value_type=bool
                    ),
                    'start_brake_mission': ParameterValue(
                        LaunchConfiguration('start_brake'), value_type=bool
                    ),
                },
            ],
        ),
    ])
