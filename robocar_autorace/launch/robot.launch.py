"""AutoRace 2026 pipeline on the REAL robot (Orange Pi 5): perception + mission + recorder.

    ros2 launch robocar_autorace robot.launch.py
    ros2 launch robocar_autorace robot.launch.py image_topic:=/camera/image_raw
    ros2 launch robocar_autorace robot.launch.py record:=false

The robot's own runtime (robocar_runtime, ArduPilot) owns the drive input,
/odom, /scan and the drive enable - this launch adds only the brain. Everything
that drives the motors goes through the runtime's input (TwistStamped, frame
base_link, ROS clock stamp), exactly like in the simulator. Its name is /cmd_vel
(the runtime's own input) unless the runtime was started with a remap, e.g.
`-r /cmd_vel:=/teleop07/drive` -> cmd_topic:=/teleop07/drive. run_robot.sh lists
the topics it can see before starting.
Speed is closed-loop there (speed_loop in params_robot.yaml): the input to the
real drive is not a speed.

The stock runtime clamps its input to 0.10 m/s and 0.30 rad/s (robocar_runtime/core.py,
ControlGuard) - on robot 07 the motors do not start below such inputs. The course allowed
any reasonable limits (22.12.2026): install_robot.sh raises them in the runtime's code
(core.py.stock is the stock file); the runtime must be restarted after that. run_robot.sh
shows whether the limits are raised.

Arming: start_mode=auto arms the mission `autostart_delay_s` seconds after
launch (the drive must be enabled by then). To arm by hand instead, set
start_mode:=service and call
    ros2 service call /mission/enable std_srvs/srv/SetBool "{data: true}"

The ladder (docs/лестница_баллов.md) - how far this run goes:
    level:=0   traffic light + braking zone, then the robot stands          11 points
    level:=1   + bumps and zigzag, stops before the construction blocks    19-21
    level:=2   + the three blocks, stops behind them                       28-30
    level:=3   + parking nose first, stays in the cell                     35-37
    level:=4   the full lap (default)                                      50

Perception only (to record what the camera sees while the robot is pushed
along the track by hand):
    ros2 launch robocar_autorace robot.launch.py mission:=false
"""
from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def launch_setup(context):
    arg = lambda n, d='': LaunchConfiguration(n).perform(context) or d
    flag = lambda n, d='true': arg(n, d).lower() == 'true'
    pkg_a = Path(get_package_share_directory('robocar_autorace'))
    params = str(pkg_a / 'config' / 'params_robot.yaml')
    B = lambda v: ParameterValue(bool(v), value_type=bool)   # plain False would arrive as [False]
    base = {'start_mode': arg('start_mode', 'auto')}     # a dict, not a list: a list item in parameters is taken for a parameter file
    nodes = []

    def node(exe, name, extra, **kw):
        return Node(package='robocar_autorace', executable=exe, name=name, output='screen',
                    parameters=[params, base, extra], **kw)

    if flag('perception'):
        nodes.append(node('perception.py', 'perception', {
            'image_topic': arg('image_topic', '/camera/image_raw'),
            'info_topic': arg('info_topic', '/camera/camera_info'),
            'scan_topic': arg('scan_topic', '/scan'),
            'base_frame': arg('base_frame', 'base_footprint'),
            'camera_frame': arg('camera_frame', 'camera_optical_frame'),
            'debug': B(flag('debug', 'true'))}))
    if flag('mission'):
        nodes.append(node('mission.py', 'mission', {
            'cmd_topic': arg('cmd_topic', '/cmd_vel'), 'odom_topic': arg('odom_topic', '/odom'),
            'autostart_delay_s': float(arg('autostart', '10')),
            'speed_loop': int(flag('speed_loop', 'true')),       # the mission declares it as an integer, not a bool
            'park_enabled': B(flag('park', 'false')), 'level': int(arg('level', '4'))}))
    if flag('record'):
        nodes.append(node('recorder.py', 'recorder', {
            'image_topic': '/perception/debug_image' if arg('view', 'debug') == 'debug' else arg('image_topic', '/camera/image_raw'),
            'fallback_image_topic': arg('image_topic', '/camera/image_raw'),
            'odom_topic': arg('odom_topic', '/odom'),
            'map_png': str(pkg_a / 'maps' / 'map_bird.png'),
            'snap_every_s': float(arg('snap', '5')),       # one JPEG every N s, to send back easily
            'out_dir': arg('out_dir', '~/autorace_runs')}))
    return nodes


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument('image_topic', default_value='/camera/image_raw'),
        DeclareLaunchArgument('info_topic', default_value='/camera/camera_info'),
        DeclareLaunchArgument('scan_topic', default_value='/scan'),
        DeclareLaunchArgument('odom_topic', default_value='/odom'),
        DeclareLaunchArgument('cmd_topic', default_value='/cmd_vel'),        # the runtime's own input
        DeclareLaunchArgument('base_frame', default_value='base_footprint'),
        DeclareLaunchArgument('camera_frame', default_value='camera_optical_frame'),
        DeclareLaunchArgument('start_mode', default_value='auto', choices=['auto', 'service']),
        DeclareLaunchArgument('autostart', default_value='10'),
        DeclareLaunchArgument('park', default_value='false'),
        DeclareLaunchArgument('level', default_value='4', choices=['0', '1', '2', '3', '4']),
        DeclareLaunchArgument('speed_loop', default_value='true'),
        DeclareLaunchArgument('perception', default_value='true'),
        DeclareLaunchArgument('mission', default_value='true'),
        DeclareLaunchArgument('record', default_value='true'),
        DeclareLaunchArgument('debug', default_value='true', description='Perception debug image /perception/debug_image'),
        DeclareLaunchArgument('view', default_value='debug', choices=['debug', 'camera']),
        DeclareLaunchArgument('out_dir', default_value='~/autorace_runs'),
        DeclareLaunchArgument('snap', default_value='5'),
        OpaqueFunction(function=launch_setup),
    ])
