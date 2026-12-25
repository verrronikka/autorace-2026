"""AutoRace 2026 in Gazebo: track + robocar + the full pipeline + run recorder.

    ros2 launch robocar_autorace sim.launch.py                      # headless, full pipeline
    ros2 launch robocar_autorace sim.launch.py gui:=true            # Gazebo GUI
    ros2 launch robocar_autorace sim.launch.py effects:=false       # clean camera, no glare/people
    ros2 launch robocar_autorace sim.launch.py control_latency:=0.08  # +80 ms control link
    ros2 launch robocar_autorace sim.launch.py occupied_cell:=right blocks:=rll
    ros2 launch robocar_autorace sim.launch.py mission:=false       # drive by hand

Signal chain (same names as the real robot contract):
    gz camera -> /camera/image_raw_clean -> camera_effects -> /camera/image_raw
    -> perception -> mission -> /cmd_vel (TwistStamped) -> adapter -> /sim/cmd_vel -> gz

Manual drive with mission:=false:
    ros2 service call /robocar/enable_control std_srvs/srv/SetBool "{data: true}"
    ros2 topic pub -r 10 /cmd_vel geometry_msgs/msg/TwistStamped \
        "{header: {frame_id: base_link}, twist: {linear: {x: 0.15}}}"
"""
import os
import tempfile
from pathlib import Path

import xacro
import yaml
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue

SPAWN = {'x': '-1.525', 'y': '-1.69', 'z': '0.05', 'yaw': '0'}      # start line, heading +x
WORLD = 'autorace2026'

# one Gazebo partition for every process of this launch (world, bridge, spawner, judge)
SIM_ENV = {'GZ_PARTITION': WORLD, 'GZ_IP': '127.0.0.1',
           'ROS_AUTOMATIC_DISCOVERY_RANGE': 'LOCALHOST'}   # multicast discovery is flaky in WSL2


def launch_setup(context):
    arg = lambda n, d='': LaunchConfiguration(n).perform(context) or d
    flag = lambda n, d='false': arg(n, d).lower() == 'true'
    B = lambda v: ParameterValue(bool(v), value_type=bool)   # plain False would arrive as [False]
    pkg_g = Path(get_package_share_directory('robocar_gazebo'))
    pkg_a = Path(get_package_share_directory('robocar_autorace'))
    desc_pkg = get_package_share_directory('robocar_description')
    params = str(pkg_a / 'config' / 'params_sim.yaml')

    gui = flag('gui')
    effects = flag('effects', 'true')
    mission_on = flag('mission', 'true')
    record = flag('record', 'true')

    # 1. robot description (package:// URIs are fine for RSP / TF)
    robot_xml = xacro.process_file(
        str(pkg_g / 'urdf' / 'robocar_sim.urdf.xacro'),
        mappings={'camera_rpy': arg('camera_rpy', '0 0.2 0'), 'camera_hz': '15', 'lidar_hz': '10',
                  'geometry_yaml': str(Path(desc_pkg) / 'config' / 'geometry.yaml')}).toxml()
    # 2. gz copy: gz cannot resolve package://, rewrite to absolute file://
    gz_urdf = Path(tempfile.gettempdir()) / 'robocar_sim_gz.urdf'
    gz_urdf.write_text(robot_xml.replace('package://robocar_description', f'file://{desc_pkg}'),
                       encoding='utf-8')

    env = dict(os.environ)
    env.update(SIM_ENV)
    env['GZ_SIM_RESOURCE_PATH'] = str(pkg_g / 'models') + os.pathsep + env.get('GZ_SIM_RESOURCE_PATH', '')
    if not gui:
        # headless offscreen rendering: llvmpipe keeps RTF 1.0 on WSL2
        # (d3d12 offscreen readback is pathologically slow there)
        env.pop('GALLIUM_DRIVER', None)
    gz_cmd = ['gz', 'sim', '-v', '3', '-r', str(pkg_g / 'worlds' / f'{WORLD}.sdf')]
    if not gui:
        gz_cmd += ['-s', '--headless-rendering']
    gz_sim = ExecuteProcess(cmd=gz_cmd, output='screen', env=env,
                            additional_env={'GZ_SIM_RESOURCE_PATH': env['GZ_SIM_RESOURCE_PATH']})

    # the spawner retries until the robot's gz topics exist (a create that starts
    # before the world is up can wait forever)
    spawn_cmd = ('for i in $(seq 1 15); do '
                 f'timeout 40 ros2 run ros_gz_sim create -world {WORLD} -file {gz_urdf} -name robocar '
                 f"-x {SPAWN['x']} -y {SPAWN['y']} -z {SPAWN['z']} -Y {SPAWN['yaw']} >/dev/null 2>&1; "
                 'if gz topic -l 2>/dev/null | grep -q "/model/robocar/odometry"; then echo "robocar spawned"; exit 0; fi; '
                 'sleep 2; done; echo "SPAWN FAILED"; exit 1')
    spawn = ExecuteProcess(cmd=['bash', '-c', spawn_cmd], output='screen', additional_env=SIM_ENV)

    def node(pkg, exe, name, extra=None, **kw):
        """Node with config/params_sim.yaml plus the launch-argument overrides.

        How ROS 2 Jazzy merges node parameters (measured with a test launch):
          * a plain dict ({'enabled': False}) LOSES to any section of a
            parameter file that names the node, whatever the order (so
            `effects:=false` silently did nothing while `enabled: true` sat in
            the YAML);
          * a `/**` section also loses to a section with the exact node name;
          * sections with the exact node name win in file order: last wins.
        So the overrides go to their own YAML file, keyed by the node name, LAST."""
        p = [{'use_sim_time': B(True)}, params]
        if extra:
            f = Path(tempfile.gettempdir()) / f'robocar_launch_{name}.yaml'
            f.write_text(yaml.safe_dump({f'/{name}': {'ros__parameters': dict(extra)}}), encoding='utf-8')
            p.append(str(f))
        return Node(package=pkg, executable=exe, name=name, output='screen', parameters=p,
                    additional_env=SIM_ENV, **kw)

    nodes = [
        gz_sim,
        spawn,
        Node(package='robot_state_publisher', executable='robot_state_publisher', output='screen',
             parameters=[{'robot_description': ParameterValue(robot_xml, value_type=str), 'use_sim_time': B(True)}],
             additional_env=SIM_ENV),
        Node(package='ros_gz_bridge', executable='parameter_bridge', output='screen',
             parameters=[{'config_file': str(pkg_a / 'config' / 'sim_bridge.yaml'), 'use_sim_time': B(True)}],
             additional_env=SIM_ENV),
        node('robocar_gazebo', 'odom_tf_relay.py', 'odom_relay'),
        node('robocar_autorace', 'camera_effects.py', 'camera_effects', {'enabled': effects}),
        node('robocar_autorace', 'perception.py', 'perception',
             {'image_topic': '/camera/image_raw' if effects else '/camera/image_raw_clean'}),
        node('robocar_autorace', 'adapter.py', 'sim_adapter',
             {'control_latency_s': float(arg('control_latency', '0'))}),
        node('robocar_autorace', 'judge.py', 'sim_judge',
             {'meta_file': str(pkg_g / 'config' / 'props_meta.yaml'),
              'occupied_cell': arg('occupied_cell', 'left'), 'blocks': arg('blocks', 'alt'),
              'seed': int(arg('seed', '-1'))}),
    ]
    if mission_on:
        nodes.append(node('robocar_autorace', 'mission.py', 'mission',
                          {'park_enabled': flag('park', 'true'),
                           'autostart_delay_s': float(arg('autostart', '3')),
                           's_start': float(arg('start_s', '0')), 'level': int(arg('level', '4'))}))
    if record:
        nodes.append(node('robocar_autorace', 'recorder.py', 'recorder',
                          {'map_png': str(pkg_g / 'maps' / 'map_bird.png'),
                           'truth_world': WORLD,        # trail = true pose; /odom drifts in the sim
                           'out_dir': arg('out_dir', '~/autorace_runs'),
                           'image_topic': '/perception/debug_image' if arg('view', 'debug') == 'debug'
                           else '/camera/image_raw', 'cmd_topic': '/cmd_vel',
                           'snap_every_s': float(arg('snap', '0'))}))
    # optional top-down debug camera over the track (extra rendering load; off by default)
    if flag('track_cam'):
        nodes.append(ExecuteProcess(
            cmd=['bash', '-c',
                 f'for i in $(seq 1 30); do sleep 3; timeout 40 ros2 run ros_gz_sim create -world {WORLD} '
                 f'-name track_cam -file {pkg_g / "models" / "track_cam" / "model.sdf"} '
                 f'-x 0 -y 0 -z 7.0 -R 0 -P 1.5708 -Y 1.5708 >/dev/null 2>&1 && exit 0; done'],
            output='screen', additional_env=SIM_ENV))
        nodes.append(Node(package='ros_gz_bridge', executable='parameter_bridge', name='track_cam_bridge',
                          output='screen', arguments=['/track_cam@sensor_msgs/msg/Image[gz.msgs.Image'],
                          additional_env=SIM_ENV))
    if flag('rviz'):
        nodes.append(Node(package='rviz2', executable='rviz2', output='screen',
                          arguments=['-d', str(pkg_g / 'rviz' / 'autorace_kit.rviz')],
                          parameters=[{'use_sim_time': B(True)}], additional_env=SIM_ENV))
    return nodes


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument('gui', default_value='false', description='Gazebo GUI (client)'),
        DeclareLaunchArgument('rviz', default_value='false', description='Start RViz2'),
        DeclareLaunchArgument('track_cam', default_value='false', description='Top-down debug camera /track_cam'),
        DeclareLaunchArgument('effects', default_value='true',
                              description='Realistic camera: latency, glare, exposure, passers-by'),
        DeclareLaunchArgument('control_latency', default_value='0.0', description='Extra /cmd_vel link delay, s'),
        DeclareLaunchArgument('occupied_cell', default_value='left', choices=['left', 'right']),
        DeclareLaunchArgument('blocks', default_value='alt', choices=['alt', 'rll']),
        DeclareLaunchArgument('seed', default_value='-1', description='Judge RNG seed (-1 = random)'),
        DeclareLaunchArgument('mission', default_value='true', description='Run the mission node'),
        DeclareLaunchArgument('park', default_value='true', description='Do the parking station'),
        DeclareLaunchArgument('record', default_value='true', description='Write run.mp4 + log.csv'),
        DeclareLaunchArgument('view', default_value='debug', choices=['debug', 'camera'],
                              description='Left panel of the video'),
        DeclareLaunchArgument('out_dir', default_value='~/autorace_runs'),
        DeclareLaunchArgument('autostart', default_value='3', description='Mission autostart delay, s'),
        DeclareLaunchArgument('start_s', default_value='0',
                            description='Tests: path length the mission starts with (teleport the robot first)'),
        DeclareLaunchArgument('camera_rpy', default_value='0 0.2 0', description='Camera mount RPY, rad'),
        DeclareLaunchArgument('level', default_value='4', choices=['0', '1', '2', '3', '4'],
                              description='Ladder: 0 braking zone, 1 to the blocks, 2 through them, 3 + parking'),
        DeclareLaunchArgument('snap', default_value='0', description='Recorder JPEG snapshot every N s'),
        OpaqueFunction(function=launch_setup),
    ])
