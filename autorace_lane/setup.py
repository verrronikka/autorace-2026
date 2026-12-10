from setuptools import setup


package_name = 'autorace_lane'

setup(
    name=package_name,
    version='0.1.0',
    packages=[package_name],
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        ('share/' + package_name + '/config', ['config/lane.yaml']),
        ('share/' + package_name + '/launch', ['launch/robocar_lane.launch.py']),
    ],
    install_requires=['setuptools'],
    maintainer='AutoRace 2026 team',
    maintainer_email='verrronikka@users.noreply.github.com',
    description='Camera lane tracking and protective stop for the AutoRace 2026 robocar.',
    license='Apache-2.0',
    entry_points={'console_scripts': ['lane_controller = autorace_lane.controller:main']},
)
