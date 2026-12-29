#!/usr/bin/env bash
set -eo pipefail
source "$HOME/autorace_ws/env_autorace.sh"
if fuser -s /dev/ttyS0; then
    echo "UART0 is busy" >&2
    exit 1
fi
exec ros2 run ldlidar_stl_ros2 ldlidar_stl_ros2_node --ros-args \
    -p product_name:=LDLiDAR_LD19 -p port_name:=/dev/ttyS0 -p port_baudrate:=230400 \
    -p topic_name:=scan -p frame_id:=laser_frame -p laser_scan_dir:=true \
    -p enable_angle_crop_func:=false -p angle_crop_min:=135.0 -p angle_crop_max:=225.0
