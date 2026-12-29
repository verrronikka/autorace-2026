#!/usr/bin/env bash
# Start the AutoRace stack on Orange Pi, skipping already running tmux sessions.
# Usage: bash up_stack.sh
set -o pipefail
export ROS_DOMAIN_ID=14
export ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST
unset ROS_STATIC_PEERS ROS_DISCOVERY_SERVER
source /home/orangepi/autorace_ws/env_autorace.sh

start_tmux() {
    local name="$1"; shift
    if tmux has-session -t "$name" 2>/dev/null; then
        echo "[skip] tmux session $name already exists"
        return 0
    fi
    tmux new-session -d -s "$name" "$*"
    echo "[start] $name"
}

if [ ! -e /dev/ttyS0 ]; then echo "ERROR: /dev/ttyS0 missing"; fi
if [ ! -e /dev/ttyS3 ]; then echo "ERROR: /dev/ttyS3 missing"; fi
if [ ! -e /dev/v4l/by-id/usb-Global_Shutter_Camera_Global_Shutter_Camera_01.00.00-video-index0 ]; then
    echo "WARNING: camera by-id symlink missing; check ls -l /dev/video*"
fi

start_tmux autorace_dds \
  "export ROS_DOMAIN_ID=14 ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST; unset ROS_STATIC_PEERS ROS_DISCOVERY_SERVER; source /home/orangepi/autorace_ws/env_autorace.sh; exec ros2 run micro_ros_agent micro_ros_agent serial --dev /dev/ttyS3 -b 115200 -v 3"
start_tmux autorace_lidar \
  "export ROS_DOMAIN_ID=14 ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST; unset ROS_STATIC_PEERS ROS_DISCOVERY_SERVER; source /home/orangepi/autorace_ws/env_autorace.sh; exec bash /home/orangepi/autorace_ws/lidar.sh"
start_tmux autorace_vision \
  "export ROS_DOMAIN_ID=14 ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST; unset ROS_STATIC_PEERS ROS_DISCOVERY_SERVER; source /home/orangepi/autorace_ws/env_autorace.sh; exec bash /home/orangepi/autorace_ws/vision.sh"
sleep 3
start_tmux robocar_runtime \
  "export ROS_DOMAIN_ID=14 ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST; unset ROS_STATIC_PEERS ROS_DISCOVERY_SERVER; source /home/orangepi/autorace_ws/env_autorace.sh; exec ros2 launch robocar_runtime bringup.launch.py ap_estimator_verified:=true"

echo "waiting for core nodes..."
for i in $(seq 1 20); do
    if pgrep -f 'micro_ros_agent' >/dev/null && pgrep -f 'ldlidar_stl_ros2' >/dev/null \
       && pgrep -f 'v4l2_camera' >/dev/null && pgrep -f 'robocar_runtime/lib/robocar_runtime/runtime' >/dev/null; then
        echo "core nodes are running"
        break
    fi
    sleep 1
done
tmux list-sessions 2>&1 || true
