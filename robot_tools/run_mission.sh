#!/usr/bin/env bash
# Launch perception-disabled mission + recorder in tmux (perception is already in vision.launch.py).
# Usage: bash run_mission.sh [level]
set -o pipefail
LEVEL="${1:-4}"
LOG=/home/orangepi/autorace_ws/mission_run.log
if tmux has-session -t autorace_mission 2>/dev/null; then
    echo "ERROR: tmux session autorace_mission already exists; kill it first"
    exit 1
fi
if ! tmux has-session -t autorace_vision 2>/dev/null; then
    echo "ERROR: autorace_vision is not running (perception would be missing)"
    exit 1
fi
tmux new-session -d -s autorace_mission "export ROS_DOMAIN_ID=14 ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST; unset ROS_STATIC_PEERS ROS_DISCOVERY_SERVER; source /home/orangepi/autorace_ws/env_autorace.sh; exec ros2 launch robocar_autorace robot.launch.py perception:=false start_mode:=service level:=${LEVEL} record:=true 2>&1 | tee ${LOG}"
sleep 3
tmux capture-pane -t autorace_mission -p -S -30
