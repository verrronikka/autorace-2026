#!/usr/bin/env bash
# Start black-box logging in tmux. Usage: bash start_blackbox.sh [frames_hz]
set -o pipefail
FRAMES="${1:-2}"
if tmux has-session -t autorace_blackbox 2>/dev/null; then
    echo "ERROR: autorace_blackbox already running"
    exit 1
fi
tmux new-session -d -s autorace_blackbox "export ROS_DOMAIN_ID=14 ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST; unset ROS_STATIC_PEERS ROS_DISCOVERY_SERVER; source /home/orangepi/autorace_ws/env_autorace.sh; mkdir -p /home/orangepi/autorace_runs; cd /home/orangepi/autorace_runs; exec python3 /home/orangepi/autorace_ws/blackbox.py --frames ${FRAMES}"
sleep 1
echo "blackbox started in tmux session autorace_blackbox"
tmux capture-pane -t autorace_blackbox -p -S -20 | tail -8
