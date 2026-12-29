#!/usr/bin/env bash
# Auto-start the web panel as early as possible, then the AutoRace stack.
# Installed in orangepi crontab: @reboot sleep 5 && .../boot_start.sh
set -o pipefail
export HOME=/home/orangepi
export USER=orangepi
export PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin
LOG=/home/orangepi/autorace_ws/boot_start.log
cd /home/orangepi/autorace_ws || exit 1
{
  echo "=== boot_start $(date) ==="
  export SHELL=/bin/bash
  tmux set-option -g default-shell /bin/bash 2>/dev/null || true
  # Start the HTTP/live view first: the site must answer even while the
  # serial/lidar/camera stack is still coming up. ROS subscriptions attach
  # automatically once the other nodes appear.
  if ! tmux has-session -t autorace_live 2>/dev/null; then
    tmux new-session -d -s autorace_live "export ROS_DOMAIN_ID=14 ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST; unset ROS_STATIC_PEERS ROS_DISCOVERY_SERVER; source /home/orangepi/autorace_ws/env_autorace.sh; cd /home/orangepi/autorace_ws; exec python3 /home/orangepi/autorace_ws/live_view.py --out /home/orangepi/autorace_ws/live_view --autorace-dir /home/orangepi/autorace_ws --runs-dir /home/orangepi/autorace_runs 2>&1 | tee /home/orangepi/autorace_ws/live_view.log"
    echo "[start] autorace_live (web panel) $(date +%T)"
  fi
  for i in $(seq 1 20); do
    if [ -e /dev/ttyS0 ] && [ -e /dev/ttyS3 ] && \
       [ -L /dev/v4l/by-id/usb-Global_Shutter_Camera_Global_Shutter_Camera_01.00.00-video-index0 ]; then
      break
    fi
    sleep 2
  done
  bash /home/orangepi/autorace_ws/up_stack.sh
  echo "=== done $(date) ==="
} >> "$LOG" 2>&1
