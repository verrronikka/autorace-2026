#!/usr/bin/env bash
set -eo pipefail
source "$HOME/autorace_ws/env_autorace.sh"
camera=/dev/v4l/by-id/usb-Global_Shutter_Camera_Global_Shutter_Camera_01.00.00-video-index0
if [[ ! -c "$camera" ]]; then
    echo "Global Shutter Camera is unavailable" >&2
    exit 1
fi
exec ros2 launch robocar_autorace vision.launch.py video_device:="$camera"
