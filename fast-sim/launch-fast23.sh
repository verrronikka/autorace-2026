#!/usr/bin/env bash
# Run only the Gazebo simulation. Source changes are confined to a temporary package.
set -e
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ws="${ROBOCAR_WS:-$HOME/robocar}"
if [[ ! -f "$ws/env.sh" || ! -d "$ws/install/robocar_autorace" || ! -d "$ws/install/robocar_gazebo" ]]; then
    echo "Expected the built robocar_sim_bundle_20261222 workspace at $ws (set ROBOCAR_WS)." >&2
    exit 1
fi
cd "$ws"
source ./env.sh
unset ROS_STATIC_PEERS ROS_DISCOVERY_SERVER
export ROS_DOMAIN_ID=82 ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 OPENCV_FOR_THREADS_NUM=2 LP_NUM_THREADS=5
overlay=$(mktemp -d)
trap 'rm -rf -- "$overlay"' EXIT
cp -rL install/robocar_autorace/. "$overlay/"
install -m755 "$here/mission.py" "$overlay/lib/robocar_autorace/mission.py"
install -m644 "$here/params_sim.yaml" "$overlay/share/robocar_autorace/config/params_sim.yaml"
if [[ -n "${BROWN_BLOCK:-}" ]]; then
    cp -rL install/robocar_gazebo/. "$overlay/"
    python3 "$here/recolour.py" "$overlay/share/robocar_gazebo/models" "$BROWN_BLOCK"
fi
export AMENT_PREFIX_PATH="$overlay:$AMENT_PREFIX_PATH"
ros2 launch robocar_autorace sim.launch.py level:="${LEVEL:-4}" seed:=23 gui:="${GUI:-true}" record:=true snap:=1.0 out_dir:="$HOME/robocar/checks/fast-replays"
