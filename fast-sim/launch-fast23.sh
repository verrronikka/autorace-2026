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
if [[ "${PAIRED_EDGES:-0}" == 1 ]]; then
    nodes="$overlay/lib/robocar_autorace"
    mv "$nodes/perception.py" "$nodes/perception_base.py"
    install -m755 "$here/paired_edges.py" "$nodes/perception.py"
fi
if [[ -n "${BLOCK_ORDER:-}" || "${BLOCKS_ONLY:-0}" == 1 ]]; then
    LIDAR_PRIORITY="${LIDAR_PRIORITY:-1}"
fi
if [[ "${LIDAR_PRIORITY:-0}" == 1 ]]; then
    python3 - "$overlay/share/robocar_autorace/config/params_sim.yaml" <<'PYTHON'
import sys
from pathlib import Path
import yaml

path = Path(sys.argv[1])
settings = yaml.safe_load(path.read_text())
settings["/mission"]["ros__parameters"]["block_lidar_priority"] = True
settings["/mission"]["ros__parameters"]["v_blocks"] = 0.12
path.write_text(yaml.safe_dump(settings, sort_keys=False))
PYTHON
fi
if [[ -n "${BLOCK_ORDER:-}" || -n "${BROWN_BLOCK:-}" || "${SLOW_SIM:-0}" == 1 || -n "${LANE_START:-}" ]]; then
    cp -rL install/robocar_gazebo/. "$overlay/"
fi
if [[ "${SLOW_SIM:-0}" == 1 ]]; then
    sed -i 's|<real_time_factor>1</real_time_factor>|<real_time_factor>0.45</real_time_factor>|' \
        "$overlay/share/robocar_gazebo/worlds/autorace2026.sdf"
fi
if [[ -n "${BROWN_BLOCK:-}" ]]; then
    python3 "$here/recolour.py" "$overlay/share/robocar_gazebo/models" "$BROWN_BLOCK"
fi
if [[ -n "${BLOCK_ORDER:-}" ]]; then
    python3 "$here/block_scene.py" "$overlay/share/robocar_gazebo" "$BLOCK_ORDER"
fi
level="${LEVEL:-4}"
start_s=0
effects=true
occupied="${OCCUPIED_CELL:-left}"
unset OCCUPIED_CELL
case "$occupied" in
    left|right) ;;
    *) echo "OCCUPIED_CELL must be left or right" >&2; exit 1 ;;
esac
if [[ "${PARK_START:-0}" == 1 ]]; then
    if [[ -n "${LANE_START:-}" || "${BLOCKS_ONLY:-0}" == 1 ]]; then
        echo "Choose only one starting section" >&2
        exit 1
    fi
    start_s=12.52
    sed -i "s/^SPAWN = .*/SPAWN = {'x': '-1.925', 'y': '0.065', 'z': '0.05', 'yaw': '0.0'}/" \
        "$overlay/share/robocar_autorace/launch/sim.launch.py"
elif [[ -n "${LANE_START:-}" ]]; then
    # Controlled straight-line experiment, placed 10 cm to either side.
    if [[ "${BLOCKS_ONLY:-0}" == 1 ]]; then
        echo "Choose one test section: LANE_START or BLOCKS_ONLY" >&2
        exit 1
    fi
    case "$LANE_START" in
        white) x=2.147 ;;
        yellow) x=1.947 ;;
        *) echo "LANE_START must be white or yellow" >&2; exit 1 ;;
    esac
    start_s=4.68
    effects=false
    sed -i "s/^SPAWN = .*/SPAWN = {'x': '$x', 'y': '-0.79', 'z': '0.05', 'yaw': '1.570796'}/" \
        "$overlay/share/robocar_autorace/launch/sim.launch.py"
    sed -i 's|<real_time_factor>.*</real_time_factor>|<real_time_factor>0.55</real_time_factor>|' \
        "$overlay/share/robocar_gazebo/worlds/autorace2026.sdf"
elif [[ "${BLOCKS_ONLY:-0}" == 1 ]]; then
    # Simulation fixture from the zone test, already facing the three blocks.
    level=2
    start_s=8.33
    python3 - "$overlay/share/robocar_autorace/launch/sim.launch.py" <<'PYTHON'
import sys
from pathlib import Path

path = Path(sys.argv[1])
lines = path.read_text().splitlines(keepends=True)
spawn, = [i for i, line in enumerate(lines) if line.startswith("SPAWN =")]
lines[spawn] = "SPAWN = {'x': '0.395', 'y': '1.66', 'z': '0.05', 'yaw': '3.141593'}\n"
path.write_text("".join(lines))
PYTHON
fi
export AMENT_PREFIX_PATH="$overlay:$AMENT_PREFIX_PATH"
ros2 launch robocar_autorace sim.launch.py level:="$level" start_s:="$start_s" effects:="$effects" seed:=23 occupied_cell:="$occupied" gui:="${GUI:-true}" record:=true snap:=1.0 out_dir:="$HOME/robocar/checks/fast-replays"
