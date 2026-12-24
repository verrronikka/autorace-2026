#!/usr/bin/env bash
# Only the simulated construction section by default. The scene is configured
# independently of the mission node, which receives lidar and camera data.
set -e
export PAIRED_EDGES=1 LIDAR_PRIORITY=1
export BLOCKS_ONLY="${BLOCKS_ONLY:-1}" SLOW_SIM="${SLOW_SIM:-1}"
export BROWN_BLOCK="${BROWN_BLOCK:-3}" BLOCK_ORDER="${BLOCK_ORDER:-rlr}"
exec bash "$(dirname "$0")/launch-fast23.sh"
