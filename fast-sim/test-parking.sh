#!/usr/bin/env bash
# The judge moves the box. The controller must decide which cell is free.
set -e
export OCCUPIED_CELL="${1:-${OCCUPIED_CELL:-left}}"
export BLOCKS_ONLY=0 PARK_START="${PARK_START:-1}" SLOW_SIM="${SLOW_SIM:-0}"
exec bash "$(dirname "$0")/test-slalom.sh"
