#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"
if [[ ${1:-} == --mode ]]; then shift; fi
if (($#==0)); then set -- sim; fi
export PATH=/usr/bin:/bin
export PYTHONNOUSERSITE=1
export PYTHONUTF8=1
unset PYTHONPATH PYTHONHOME LD_LIBRARY_PATH AMENT_PREFIX_PATH CMAKE_PREFIX_PATH COLCON_PREFIX_PATH
set +u
source /opt/ros/humble/setup.bash
set -u
local_ros="$ROOT/.runtime/ros-deps/opt/ros/humble"
if [[ -d "$local_ros" ]]; then
 export PYTHONPATH="$local_ros/local/lib/python3.10/dist-packages${PYTHONPATH:+:$PYTHONPATH}"
 export LD_LIBRARY_PATH="$local_ros/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
 export AMENT_PREFIX_PATH="$local_ros${AMENT_PREFIX_PATH:+:$AMENT_PREFIX_PATH}"
fi
export RMW_IMPLEMENTATION=rmw_fastrtps_cpp
export ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-17}"
export ROS_LOCALHOST_ONLY="${ROS_LOCALHOST_ONLY:-0}"
export FASTRTPS_DEFAULT_PROFILES_FILE="$ROOT/configs/fastdds_udp.xml"
export FASTDDS_DEFAULT_PROFILES_FILE="$FASTRTPS_DEFAULT_PROFILES_FILE"
cd "$ROOT"
exec /usr/bin/python3 scripts/runtime.py "$@"
