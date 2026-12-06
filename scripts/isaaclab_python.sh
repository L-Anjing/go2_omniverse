#!/usr/bin/env bash
set -eo pipefail
python="${1:?existing Isaac Lab Python executable required}"
shift
source "${ISAAC_ROOT:-/opt/isaac-sim-4.5}/setup_conda_env.sh"
export PYTHONNOUSERSITE=1
exec "$python" -u "$@"
