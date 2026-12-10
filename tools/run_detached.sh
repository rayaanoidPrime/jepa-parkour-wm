#!/usr/bin/env bash
# Start a long job that survives the marimo kernel call, with a clean environment, a log and a pid file.
#   bash tools/run_detached.sh NAME [MEM_FRACTION] -- python -m jpw.train --preset tiles ...
# Runs inside the repo dir; logs to $LOGDIR/NAME.log (default /marimo/logs), run dirs are written relative to the repo (runs/).
set -euo pipefail
NAME="$1"; shift
FRAC=0.3; if [ "${1:-}" != "--" ]; then FRAC="$1"; shift; fi
[ "$1" = "--" ] && shift
LOGDIR="${LOGDIR:-/marimo/logs}"; mkdir -p "$LOGDIR"
cd "$(dirname "$0")/.."
env -u VIRTUAL_ENV -u PYTHONHOME PYTHONPATH="$PWD" XLA_PYTHON_CLIENT_MEM_FRACTION="$FRAC" MUJOCO_GL=disable \
  setsid nohup "$@" > "$LOGDIR/$NAME.log" 2>&1 < /dev/null &
echo $! > "$LOGDIR/$NAME.pid"; echo "started $NAME pid $(cat "$LOGDIR/$NAME.pid") log $LOGDIR/$NAME.log"
