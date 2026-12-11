# Sourced by every stage script. Runs from the repo root, logs each step to logs/<name>.log.
# Set PYTHON to choose the interpreter (default: python on PATH).
set -u
cd "$(dirname "${BASH_SOURCE[0]}")/.."
PY="${PYTHON:-python}"
mkdir -p logs

run() {   # run <log name> <script> [args...]
  local log=$1; shift
  echo "$(date '+%H:%M:%S')  start  $*"
  if "$PY" "$@" > "logs/$log.log" 2>&1; then
    echo "$(date '+%H:%M:%S')  done   $1"
  else
    echo "FAILED: $*  (see logs/$log.log)"; exit 1
  fi
}
