#!/usr/bin/env bash
# Run a macrobenchmark job list unattended (see src/macro_queue.py):
#   ./src/macro_queue.sh run jobs.json --shutdown-cmd 'aws ec2 stop-instances --instance-ids i-... i-... i-...'
# PYTHON overrides the interpreter (default: .venv/bin/python if present, else python3).
set -euo pipefail
cd "$(dirname "$0")/.."
PYTHON="${PYTHON:-$( [ -x .venv/bin/python ] && echo .venv/bin/python || echo python3 )}"
exec "$PYTHON" src/macro_queue.py "$@"
