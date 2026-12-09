#!/bin/bash
# Sourced first by every job script: stop at the first failure, log each step's start as "=== HH:MM:SS step", run
# from the repo root, and py() runs the project's Python without uv re-syncing to the lock (whose Linux torch is
# CPU-only; setup.sh installed the CUDA one). Then pod/setup.sh, the job's first step.
set -euo pipefail
step() { echo; echo "=== $(date -u +%H:%M:%S) $*"; }
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export PATH=$HOME/.local/bin:$PATH
py() { uv run --no-sync python "$@"; }
step setup
pod/setup.sh
