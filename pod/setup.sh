#!/bin/bash
# Prepares a fresh GPU pod: uv, this repo in /workspace/my-llm, and its dependencies with CUDA torch. Run it from the
# repo once cloned (git clone https://github.com/andrewwilsonnew/my-llm.git /workspace/my-llm), or as the first step
# of a job script. Afterwards run scripts with `uv run --no-sync python ...`: plain `uv run` re-syncs to uv.lock, which
# pins Linux to CPU-only torch for CI, and silently swaps the CUDA build back out.
set -euo pipefail
cd "$(dirname "$0")/.."
curl -LsSf https://astral.sh/uv/install.sh | sh  # the current uv, even where the image has an older one: uv.lock needs it
export PATH=$HOME/.local/bin:$PATH
git log --oneline -1
uv sync --no-sources -q  # CUDA torch from PyPI instead of the lock's CPU build (rewrites uv.lock here; never commit it)
uv run --no-sync python -c 'import torch; assert torch.cuda.is_available(), "no CUDA"; print("torch", torch.__version__, "on", torch.cuda.get_device_name(0))'
