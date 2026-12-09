#!/bin/bash
# The calculator fine-tune (README: "Calculator"): chat_long fine-tuned on get_calc_data.py's mix into chat_calc,
# then evaluate.py's calc and chat scores for both. ~30 minutes on one RTX 4090, mostly setup and downloads.
# Run on the pod from /workspace: nohup my-llm/pod/calc.sh > /workspace/run.log 2>&1 &
# Each step's start is logged as "=== HH:MM:SS step"; the last touches /workspace/DONE for watchdog.sh.
set -euo pipefail
step() { echo; echo "=== $(date -u +%H:%M:%S) $*"; }
cd "$(dirname "$0")/.."
export PATH=$HOME/.local/bin:$PATH
py() { uv run --no-sync python "$@"; }
step setup
pod/setup.sh
step downloads: chat_long in the background, one shard of chat data meanwhile
py src/get_models.py chat_long > /workspace/get_models.log 2>&1 & models=$!
py src/get_chat_data.py 1
py src/get_calc_data.py
wait $models; cat /workspace/get_models.log  # under set -e, a failed download stops the script here
step fine-tune
py src/finetune.py data/chat_long.safetensors --data data/calc_train.jsonl --val data/calc_val.jsonl \
    --out data/chat_calc.safetensors --batch 16 --eval-every 200
step calculator eval
py src/evaluate.py calc data/chat_long.safetensors data/chat_calc.safetensors | tee /workspace/eval_calc.txt
step chat eval: one model at a time, since chat_calc has two more tokens than chat_long
for m in chat_long chat_calc; do py src/evaluate.py chat "data/$m.safetensors"; done | tee /workspace/eval_chat.txt
step "done"
ls -la data/*.safetensors
touch /workspace/DONE
