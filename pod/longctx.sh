#!/bin/bash
# The 2,048-token-context run (README: "A longer context"): continues the Wikipedia model's pretraining at twice its
# window on a quarter of Wikipedia, then redoes the chat fine-tune at that length. ~1h15m on one H100 SXM.
# Run on the pod from /workspace: nohup my-llm/pod/longctx.sh > /workspace/run.log 2>&1 &
# Each step's start is logged as "=== HH:MM:SS step"; the last touches /workspace/DONE for watchdog.sh.
set -euo pipefail
step() { echo; echo "=== $(date -u +%H:%M:%S) $*"; }
cd "$(dirname "$0")/.."
export PATH=$HOME/.local/bin:$PATH
py() { uv run --no-sync python "$@"; }
step setup
pod/setup.sh
step downloads: the base model and chat data in the background, a quarter of Wikipedia meanwhile
py src/get_models.py wiki_full > /workspace/get_models.log 2>&1 & models=$!
py src/get_chat_data.py > /workspace/get_chat_data.log 2>&1 & chat=$!
py src/get_wikipedia.py 25 --delete-shards
wait $models; cat /workspace/get_models.log  # under set -e, a failed download stops the script here
step long-context training at 2048
py src/train.py data/wikipedia_25pct.txt 2000 --init-from data/wiki_full.safetensors --seq-len 2048 --batch 16 \
    --accum 16 --lr 2e-4 --dropout 0 --val-frac 0.005 --out data/wiki_long.safetensors
wait $chat; cat /workspace/get_chat_data.log
step chat fine-tune at 2048
py src/finetune.py data/wiki_long.safetensors --out data/chat_long.safetensors --batch 32 --accum 2
step "done"
ls -la data/*.safetensors
touch /workspace/DONE
