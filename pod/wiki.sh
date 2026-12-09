#!/bin/bash
# The Wikipedia fine-tune (README: "Wikipedia and MCP"): chat_long fine-tuned on get_wiki_data.py's mix (lookups,
# calculator conversations and smoltalk) into chat_wiki, then evaluate.py's wiki and calc scores for both.
# Run on the pod from /workspace: nohup my-llm/pod/wiki.sh > /workspace/run.log 2>&1 &
# Each step's start is logged as "=== HH:MM:SS step"; the last touches /workspace/DONE for watchdog.sh.
set -euo pipefail
step() { echo; echo "=== $(date -u +%H:%M:%S) $*"; }
cd "$(dirname "$0")/.."
export PATH=$HOME/.local/bin:$PATH
py() { uv run --no-sync python "$@"; }
step setup
pod/setup.sh
step downloads: chat_long in the background, one shard each of chat data and Wikipedia meanwhile
py src/get_models.py chat_long > /workspace/get_models.log 2>&1 & models=$!
py src/get_chat_data.py 1
py src/get_wiki_index.py
py src/get_wiki_data.py
wait $models; cat /workspace/get_models.log  # under set -e, a failed download stops the script here
step fine-tune
py src/finetune.py data/chat_long.safetensors --data data/wiki_train.jsonl --val data/wiki_val.jsonl \
    --out data/chat_wiki.safetensors --batch 16 --eval-every 200
step wikipedia eval
py src/evaluate.py wiki data/chat_long.safetensors data/chat_wiki.safetensors | tee /workspace/eval_wiki.txt
step calculator eval
py src/evaluate.py calc data/chat_long.safetensors data/chat_wiki.safetensors | tee /workspace/eval_calc.txt
step "done"
ls -la data/*.safetensors
touch /workspace/DONE
