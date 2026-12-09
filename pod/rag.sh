#!/bin/bash
# The reading fine-tune (README: "Retrieval (RAG)"): chat_long fine-tuned on get_rag_data.py's mix (SQuAD reading,
# Wikipedia lookups, calculator, ordinary chats) into chat_rag, then evaluate.py's rag, wiki and calc scores for it
# and chat_wiki (models-v3), whose mix had no reading. ~40 minutes on one RTX 4090.
# Run on the pod from /workspace: nohup my-llm/pod/rag.sh > /workspace/run.log 2>&1 &
# Each step's start is logged as "=== HH:MM:SS step"; the last touches /workspace/DONE for watchdog.sh.
set -euo pipefail
step() { echo; echo "=== $(date -u +%H:%M:%S) $*"; }
cd "$(dirname "$0")/.."
export PATH=$HOME/.local/bin:$PATH
py() { uv run --no-sync python "$@"; }
step setup
pod/setup.sh
step downloads: chat_long and chat_wiki in the background, chat data, a Wikipedia shard and SQuAD meanwhile
py src/get_models.py chat_long chat_wiki > /workspace/get_models.log 2>&1 & models=$!
py src/get_chat_data.py 1
py src/get_wiki_index.py
py src/get_wiki_data.py
py src/get_rag_data.py
wait $models; cat /workspace/get_models.log  # under set -e, a failed download stops the script here
step fine-tune
py src/finetune.py data/chat_long.safetensors --data data/rag_train.jsonl --val data/rag_val.jsonl \
    --out data/chat_rag.safetensors --batch 16 --eval-every 200
step reading eval
py src/evaluate.py rag data/chat_wiki.safetensors data/chat_rag.safetensors | tee /workspace/eval_rag.txt
step wikipedia eval
py src/evaluate.py wiki data/chat_wiki.safetensors data/chat_rag.safetensors | tee /workspace/eval_wiki.txt
step calculator eval
py src/evaluate.py calc data/chat_wiki.safetensors data/chat_rag.safetensors | tee /workspace/eval_calc.txt
step "done"
ls -la data/*.safetensors
touch /workspace/DONE
