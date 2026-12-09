#!/bin/bash
# The python fine-tune (README: "Python sandbox"): chat_long fine-tuned on get_python_data.py's mix (code to run,
# Wikipedia lookups, calculator, ordinary chats) into chat_python, then evaluate.py's python, wiki and calc scores for
# it and chat_wiki (models-v3). The pod has no Docker, so evaluate.py runs the models' code unsandboxed there: a
# throwaway machine. ~35 minutes on one RTX 4090.
# Run on the pod from /workspace: nohup my-llm/pod/python.sh > /workspace/run.log 2>&1 &
# Each step's start is logged as "=== HH:MM:SS step"; the last touches /workspace/DONE for watchdog.sh.
# shellcheck source=pod/common.sh
. "$(dirname "$0")/common.sh"  # set -e, step, py, and setup.sh
step downloads: chat_long and chat_wiki in the background, chat data and a Wikipedia shard meanwhile
py src/get_models.py chat_long chat_wiki > /workspace/get_models.log 2>&1 & models=$!
py src/get_chat_data.py 1
py src/get_wiki_index.py
py src/get_wiki_data.py
py src/get_python_data.py
wait $models; cat /workspace/get_models.log  # under set -e, a failed download stops the script here
step fine-tune
py src/finetune.py data/chat_long.safetensors --data data/python_train.jsonl --val data/python_val.jsonl \
    --out data/chat_python.safetensors --batch 16 --eval-every 200
step python eval
py src/evaluate.py python data/chat_wiki.safetensors data/chat_python.safetensors | tee /workspace/eval_python.txt
step wikipedia eval
py src/evaluate.py wiki data/chat_wiki.safetensors data/chat_python.safetensors | tee /workspace/eval_wiki.txt
step calculator eval
py src/evaluate.py calc data/chat_wiki.safetensors data/chat_python.safetensors | tee /workspace/eval_calc.txt
step "done"
ls -la data/*.safetensors
touch /workspace/DONE
