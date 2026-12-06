---
name: pod-training
description: Run a my-llm job (pretraining, fine-tuning, tokenizing, evaluation) on a rented Runpod GPU pod and bring the models back. Use when a run is too big for the laptop, or the user asks to train on Runpod or a pod.
---

# Training on a Runpod pod

A pod bills by the hour from create to delete, whether or not anything runs on it, so every step below is shaped by
the meter: price agreed before create, a watchdog before the job, results off and the pod deleted at the end. Drive
the pod through the Runpod MCP tools (load the `runpod:runpod-mcp` skill first; its answer contract applies) and
`exec-pod`, which needs no SSH.

The job itself is a script in `pod/`: `setup.sh` (uv, CUDA torch), `watchdog.sh` (self-stop), and one script per run,
e.g. `longctx.sh`. A new run gets a new script beside it, built from `setup.sh` and the commands in the README. A job
script starts every download it needs right after `setup.sh`, in the background, and `wait`s for each just before
its first use: the GPU bills while it idles on a download.

## Steps

1. **Price and go.** Read stock with `list-gpu-types` (`include: ["AVAILABILITY"]`, `product: ["POD"]`, `cloud` set
   to the cloud you will create in) and `get-capacity` per CUDA version. Quote the GPU, cloud, $/h and the run's
   total, and wait for the user's go: it is their money. Done when the user has agreed a GPU, cloud and price.
2. **Create.** `create-pod` with the official `runpod/pytorch` image matching the hosts' CUDA (from
   `list-public-templates`), `gpu.minCudaVersion` at that line, a persistent `/workspace` mount sized for the run's
   data, and no ports. If the create is refused, ask before moving to a pricier GPU or cloud. Done when `exec-pod`
   answers `nvidia-smi` with the GPU.
3. **Watchdog.** Clone the repo to `/workspace/my-llm`, then start `pod/watchdog.sh` in the background with
   `MAX_HOURS` at about twice the expected run. Done when `pgrep -f watchdog.sh` shows it running in a later exec.
4. **Run.** Start the job script with `nohup ... > /workspace/run.log 2>&1 &` and poll `run.log` with `exec-pod`
   between local `sleep` timers run in the background (an exec holds at most 25 s). Report each step's figures to the
   user as they land. Done when the script prints its last step and `/workspace/DONE` exists.
5. **Bring back.** On the pod `runpodctl send <file>` prints a code; locally `runpodctl receive <code>` from `data/`.
   Done when every output is in local `data/` and loads with `load_checkpoint`.
6. **Delete.** `delete-pod`, then confirm with `list-pods` that it is gone, and give the user the time and cost (from
   `createdAt` and the $/h). Done when the pod no longer lists.

## Gotchas

- After `uv sync --no-sources`, run Python as `uv run --no-sync python`: plain `uv run` re-syncs to `uv.lock`, whose
  Linux torch is CPU-only, and replaces the CUDA build without an error.
- `get-capacity` without `secureCloudOnly` reports the best stock across both clouds, so "High" there can mean Secure
  only. Community stock is the `list-gpu-types` read with `cloud: "COMMUNITY"`.
- `pkill -f <pattern>` inside an exec also kills the exec's own shell when its command line contains the pattern.
  Match on a pid from `pgrep -fa` instead.
- `runpodctl` on the pod image is old (1.x) and its installer 404s; its `send` still works with a current local
  `receive`.
- The images set `UV_CACHE_DIR` to `/workspace`, so the first `uv sync` writes ~7GB there; size the mount for it.
