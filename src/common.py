import argparse, json, math, os, shutil, time, urllib.error, urllib.request
import torch
from safetensors import safe_open
from safetensors.torch import save_file
from model import Config, GPT
from tokenizer import from_checkpoint

# Helpers shared by the training, fine-tuning, sampling and serving scripts, and the download and export scripts, so
# each script keeps only what is specific to it.

# Everything the scripts download, build and train (texts, token caches, checkpoints, chat data) lives in data/ at the
# repo root, not beside the code. Defaults resolve there whatever directory a script is run from.
DATA = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")

def data_path(name):
    return os.path.join(DATA, name)

def pick_device():
    return "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"

# A checkpoint is a dict: "model" (the state dict), "cfg", "tokenizer", "step", "val", and others by script. It is
# stored as a torch .pt file (pickle) or, for sharing, as .safetensors: the weights as plain tensors, with the other
# fields as JSON in the file's header, so loading one runs no code. The output layer's weight is the embedding's
# (tied), so safetensors stores it once and loading ties it again. A .safetensors file has no optimizer state.
META = ("cfg", "tokenizer", "step", "val", "best_val", "chat", "base", "init_from")

def read_checkpoint(path):
    if not path.endswith(".safetensors"):
        return torch.load(path, map_location="cpu")
    with safe_open(path, "pt") as f:
        meta = f.metadata() or {}
        if "cfg" not in meta:
            raise SystemExit(f"{path} is not a my-llm checkpoint: its header has no model config")
        ckpt = {k: json.loads(v) for k, v in meta.items()}
        ckpt["model"] = {k: f.get_tensor(k) for k in f.keys()}
    ckpt["model"]["head.weight"] = ckpt["model"]["embed.weight"]
    return ckpt

def save_safetensors(ckpt, path):
    weights = ckpt["model"]
    assert torch.equal(weights["head.weight"], weights["embed.weight"]), "expected tied embedding and output weights"
    meta = {k: ckpt[k] for k in META if k in ckpt} | {"tokenizer": from_checkpoint(ckpt).state()}  # old "chars" too
    save_file({k: v.contiguous() for k, v in weights.items() if k != "head.weight"}, path + ".part",
              metadata={k: json.dumps(v) for k, v in meta.items()})
    os.replace(path + ".part", path)

# Rebuilds the model and tokenizer a checkpoint holds, on the CPU (move the model with .to(device) after any changes,
# such as finetune.py growing the vocab). Returns the raw checkpoint too, for its step, val and other fields.
def load_checkpoint(path):
    ckpt = read_checkpoint(path)
    model = GPT(Config(**ckpt["cfg"]))
    model.load_state_dict(ckpt["model"])
    return model, from_checkpoint(ckpt), ckpt

# Written to a temporary name and renamed, so a process (or pod) dying mid-save can't leave a corrupt file behind.
def atomic_save(obj, path):
    torch.save(obj, path + ".part")
    os.replace(path + ".part", path)

# A finished model (weights and metadata, no optimizer state) in the format its name asks for: .safetensors, the
# default for train.py's and finetune.py's --out, or a torch .pt.
def save_checkpoint(ckpt, path):
    (save_safetensors if path.endswith(".safetensors") else atomic_save)(ckpt, path)

# Downloads to <path>.part and renames it only when complete, so a killed run never leaves a truncated file under the
# real name. A stall times out instead of hanging forever, and a failure is retried with backoff, resuming the .part
# with an HTTP Range request when the server supports it: one network hiccup in a 41-shard Wikipedia download no
# longer throws away the shards already fetched.
def download(url, path, attempts=5, timeout=60):
    part = path + ".part"
    for attempt in range(attempts):
        if os.path.exists(path):
            return path
        have = os.path.getsize(part) if os.path.exists(part) else 0
        req = urllib.request.Request(url, headers={"Range": f"bytes={have}-"} if have else {})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                resumed = have and r.status == 206  # a server that ignores Range sends the whole file (200)
                length = r.headers.get("Content-Length")
                expected = None if length is None else (have if resumed else 0) + int(length)
                with open(part, "ab" if resumed else "wb") as f:
                    shutil.copyfileobj(r, f, 1 << 20)
            if expected is not None and os.path.getsize(part) != expected:
                raise OSError(f"incomplete download: {os.path.getsize(part)} of {expected} bytes")
            os.rename(part, path)
        except urllib.error.HTTPError as e:
            if e.code == 416 and have:  # nothing left to send: the .part was already complete (killed before rename)
                os.rename(part, path)
                continue
            if attempt == attempts - 1:
                raise
            print(f"download of {os.path.basename(path)} failed ({e}); retrying in {2 ** attempt}s", flush=True)
            time.sleep(2 ** attempt)
        except OSError as e:  # URLError, timeouts and dropped connections are all OSErrors
            if attempt == attempts - 1:
                raise
            print(f"download of {os.path.basename(path)} failed ({e}); retrying in {2 ** attempt}s", flush=True)
            time.sleep(2 ** attempt)
    return path

# AdamW. Weight decay pulls weights toward 0. That regularises the matrices (and the tied embedding), but RMSNorm gains
# should sit near 1, so 1-D parameters are left undecayed. model.parameters() yields each tensor once, so the tied
# embedding/head weight isn't listed twice. The fused kernel is CUDA-only.
def make_optimizer(model, lr, device):
    params = list(model.parameters())
    groups = [{"params": [p for p in params if p.dim() >= 2], "weight_decay": 0.1},
              {"params": [p for p in params if p.dim() < 2], "weight_decay": 0.0}]
    return torch.optim.AdamW(groups, lr=lr, betas=(0.9, 0.95), fused=device == "cuda")

# Linear warmup over `warmup` steps, then cosine decay from the peak LR to 10% of it at `steps`.
def cosine_schedule(opt, steps, warmup):
    lr_at = lambda s: min(1, (s + 1) / max(1, warmup)) * (0.1 + 0.45 * (1 + math.cos(math.pi * s / steps)))
    return torch.optim.lr_scheduler.LambdaLR(opt, lr_at)

def add_speed_args(p):
    p.add_argument("--bf16", action=argparse.BooleanOptionalAction, help="bfloat16 autocast (default: on with CUDA)")
    p.add_argument("--compile", action=argparse.BooleanOptionalAction, help="torch.compile the model (default: on with CUDA)")

# bf16 autocast runs the matmuls at tensor-core speed with half the activation memory; unlike fp16 it keeps fp32's
# exponent range, so no loss scaling is needed. torch.compile fuses the elementwise ops (RoPE, RMSNorm, SwiGLU) into
# fewer kernels. Both are worth ~2-3x on a CUDA GPU; on MPS and CPU they are off unless asked for. Returns the forward
# function to train with (the compiled model, or the model itself: same weights either way, and checkpoints save the
# model, whose keys lack compile's _orig_mod. prefix), a context-manager factory for autocast, and whether bf16 is on.
# dynamic=True suits batches whose length varies (padded chat data) instead of recompiling for each new length.
def speed_setup(model, device, bf16_arg, compile_arg, dynamic=False):
    torch.set_float32_matmul_precision("high")  # lets CUDA use TF32 tensor cores for fp32 matmuls; no effect on MPS
    bf16 = device == "cuda" and torch.cuda.is_bf16_supported() if bf16_arg is None else bf16_arg
    autocast = lambda: torch.autocast(device, dtype=torch.bfloat16, enabled=bf16)
    use_compile = device == "cuda" if compile_arg is None else compile_arg
    fwd = (torch.compile(model, dynamic=True) if dynamic else torch.compile(model)) if use_compile else model
    return fwd, autocast, bf16

# One optimizer step over `accum` micro-batches. Gradients add up across backward calls, so each micro-batch's loss is
# scaled by 1/accum. next_batch() returns a micro-batch's (inputs, targets); forward_kw goes to the model (e.g.
# sparse_targets=True). Returns the step's mean loss as a tensor.
def train_step(model, fwd, opt, sched, autocast, next_batch, accum, **forward_kw):
    opt.zero_grad(set_to_none=True)
    loss = 0.0
    for _ in range(accum):
        with autocast():
            micro = fwd(*next_batch(), **forward_kw)[1] / accum
        micro.backward()
        loss += micro.detach()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step()
    sched.step()
    return loss

# The random number generators' state (CPU, and the GPU's, which draws dropout masks there), saved in a resumable
# checkpoint so a resumed run draws the same dropout masks an uninterrupted one would have.
def rng_state(device):
    state = {"cpu": torch.get_rng_state()}
    if device == "cuda":  # pragma: no cover  (GPU-only branches: CI runs on a Linux CPU)
        state["cuda"] = torch.cuda.get_rng_state()
    elif device == "mps":  # pragma: no cover
        state["mps"] = torch.mps.get_rng_state()
    return state

def set_rng_state(state, device):  # a GPU state is only restored on the same kind of device
    torch.set_rng_state(state["cpu"])
    if device == "cuda" and "cuda" in state:  # pragma: no cover
        torch.cuda.set_rng_state(state["cuda"])
    elif device == "mps" and "mps" in state:  # pragma: no cover
        torch.mps.set_rng_state(state["mps"])

# Training windows: the train ids cut into non-overlapping seq_len windows, each visited once per pass in a shuffled
# order. Random start positions (sampling with replacement) would leave ~37% of the data unseen after one pass's worth
# of steps (1 - 1/e) while repeating other parts. Each pass also shifts the grid by a random offset, so a small text
# that is seen many times isn't always cut at the same places. The pass and position are saved in checkpoints.
class Windows:
    def __init__(self, n_tokens, T, seed, epoch=0, pos=0):
        self.n, self.T, self.seed, self.epoch, self.pos = (n_tokens - 1) // T - 1, T, seed, epoch, pos  # -1: room to shift
        self.order = self.shuffle()

    def shuffle(self):
        g = torch.Generator().manual_seed(self.seed * 100_003 + self.epoch)
        return torch.randint(self.T, (1,), generator=g) + torch.randperm(self.n, generator=g) * self.T

    def next(self, batch):
        if self.pos + batch > self.n:  # the few windows left over don't make a batch; they come round next pass
            self.epoch, self.pos = self.epoch + 1, 0
            self.order = self.shuffle()
        self.pos += batch
        return self.order[self.pos - batch:self.pos]

    def state(self):
        return {"seed": self.seed, "epoch": self.epoch, "pos": self.pos}
