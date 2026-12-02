import argparse, json, math, os, time
from array import array
from dataclasses import asdict
import torch
from model import Config, GPT
from tokenizer import EOT, BPETokenizer, CharTokenizer, from_checkpoint

p = argparse.ArgumentParser()
p.add_argument("text")
p.add_argument("steps", type=int, nargs="?", default=2500)  # on the complete works, val loss flattens by ~2,500 steps with or without dropout
p.add_argument("--out", default="ckpt.pt", help="checkpoint written whenever val loss hits a new best; "
               "<out>.last.pt is also written at every eval, to resume from")
p.add_argument("--resume", help="checkpoint to continue training from (normally <out>.last.pt)")
p.add_argument("--bpe", type=int, metavar="VOCAB", help="train a byte-level BPE tokenizer of this vocab size instead of chars")
p.add_argument("--d-model", type=int, default=384)
p.add_argument("--layers", type=int, default=6)
p.add_argument("--heads", type=int, default=6)  # keep d_model / heads = 64, the usual head size
p.add_argument("--kv-heads", type=int, help="key/value heads for grouped-query attention (default: same as --heads)")
p.add_argument("--seq-len", type=int, default=256, help="context window in tokens")
p.add_argument("--val-frac", type=float, default=0.1, help="fraction of the text held out for validation")
p.add_argument("--seed", type=int, default=0, help="seed for the order training windows are visited in")
p.add_argument("--lr", type=float, default=1e-3)  # bigger models want a lower peak LR, e.g. 6e-4 at ~50M+ params
p.add_argument("--dropout", type=float, default=0.2)  # 0 when the data is seen less than once (e.g. Wikipedia): nothing to memorise
p.add_argument("--batch", type=int, default=32, help="sequences per forward pass; lower it if the GPU runs out of memory")
p.add_argument("--accum", type=int, default=1, help="forward passes per optimizer step (gradient accumulation)")
# A step sees batch x accum x seq_len tokens. The default 8K tokens suits Shakespeare; for all of Wikipedia (~6.7B
# tokens) aim for ~0.5M, as GPT-2 did, e.g. --seq-len 1024 --batch 16 --accum 32, so one pass is ~13K steps, not ~820K.
p.add_argument("--bf16", action=argparse.BooleanOptionalAction, help="bfloat16 autocast (default: on with CUDA)")
p.add_argument("--compile", action=argparse.BooleanOptionalAction, help="torch.compile the model (default: on with CUDA)")
p.add_argument("--tokenize-only", action="store_true", help="build the token cache and exit, e.g. on a cheap CPU machine")
p.add_argument("--bpe-chars", type=int, metavar="N", help="train the BPE on only the first N chars of the training text")
args = p.parse_args()

ckpt = torch.load(args.resume) if args.resume else None

# Tokenizing is slow on a big corpus (1% of Wikipedia: ~25s, mostly training the BPE), so the first run caches the
# result beside the text: <name>.<tokenizer>.tokens.bin holds the train ids then the val ids as raw uint16 (int32 if
# the vocab needs it), and .tokens.json the tokenizer and counts. Later runs memory-map the .bin, so ids are paged in
# from disk as batches touch them instead of all sitting in RAM. Changing the text file's size or mtime rebuilds it.
ckpt_tok = from_checkpoint(ckpt) if ckpt else None
vocab = ckpt_tok.vocab_size if isinstance(ckpt_tok, BPETokenizer) else None if ckpt else args.bpe
spec = f"bpe{vocab}" if vocab else "char"
cache = f"{os.path.splitext(args.text)[0]}.{spec}.tokens"
stat = os.stat(args.text)
source = {"size": stat.st_size, "mtime_ns": stat.st_mtime_ns, "split": 1 - args.val_frac}
CHUNK = 1 << 22  # 4M chars: big enough for the Rust tokenizer to use every core, small enough to keep memory flat
EOT_LINE = EOT + "\n"
# A text of documents ending in EOT lines (get_wikipedia.py's output) holds out every Nth document for validation, so
# val is a sample of the whole corpus. Holding out the tail instead would make it the last articles in the file,
# which for Wikipedia are the newest and least typical. Other texts (Shakespeare) hold out the tail.
with open(args.text) as f:
    docs = EOT_LINE in f.read(CHUNK)
every = max(2, round(1 / args.val_frac))
if docs:
    source["val_docs"] = every
if args.bpe_chars and not ckpt:
    source["bpe_chars"] = args.bpe_chars  # a tokenizer trained on a different sample gives different ids
    source["bpe_sample"] = "spread"
DTYPES = {"uint16": ("H", torch.uint16), "int32": ("i", torch.int32)}  # array typecode and torch dtype, both native-endian

def load_cache():
    try:
        meta = json.load(open(cache + ".json"))
        n_ids = meta["train_tokens"] + meta["val_tokens"]
        complete = os.path.getsize(cache + ".bin") == n_ids * array(DTYPES[meta["dtype"]][0]).itemsize
    except (OSError, ValueError, KeyError):
        return None
    # A resumed model must keep its original token -> id mapping, so the cached ids must come from that same tokenizer;
    # a new run wants one trained on this text, not one a resumed run brought in from its checkpoint.
    same_tok = (from_checkpoint({"tokenizer": meta["tokenizer"]}).state() == ckpt_tok.state() if ckpt
                else meta["trained_here"])
    return meta if complete and meta["source"] == source and same_tok else None

# The corpus is streamed in chunks rather than read whole: 1% of Wikipedia is 287M chars, which Python stores at
# 4 bytes/char (one emoji does it), and its token ids as a Python list cost ~36 bytes each.
def chunks():
    with open(args.text) as f:
        while chunk := f.read(CHUNK):
            yield chunk + f.readline()  # finish the line, so no line (the BPE encoding unit) is split across chunks

# (train part, val part) of each chunk. With documents, every Nth goes to val; a chunk ends at a line boundary, so an
# EOT line is never split, and a document continuing into the next chunk keeps its side. Otherwise, cut at char n.
def split_chunks(n):
    if docs:
        i = 0
        for c in chunks():
            train, val = [], []
            pieces = c.split(EOT_LINE)
            for j, piece in enumerate(pieces):
                ended = j < len(pieces) - 1
                (val if i % every == every - 1 else train).append(piece + (EOT_LINE if ended else ""))
                i += ended
            yield "".join(train), "".join(val)
    else:
        pos = 0
        for c in chunks():
            cut = min(max(n - pos, 0), len(c))
            yield c[:cut], c[cut:]
            pos += len(c)

# Training the BPE on all of Wikipedia takes long and needs RAM for every distinct word, and the merges a 32K vocab
# learns are settled within a few hundred million chars, so --bpe-chars trains on a sample. It is taken as CHUNK-sized
# pieces spread evenly through the training text (seeking, not reading it all), not its first N chars: Wikipedia's
# file order is by article ID, so its start is the oldest, broadest articles and would under-serve the rest (sports
# seasons, species, places, names). With documents the sample can include a val article; that only shapes the
# tokenizer, not the model.
def bpe_sample(n):
    k = math.ceil(args.bpe_chars / CHUNK)
    span = stat.st_size if docs else int(stat.st_size * n / max(total, 1))  # bytes of the training part, roughly
    if k * CHUNK >= span:  # the sample would be (nearly) the whole training text anyway
        yield from (t for t, _ in split_chunks(n) if t)
        return
    with open(args.text, "rb") as f:
        for i in range(k):
            f.seek(i * span // k)
            piece = f.read(CHUNK).decode("utf-8", errors="ignore")
            yield piece[piece.find("\n") + 1:piece.rfind("\n") + 1]  # whole lines only

total = 0
def build_cache():
    global total
    chars = set()
    if not docs or (not ckpt and not args.bpe):
        for c in chunks():  # first pass: length for the tail split point, and/or the alphabet for a char tokenizer
            total += len(c)
            if not ckpt and not args.bpe:
                chars.update(c)
    # Hold out a fraction to measure generalisation, not memorisation. 10% suits Shakespeare; on all of Wikipedia 0.5%
    # is still ~33M tokens, far more than an eval reads, and the other 9.5% goes to training.
    n = int(source["split"] * total)
    # A new tokenizer sees only training text (or a spread sample of it).
    tok = ckpt_tok or (BPETokenizer.train(bpe_sample(n) if args.bpe_chars else (t for t, _ in split_chunks(n) if t),
                                          args.bpe)
                       if args.bpe else CharTokenizer(sorted(chars)))
    dtype = "uint16" if tok.vocab_size <= 1 << 16 else "int32"
    encode = lambda text: array(DTYPES[dtype][0], tok.encode(text))
    n_train, val_parts, val_chars = 0, [], 0
    with open(cache + ".bin.part", "wb") as f:  # train ids go straight to disk; the val ids wait to be written after them
        for t, v in split_chunks(n):
            if t:
                ids = encode(t)
                ids.tofile(f)
                n_train += len(ids)
            if v:
                val_parts.append(encode(v))
                val_chars += len(v)
        for ids in val_parts:
            ids.tofile(f)
    meta = {"source": source, "tokenizer": tok.state(), "trained_here": not ckpt, "dtype": dtype, "train_tokens": n_train,
            "val_tokens": sum(map(len, val_parts)), "val_chars": val_chars}
    os.replace(cache + ".bin.part", cache + ".bin")  # renamed only once complete, .json last, so a killed run leaves no
    json.dump(meta, open(cache + ".json.part", "w"))  # half-written cache that looks valid
    os.replace(cache + ".json.part", cache + ".json")
    return meta

meta = load_cache()
print(f"tokens from {cache}.bin" if meta else f"tokenizing {args.text} into {cache}.bin")
meta = meta or build_cache()
tok = ckpt_tok or from_checkpoint({"tokenizer": meta["tokenizer"]})
n_train, n_val = meta["train_tokens"], meta["val_tokens"]
data = torch.from_file(cache + ".bin", shared=False, size=n_train + n_val, dtype=DTYPES[meta["dtype"]][1])  # memory-mapped
train_data, val_data = data[:n_train], data[n_train:]
chars_per_token = meta["val_chars"] / n_val
print(f"vocab {tok.vocab_size}, {chars_per_token:.2f} chars/token, {n_train} train tokens")
if args.tokenize_only:
    raise SystemExit

cfg = Config(**ckpt["cfg"]) if ckpt else Config(vocab_size=tok.vocab_size, seq_len=args.seq_len, d_model=args.d_model,
                                                 n_layers=args.layers, n_heads=args.heads, n_kv_heads=args.kv_heads,
                                                 dropout=args.dropout)
torch.set_float32_matmul_precision("high")  # lets CUDA use TF32 tensor cores for fp32 matmuls; no effect on MPS
device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
model = GPT(cfg).to(device)
print(f"{sum(p.numel() for p in model.parameters()) / 1e6:.1f}M params on {device}")

steps, warmup, batch, accum = args.steps, 200, args.batch, args.accum
step_tokens = batch * accum * cfg.seq_len
print(f"{step_tokens:,} tokens/step, {steps:,} steps = {steps * step_tokens / n_train:.2f} passes over the train set")
# Weight decay pulls weights toward 0. That regularises the matrices (and the tied embedding), but RMSNorm gains should
# sit near 1, so 1-D parameters are left undecayed.
params = list(model.parameters())  # each tensor once, so the tied embedding/head weight isn't listed twice
groups = [{"params": [p for p in params if p.dim() >= 2], "weight_decay": 0.1},
          {"params": [p for p in params if p.dim() < 2], "weight_decay": 0.0}]
opt = torch.optim.AdamW(groups, lr=args.lr, betas=(0.9, 0.95), fused=device == "cuda")
lr_at = lambda s: min(1, (s + 1) / warmup) * (0.1 + 0.45 * (1 + math.cos(math.pi * s / steps)))
sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_at)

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

start, best_val, t0 = 0, float("inf"), time.time()
windows = Windows(n_train, cfg.seq_len, args.seed)
assert windows.n >= batch, f"train text too short for --batch {batch} at --seq-len {cfg.seq_len}"
if ckpt:
    model.load_state_dict(ckpt["model"])
    try:
        opt.load_state_dict(ckpt["opt"])
    except ValueError:  # checkpoints from before the decay/no-decay split have one parameter group
        print("optimizer state not restored (old checkpoint format); Adam moments restart from zero")
    sd = ckpt["sched"]
    for k in ("base_lrs", "_last_lr"):  # an old schedule also lists one group: repeat its LR for each group
        if len(sd.get(k, [])) == 1:
            sd[k] = sd[k] * len(opt.param_groups)
    sched.load_state_dict(sd)
    start, best_val = ckpt["step"] + 1, ckpt.get("best_val", ckpt["val"])
    if "windows" in ckpt:  # older checkpoints sampled at random, so there is no position to pick up
        windows = Windows(n_train, cfg.seq_len, **ckpt["windows"])
    print(f"resumed from {args.resume} at step {start}, best val {best_val:.3f}, pass {windows.epoch} "
          f"window {windows.pos:,}/{windows.n:,}")

# bf16 autocast runs the matmuls at tensor-core speed with half the activation memory; unlike fp16 it keeps fp32's
# exponent range, so no loss scaling is needed. torch.compile fuses the elementwise ops (RoPE, RMSNorm, SwiGLU) into
# fewer kernels. Both are worth ~2-3x on a CUDA GPU; on MPS and CPU they are off unless asked for.
bf16 = device == "cuda" and torch.cuda.is_bf16_supported() if args.bf16 is None else args.bf16
autocast = lambda: torch.autocast(device, dtype=torch.bfloat16, enabled=bf16)
fwd = torch.compile(model) if (device == "cuda" if args.compile is None else args.compile) else model  # same weights;
print(f"bf16 {bf16}, compiled {fwd is not model}")  # checkpoints save `model`, whose keys lack compile's _orig_mod. prefix

def get_batch(d, starts):
    x = torch.stack([d[i:i + cfg.seq_len] for i in starts]).to(device).long()
    y = torch.stack([d[i + 1:i + cfg.seq_len + 1] for i in starts]).to(device).long()  # targets = inputs shifted by one
    return x, y

# The same val windows every eval, so a change in val loss is the model changing, not the sample.
val_starts = torch.randint(len(val_data) - cfg.seq_len - 1, (20, batch), generator=torch.Generator().manual_seed(1))

@torch.no_grad()
def val_loss():  # average over several batches so the number isn't single-batch noise
    model.eval()
    with autocast():
        loss = sum(fwd(*get_batch(val_data, s))[1].item() for s in val_starts) / len(val_starts)
    model.train()
    return loss

def save(path, step, val):  # written to a temporary name and renamed, so a pod dying mid-save can't corrupt a checkpoint
    torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(), "cfg": asdict(cfg),
                "tokenizer": tok.state(), "step": step, "val": val, "best_val": best_val, "windows": windows.state()},
               path + ".part")
    os.replace(path + ".part", path)

last = os.path.splitext(args.out)[0] + ".last.pt"

# Per-token losses aren't comparable across tokenizers (a BPE token covers several chars), so also report
# bits per character: the cost of encoding the text, which is the same yardstick for any tokenizer.
bits_per_char = lambda loss: loss / chars_per_token / math.log(2)

for step in range(start, steps):
    opt.zero_grad(set_to_none=True)
    loss = 0.0
    for _ in range(accum):  # gradients add up across backward calls, so each micro-batch's loss is scaled by 1/accum
        with autocast():
            micro = fwd(*get_batch(train_data, windows.next(batch)))[1] / accum
        micro.backward()
        loss += micro.detach()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step()
    sched.step()
    if step % 250 == 0 or step == steps - 1:
        val = val_loss()
        saved = val < best_val
        if saved:  # keep the best-generalising weights, not the last (most overfit) ones
            best_val = val
            save(args.out, step, val)
        save(last, step, val)  # always the latest state, so a run that dies resumes from here, not the last best
        print(step, "train", round(loss.item(), 3), "val", round(val, 3), "bpc", round(bits_per_char(val), 3), f"{time.time() - t0:.0f}s", f"-> saved {args.out}" if saved else "")
    elif step % 100 == 0:
        print(step, "train", round(loss.item(), 3))

model.eval()  # turn dropout off for sampling
out = model.generate(torch.tensor([tok.encode("\n")], device=device), 300)
print(tok.decode(out[0].tolist()))
