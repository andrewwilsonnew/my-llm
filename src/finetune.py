import argparse, json, math, os, random, time
from dataclasses import asdict
import torch
from model import Config, GPT
from tokenizer import from_checkpoint
from chat import add_chat_tokens, fit_chat

# Supervised fine-tuning (SFT) for chat: continues training a base checkpoint on conversations, with the loss only on
# the assistant's replies. Pretraining taught the model language and facts; this teaches it the turn-taking format,
# to answer rather than continue the user's text, and to stop (EOT) when the answer is done. It changes how the model
# talks, not what it knows: a small model's facts stay as unreliable as they were.
p = argparse.ArgumentParser()
p.add_argument("base", help="pretrained checkpoint from train.py (BPE)")
p.add_argument("--data", default="chat_train.jsonl", help='JSONL, one {"messages": [{"role", "content"}, ...]} per line')
p.add_argument("--val", default="chat_val.jsonl", help="held-out conversations, same format")
p.add_argument("--out", default="chat.pt")
p.add_argument("--epochs", type=float, default=1.0, help="passes over the training conversations")
p.add_argument("--max-convs", type=int, help="use only the first N training conversations (for a quick trial)")
p.add_argument("--lr", type=float, default=1e-4)  # ~1/10 of pretraining's: adjust the model, don't overwrite it
p.add_argument("--batch", type=int, default=16, help="conversations per forward pass")
p.add_argument("--accum", type=int, default=1, help="forward passes per optimizer step")
p.add_argument("--eval-every", type=int, default=200)
p.add_argument("--bf16", action=argparse.BooleanOptionalAction, help="bfloat16 autocast (default: on with CUDA)")
p.add_argument("--compile", action=argparse.BooleanOptionalAction, help="torch.compile (default: on with CUDA)")
p.add_argument("--seed", type=int, default=0)
args = p.parse_args()
random.seed(args.seed)

ckpt = torch.load(args.base, map_location="cpu")
tok = from_checkpoint(ckpt)
model = GPT(Config(**ckpt["cfg"]))
model.load_state_dict(ckpt["model"])
base_vocab = model.cfg.vocab_size
add_chat_tokens(model, tok)
cfg = model.cfg
print(f"base {args.base}: step {ckpt['step']}, val {ckpt['val']:.3f}; vocab {base_vocab} -> {cfg.vocab_size} with role tokens")

# Each conversation becomes one example, cut at a turn boundary to fit the context window (seq_len inputs plus the
# one-token shift for targets). Targets are -100 (ignored by cross_entropy) wherever the mask says context.
def load(path, limit=None):
    examples, dropped, t0 = [], 0, time.time()
    with open(path, encoding="utf-8") as f:
        for i, line in enumerate(f):
            if limit and i >= limit:
                break
            fit = fit_chat(tok, json.loads(line)["messages"], cfg.seq_len + 1)
            if fit:
                ids, mask = fit
                examples.append((ids, [t if m else -100 for t, m in zip(ids, mask)]))
            else:
                dropped += 1
    trained = sum(sum(t != -100 for t in y) for _, y in examples)
    print(f"{path}: {len(examples):,} conversations ({dropped:,} dropped: first reply longer than {cfg.seq_len} tokens), "
          f"{trained:,} trained tokens, {time.time() - t0:.0f}s")
    return examples

train, val_set = load(args.data, args.max_convs), load(args.val, 1000)

device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
torch.set_float32_matmul_precision("high")
model.to(device)
bf16 = device == "cuda" and torch.cuda.is_bf16_supported() if args.bf16 is None else args.bf16
autocast = lambda: torch.autocast(device, dtype=torch.bfloat16, enabled=bf16)
# Padded batches vary in length, so compile with dynamic shapes rather than recompiling for each new length.
fwd = torch.compile(model, dynamic=True) if (device == "cuda" if args.compile is None else args.compile) else model

# Batches are padded to their longest conversation. Grouping similar lengths (sort within shuffled pools of 50
# batches) cuts the padding a lot, while the pools and the batch order keep it random.
def batches(examples, shuffle=True):
    order = list(range(len(examples)))
    if shuffle:
        random.shuffle(order)
    pool = 50 * args.batch
    out = []
    for i in range(0, len(order), pool):
        chunk = sorted(order[i:i + pool], key=lambda j: len(examples[j][0]))
        out += [chunk[k:k + args.batch] for k in range(0, len(chunk), args.batch)]
    if shuffle:
        random.shuffle(out)
    return out

# Inputs pad with EOT, targets with -100, so padding is never trained on. Lengths round up to a multiple of 64, so the
# GPU allocator (and torch.compile) see a handful of shapes instead of one per batch, which on MPS otherwise piles
# up cached blocks of every size.
def collate(examples, idx):
    T = min(-(-(max(len(examples[j][0]) for j in idx) - 1) // 64) * 64, cfg.seq_len)
    x = torch.full((len(idx), T), tok.eot, dtype=torch.long)
    y = torch.full((len(idx), T), -100, dtype=torch.long)
    for r, j in enumerate(idx):
        ids, tgt = examples[j]
        x[r, :len(ids) - 1] = torch.tensor(ids[:-1])
        y[r, :len(ids) - 1] = torch.tensor(tgt[1:])
    return x.to(device), y.to(device)

val_batches = batches(val_set, shuffle=False)

@torch.no_grad()
def val_loss():
    model.eval()
    with autocast():
        loss = sum(fwd(*collate(val_set, b), sparse_targets=True)[1].item() for b in val_batches) / len(val_batches)
    model.train()
    if device == "mps":
        torch.mps.empty_cache()  # eval's batch shapes would otherwise stay cached on top of training's
    return loss

steps_per_epoch = len(batches(train)) // args.accum
steps = max(1, int(args.epochs * steps_per_epoch))
warmup = min(100, steps // 10)
params = list(model.parameters())
opt = torch.optim.AdamW([{"params": [p for p in params if p.dim() >= 2], "weight_decay": 0.1},
                         {"params": [p for p in params if p.dim() < 2], "weight_decay": 0.0}],
                        lr=args.lr, betas=(0.9, 0.95), fused=device == "cuda")
lr_at = lambda s: min(1, (s + 1) / max(1, warmup)) * (0.1 + 0.45 * (1 + math.cos(math.pi * s / steps)))
sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_at)
print(f"{steps:,} steps ({args.epochs:g} epochs of {steps_per_epoch:,}), batch {args.batch} x accum {args.accum}, "
      f"bf16 {bf16}, compiled {fwd is not model}, on {device}")

def save(step, val):
    torch.save({"model": model.state_dict(), "cfg": asdict(cfg), "tokenizer": tok.state(), "step": step, "val": val,
                "chat": True, "base": os.path.basename(args.base)}, args.out + ".part")
    os.replace(args.out + ".part", args.out)

best, t0, queue, saved_any = val_loss(), time.time(), [], False
print(f"step 0 val {best:.3f} (base model, before fine-tuning)")
model.train()
for step in range(steps):
    opt.zero_grad(set_to_none=True)
    loss = 0.0
    for _ in range(args.accum):
        if not queue:
            queue = batches(train)
        with autocast():
            micro = fwd(*collate(train, queue.pop()), sparse_targets=True)[1] / args.accum
        micro.backward()
        loss += micro.detach()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step()
    sched.step()
    if (step + 1) % args.eval_every == 0 or step == steps - 1:
        val = val_loss()
        saved = val < best
        if saved:
            best, saved_any = val, True
            save(step, val)
        print(step + 1, "train", round(loss.item(), 3), "val", round(val, 3), f"{time.time() - t0:.0f}s",
              f"-> saved {args.out}" if saved else "")
    elif (step + 1) % 50 == 0:
        print(step + 1, "train", round(loss.item(), 3))
if not saved_any:  # val never beat the base model's (e.g. a tiny trial run); still write the result
    save(steps - 1, val)
