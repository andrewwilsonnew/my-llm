import argparse, math, time
from dataclasses import asdict
import torch
from model import Config, GPT
from tokenizer import BPETokenizer, CharTokenizer, from_checkpoint

p = argparse.ArgumentParser()
p.add_argument("text")
p.add_argument("steps", type=int, nargs="?", default=2500)  # on the complete works, val loss flattens by ~2,500 steps with or without dropout
p.add_argument("--out", default="ckpt.pt", help="checkpoint written whenever val loss hits a new best")
p.add_argument("--resume", help="checkpoint to continue training from")
p.add_argument("--bpe", type=int, metavar="VOCAB", help="train a byte-level BPE tokenizer of this vocab size instead of chars")
p.add_argument("--d-model", type=int, default=384)
p.add_argument("--layers", type=int, default=6)
p.add_argument("--heads", type=int, default=6)  # keep d_model / heads = 64, the usual head size
p.add_argument("--lr", type=float, default=1e-3)  # bigger models want a lower peak LR, e.g. 6e-4 at ~50M+ params
p.add_argument("--dropout", type=float, default=0.2)  # 0 when the data is seen less than once (e.g. Wikipedia): nothing to memorise
args = p.parse_args()

ckpt = torch.load(args.resume) if args.resume else None
text = open(args.text).read()
n = int(0.9 * len(text))
train_text, val_text = text[:n], text[n:]  # hold out the last 10% to measure generalisation, not memorisation
# A resumed model must keep its original token -> id mapping; a new tokenizer only sees the training text.
tok = from_checkpoint(ckpt) if ckpt else BPETokenizer.train(train_text, args.bpe) if args.bpe else CharTokenizer.train(text)
train_data, val_data = torch.tensor(tok.encode(train_text)), torch.tensor(tok.encode(val_text))
chars_per_token = len(val_text) / len(val_data)
print(f"vocab {tok.vocab_size}, {chars_per_token:.2f} chars/token, {len(train_data)} train tokens")

cfg = Config(**ckpt["cfg"]) if ckpt else Config(vocab_size=tok.vocab_size, seq_len=256,
                                                 d_model=args.d_model, n_layers=args.layers, n_heads=args.heads, dropout=args.dropout)
torch.set_float32_matmul_precision("high")  # lets CUDA use TF32 tensor cores for fp32 matmuls; no effect on MPS
device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
model = GPT(cfg).to(device)
print(f"{sum(p.numel() for p in model.parameters()) / 1e6:.1f}M params on {device}")

steps, warmup, batch = args.steps, 200, 32
opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.1)
lr_at = lambda s: min(1, (s + 1) / warmup) * (0.1 + 0.45 * (1 + math.cos(math.pi * s / steps)))
sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_at)

start, best_val, t0 = 0, float("inf"), time.time()
if ckpt:
    model.load_state_dict(ckpt["model"])
    opt.load_state_dict(ckpt["opt"])
    sched.load_state_dict(ckpt["sched"])
    start, best_val = ckpt["step"] + 1, ckpt["val"]
    print(f"resumed from {args.resume} at step {start}, best val {best_val:.3f}")

def get_batch(split):
    d = train_data if split == "train" else val_data
    ix = torch.randint(len(d) - cfg.seq_len - 1, (batch,))
    x = torch.stack([d[i:i + cfg.seq_len] for i in ix]).to(device)
    y = torch.stack([d[i + 1:i + cfg.seq_len + 1] for i in ix]).to(device)  # targets = inputs shifted by one
    return x, y

@torch.no_grad()
def val_loss(iters=20):  # average over several batches so the number isn't single-batch noise
    model.eval()
    loss = sum(model(*get_batch("val"))[1].item() for _ in range(iters)) / iters
    model.train()
    return loss

# Per-token losses aren't comparable across tokenizers (a BPE token covers several chars), so also report
# bits per character: the cost of encoding the text, which is the same yardstick for any tokenizer.
bits_per_char = lambda loss: loss / chars_per_token / math.log(2)

for step in range(start, steps):
    _, loss = model(*get_batch("train"))
    opt.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step()
    sched.step()
    if step % 250 == 0 or step == steps - 1:
        val = val_loss()
        saved = val < best_val
        if saved:  # keep the best-generalising weights, not the last (most overfit) ones
            best_val = val
            torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                        "cfg": asdict(cfg), "tokenizer": tok.state(), "step": step, "val": val}, args.out)
        print(step, "train", round(loss.item(), 3), "val", round(val, 3), "bpc", round(bits_per_char(val), 3), f"{time.time() - t0:.0f}s", f"-> saved {args.out}" if saved else "")
    elif step % 100 == 0:
        print(step, "train", round(loss.item(), 3))

model.eval()  # turn dropout off for sampling
out = model.generate(torch.tensor([tok.encode("\n")], device=device), 300)
print(tok.decode(out[0].tolist()))
