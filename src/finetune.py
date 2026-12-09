import argparse, json, os, random, time
from dataclasses import asdict
from itertools import islice
import torch
from chat import add_chat_tokens, fit_chats
from common import (add_speed_args, cosine_schedule, data_path, load_checkpoint, make_optimizer, pick_device,
                    save_checkpoint, speed_setup, train_step)

# Supervised fine-tuning (SFT) for chat: continues training a base checkpoint on conversations, with the loss only on
# the assistant's replies. Pretraining taught the model language and facts; this teaches it the turn-taking format,
# to answer rather than continue the user's text, and to stop (EOT) when the answer is done. It changes how the model
# talks, not what it knows: its facts stay as reliable, or unreliable, as pretraining left them.

def parse_args(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("base", help="pretrained checkpoint from train.py (BPE)")
    p.add_argument("--data", default=data_path("chat_train.jsonl"), help='JSONL, one {"messages": [{"role", "content"}, ...]} per line')
    p.add_argument("--val", default=data_path("chat_val.jsonl"), help="held-out conversations, same format")
    p.add_argument("--out", default=data_path("chat.safetensors"), help=".safetensors, or .pt")
    p.add_argument("--epochs", type=float, default=1.0, help="passes over the training conversations")
    p.add_argument("--max-convs", type=int, help="use only the first N training conversations (for a quick trial)")
    p.add_argument("--lr", type=float, default=1e-4)  # ~1/10 of pretraining's: adjust the model, don't overwrite it
    p.add_argument("--batch", type=int, default=16, help="conversations per forward pass")
    p.add_argument("--accum", type=int, default=1, help="forward passes per optimizer step")
    p.add_argument("--eval-every", type=int, default=200)
    add_speed_args(p)
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args(argv)

# Each conversation becomes one example, cut at a turn boundary to fit the context window (seq_len inputs plus the
# one-token shift for targets). Targets are -100 (ignored by cross_entropy) wherever the mask says context.
# The file is read CHUNK conversations at a time and each chunk encoded in one batch (fit_chats sends every message
# line to the tokenizer at once, across all cores): ~2.5x faster than message by message, which took ~20 minutes for
# 460K conversations on a pod. Each example is kept as two int32 tensors, a tenth of the memory of Python lists of
# ints (~20GB for the full set). Splitting chunks across worker processes was tried and didn't help.
CHUNK = 10_000

def load_examples(path, tok, seq_len, limit=None):
    examples, dropped, t0 = [], 0, time.time()
    with open(path, encoding="utf-8") as f:
        lines = islice(f, limit)  # limit None reads them all
        while chunk := list(islice(lines, CHUNK)):
            for fit in fit_chats(tok, [json.loads(line)["messages"] for line in chunk], seq_len + 1):
                if fit:
                    ids, mask = torch.tensor(fit[0], dtype=torch.int32), torch.tensor(fit[1])
                    examples.append((ids, torch.where(mask, ids, -100)))
                else:
                    dropped += 1
    trained = sum(int((y != -100).sum()) for _, y in examples)
    print(f"{path}: {len(examples):,} conversations ({dropped:,} dropped: first reply longer than {seq_len} tokens), "
          f"{trained:,} trained tokens, {time.time() - t0:.0f}s")
    return examples

# Batches (lists of example indices) are padded to their longest conversation. Grouping similar lengths (sort within
# shuffled pools of 50 batches) cuts the padding a lot, while the pools and the batch order keep it random.
def batches(examples, batch, shuffle=True):
    order = list(range(len(examples)))
    if shuffle:
        random.shuffle(order)
    pool = 50 * batch
    out = []
    for i in range(0, len(order), pool):
        chunk = sorted(order[i:i + pool], key=lambda j: len(examples[j][0]))
        out += [chunk[k:k + batch] for k in range(0, len(chunk), batch)]
    if shuffle:
        random.shuffle(out)
    return out

# Inputs pad with EOT, targets with -100, so padding is never trained on. Lengths round up to a multiple of 64, so the
# GPU allocator (and torch.compile) see a handful of shapes instead of one per batch, which on MPS otherwise piles
# up cached blocks of every size.
def collate(examples, idx, pad, seq_len):
    T = min(-(-(max(len(examples[j][0]) for j in idx) - 1) // 64) * 64, seq_len)
    x = torch.full((len(idx), T), pad, dtype=torch.long)
    y = torch.full((len(idx), T), -100, dtype=torch.long)
    for r, j in enumerate(idx):
        ids, tgt = examples[j]
        x[r, :len(ids) - 1] = ids[:-1]
        y[r, :len(ids) - 1] = tgt[1:]
    return x, y

def main(argv=None):
    args = parse_args(argv)
    random.seed(args.seed)  # batch order
    torch.manual_seed(args.seed)  # the role tokens' starting embeddings

    model, tok, ckpt = load_checkpoint(args.base)
    base_vocab = model.cfg.vocab_size
    add_chat_tokens(model, tok)
    cfg = model.cfg
    print(f"base {args.base}: step {ckpt['step']}, val {ckpt['val']:.3f}; vocab {base_vocab} -> {cfg.vocab_size} with role tokens")

    train = load_examples(args.data, tok, cfg.seq_len, args.max_convs)
    val_set = load_examples(args.val, tok, cfg.seq_len, 1000)

    device = pick_device()
    model.to(device)
    # Padded batches vary in length, so compile with dynamic shapes rather than recompiling for each new length.
    fwd, autocast, bf16 = speed_setup(model, device, args.bf16, args.compile, dynamic=True)
    batch = lambda examples, idx: tuple(t.to(device) for t in collate(examples, idx, tok.eot, cfg.seq_len))
    val_batches = batches(val_set, args.batch, shuffle=False)

    @torch.no_grad()
    def val_loss():
        model.eval()
        with autocast():
            loss = sum(fwd(*batch(val_set, b), sparse_targets=True)[1].item() for b in val_batches) / len(val_batches)
        model.train()
        if device == "mps":  # pragma: no cover  (Apple GPUs only; CI runs on Linux)
            torch.mps.empty_cache()  # eval's batch shapes would otherwise stay cached on top of training's
        return loss

    steps_per_epoch = len(batches(train, args.batch)) // args.accum
    steps = max(1, int(args.epochs * steps_per_epoch))
    warmup = min(100, steps // 10)
    opt = make_optimizer(model, args.lr, device)
    sched = cosine_schedule(opt, steps, warmup)
    print(f"{steps:,} steps ({args.epochs:g} epochs of {steps_per_epoch:,}), batch {args.batch} x accum {args.accum}, "
          f"bf16 {bf16}, compiled {fwd is not model}, on {device}")

    def save(step, val):
        save_checkpoint({"model": model.state_dict(), "cfg": asdict(cfg), "tokenizer": tok.state(), "step": step,
                         "val": val, "chat": True, "base": os.path.basename(args.base)}, args.out)

    queue = []
    def next_batch():  # the next padded batch, starting a freshly shuffled pass when this one runs out
        if not queue:
            queue.extend(batches(train, args.batch))
        return batch(train, queue.pop())

    best, t0, saved_any = val_loss(), time.time(), False
    print(f"step 0 val {best:.3f} (base model, before fine-tuning)")
    model.train()
    for step in range(steps):
        loss = train_step(model, fwd, opt, sched, autocast, next_batch, args.accum, sparse_targets=True)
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

if __name__ == "__main__":
    main()
