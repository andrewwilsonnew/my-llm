import argparse, json, math, os, time
from array import array
from dataclasses import asdict
import torch
from model import Config, GPT
from tokenizer import EOT, BPETokenizer, CharTokenizer, from_checkpoint
from common import (Windows, add_speed_args, atomic_save, cosine_schedule, data_path, make_optimizer, pick_device,
                    read_checkpoint, rng_state, save_checkpoint, set_rng_state, speed_setup, train_step)

def parse_args(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("text")
    p.add_argument("steps", type=int, nargs="?", default=2500)  # on the complete works, val loss flattens by ~2,500 steps with or without dropout
    p.add_argument("--out", default=data_path("ckpt.safetensors"),
                   help="checkpoint written whenever val loss hits a new best (.safetensors, or .pt); "
                   "<out>.last.pt is also written at every eval, to resume from")
    p.add_argument("--resume", help="checkpoint to continue training from (normally <out>.last.pt)")
    p.add_argument("--init-from", metavar="CKPT",
                   help="start a new run from this model's weights and tokenizer, with a fresh optimizer and schedule; "
                        "a longer --seq-len stretches its context (RoPE scaling) for the run to train into. The "
                        "model-shape flags are ignored")
    p.add_argument("--bpe", type=int, metavar="VOCAB", help="train a byte-level BPE tokenizer of this vocab size instead of chars")
    p.add_argument("--d-model", type=int, default=384)
    p.add_argument("--layers", type=int, default=6)
    p.add_argument("--heads", type=int, default=6)  # keep d_model / heads = 64, the usual head size
    p.add_argument("--kv-heads", type=int, help="key/value heads for grouped-query attention (default: same as --heads)")
    p.add_argument("--seq-len", type=int, default=256, help="context window in tokens")
    p.add_argument("--val-frac", type=float, default=0.1, help="fraction of the text held out for validation")
    p.add_argument("--seed", type=int, default=0, help="seed for the initial weights, dropout and the order training windows are visited in")
    p.add_argument("--lr", type=float, default=1e-3)  # bigger models want a lower peak LR, e.g. 6e-4 at ~50M+ params
    p.add_argument("--dropout", type=float, default=0.2)  # 0 when the data is seen less than once (e.g. Wikipedia): nothing to memorise
    p.add_argument("--batch", type=int, default=32, help="sequences per forward pass; lower it if the GPU runs out of memory")
    p.add_argument("--accum", type=int, default=1, help="forward passes per optimizer step (gradient accumulation)")
    # A step sees batch x accum x seq_len tokens. The default 8K tokens suits Shakespeare; for all of Wikipedia (~6.7B
    # tokens) aim for ~0.5M, as GPT-2 did, e.g. --seq-len 1024 --batch 16 --accum 32, so one pass is ~13K steps, not ~820K.
    add_speed_args(p)
    p.add_argument("--tokenize-only", action="store_true", help="build the token cache and exit, e.g. on a cheap CPU machine")
    p.add_argument("--bpe-chars", type=int, metavar="N", help="train the BPE on only the first N chars of the training text")
    return p.parse_args(argv)

CHUNK = 1 << 22  # 4M chars: big enough for the Rust tokenizer to use every core, small enough to keep memory flat
EOT_LINE = EOT + "\n"
DTYPES = {"uint16": ("H", torch.uint16), "int32": ("i", torch.int32)}  # array typecode and torch dtype, both native-endian

# A text file and its token ids, split into train and val.
# Tokenizing is slow on a big corpus (1% of Wikipedia: ~25s, mostly training the BPE), so the first run caches the
# result beside the text: <name>.<tokenizer>.tokens.bin holds the train ids then the val ids as raw uint16 (int32 if
# the vocab needs it), and .tokens.json the tokenizer and counts. Later runs memory-map the .bin, so ids are paged in
# from disk as batches touch them instead of all sitting in RAM. Changing the text file's size or mtime rebuilds it.
# ckpt_tok is a resumed checkpoint's tokenizer: its ids are kept, rather than training a new one on this text.
class Corpus:
    def __init__(self, text, val_frac=0.1, bpe=None, bpe_chars=None, ckpt_tok=None):
        self.text, self.bpe, self.bpe_chars, self.ckpt_tok = text, bpe, bpe_chars, ckpt_tok
        self.resumed = ckpt_tok is not None
        vocab = ckpt_tok.vocab_size if isinstance(ckpt_tok, BPETokenizer) else None if self.resumed else bpe
        spec = f"bpe{vocab}" if vocab else "char"
        self.cache = f"{os.path.splitext(text)[0]}.{spec}.tokens"
        self.stat = os.stat(text)
        self.source = {"size": self.stat.st_size, "mtime_ns": self.stat.st_mtime_ns, "split": 1 - val_frac}
        # A text of documents ending in EOT lines (get_wikipedia.py's output) holds out every Nth document for
        # validation, so val is a sample of the whole corpus. Holding out the tail instead would make it the last
        # articles in the file, which for Wikipedia are the newest and least typical. Other texts (Shakespeare) hold
        # out the tail.
        with open(text) as f:
            self.docs = EOT_LINE in f.read(CHUNK)
        self.every = max(2, round(1 / val_frac))
        if self.docs:
            self.source["val_docs"] = self.every
        if bpe_chars and not self.resumed:
            self.source["bpe_chars"] = bpe_chars  # a tokenizer trained on a different sample gives different ids
            self.source["bpe_sample"] = "spread"
        self.total = 0

    # The tokenizer, the cache's metadata, and the train and val ids (memory-mapped): from the cache when it matches,
    # otherwise built and cached first.
    def load(self):
        meta = self.load_cache()
        print(f"tokens from {self.cache}.bin" if meta else f"tokenizing {self.text} into {self.cache}.bin")
        meta = meta or self.build_cache()
        tok = self.ckpt_tok or from_checkpoint({"tokenizer": meta["tokenizer"]})
        n_train, n_val = meta["train_tokens"], meta["val_tokens"]
        data = torch.from_file(self.cache + ".bin", shared=False, size=n_train + n_val, dtype=DTYPES[meta["dtype"]][1])
        return tok, meta, data[:n_train], data[n_train:]


    def load_cache(self):
        try:
            meta = json.load(open(self.cache + ".json"))
            n_ids = meta["train_tokens"] + meta["val_tokens"]
            complete = os.path.getsize(self.cache + ".bin") == n_ids * array(DTYPES[meta["dtype"]][0]).itemsize
        except (OSError, ValueError, KeyError):
            return None
        # A resumed model must keep its original token -> id mapping, so the cached ids must come from that same tokenizer;
        # a new run wants one trained on this text, not one a resumed run brought in from its checkpoint.
        same_tok = (from_checkpoint({"tokenizer": meta["tokenizer"]}).state() == self.ckpt_tok.state() if self.resumed
                    else meta["trained_here"])
        # On resume the tokenizer comes from the checkpoint and same_tok checks it directly, so how the cached one was
        # trained (the bpe_* keys a fresh --bpe-chars run records) doesn't matter. Comparing them anyway made every resume of
        # a --bpe-chars run miss the cache and re-tokenize the whole corpus.
        drop_bpe = lambda s: {k: v for k, v in s.items() if not (self.resumed and k.startswith("bpe_"))}
        return meta if complete and drop_bpe(meta["source"]) == drop_bpe(self.source) and same_tok else None

    # The corpus is streamed in chunks rather than read whole: 1% of Wikipedia is 287M chars, which Python stores at
    # 4 bytes/char (one emoji does it), and its token ids as a Python list cost ~36 bytes each.
    def chunks(self):
        with open(self.text) as f:
            while chunk := f.read(CHUNK):
                yield chunk + f.readline()  # finish the line, so no line (the BPE encoding unit) is split across chunks

    # (train part, val part) of each chunk. With documents, every Nth goes to val; a chunk ends at a line boundary, so an
    # EOT line is never split, and a document continuing into the next chunk keeps its side. Otherwise, cut at char n.
    def split_chunks(self, n):
        if self.docs:
            i = 0
            for c in self.chunks():
                train, val = [], []
                pieces = c.split(EOT_LINE)
                for j, piece in enumerate(pieces):
                    ended = j < len(pieces) - 1
                    (val if i % self.every == self.every - 1 else train).append(piece + (EOT_LINE if ended else ""))
                    i += ended
                yield "".join(train), "".join(val)
        else:
            pos = 0
            for c in self.chunks():
                cut = min(max(n - pos, 0), len(c))
                yield c[:cut], c[cut:]
                pos += len(c)

    # Training the BPE on all of Wikipedia takes long and needs RAM for every distinct word, and the merges a 32K vocab
    # learns are settled within a few hundred million chars, so --bpe-chars trains on a sample. It is taken as CHUNK-sized
    # pieces spread evenly through the training text (seeking, not reading it all), not its first N chars: Wikipedia's
    # file order is by article ID, so its start is the oldest, broadest articles and would under-serve the rest (sports
    # seasons, species, places, names). With documents the sample can include a val article; that only shapes the
    # tokenizer, not the model.
    def bpe_sample(self, n):
        k = math.ceil(self.bpe_chars / CHUNK)
        span = self.stat.st_size if self.docs else int(self.stat.st_size * n / max(self.total, 1))  # bytes of the training part, roughly
        if k * CHUNK >= span:  # the sample would be (nearly) the whole training text anyway
            yield from (t for t, _ in self.split_chunks(n) if t)
            return
        with open(self.text, "rb") as f:
            for i in range(k):
                f.seek(i * span // k)
                piece = f.read(CHUNK).decode("utf-8", errors="ignore")
                yield piece[piece.find("\n") + 1:piece.rfind("\n") + 1]  # whole lines only

    def build_cache(self):
        chars = set()
        if not self.docs or (not self.resumed and not self.bpe):
            for c in self.chunks():  # first pass: length for the tail split point, and/or the alphabet for a char tokenizer
                self.total += len(c)
                if not self.resumed and not self.bpe:
                    chars.update(c)
        # Hold out a fraction to measure generalisation, not memorisation. 10% suits Shakespeare; on all of Wikipedia 0.5%
        # is still ~33M tokens, far more than an eval reads, and the other 9.5% goes to training.
        n = int(self.source["split"] * self.total)
        # A new tokenizer sees only training text (or a spread sample of it).
        tok = self.ckpt_tok or (BPETokenizer.train(self.bpe_sample(n) if self.bpe_chars else
                                                   (t for t, _ in self.split_chunks(n) if t), self.bpe)
                                if self.bpe else CharTokenizer(sorted(chars)))
        dtype = "uint16" if tok.vocab_size <= 1 << 16 else "int32"
        encode = lambda text: array(DTYPES[dtype][0], tok.encode(text))
        n_train, val_parts, val_chars = 0, [], 0
        with open(self.cache + ".bin.part", "wb") as f:  # train ids go straight to disk; the val ids wait to be written after them
            for t, v in self.split_chunks(n):
                if t:
                    ids = encode(t)
                    ids.tofile(f)
                    n_train += len(ids)
                if v:
                    val_parts.append(encode(v))
                    val_chars += len(v)
            for ids in val_parts:
                ids.tofile(f)
        meta = {"source": self.source, "tokenizer": tok.state(), "trained_here": not self.resumed, "dtype": dtype,
                "train_tokens": n_train, "val_tokens": sum(map(len, val_parts)), "val_chars": val_chars}
        # Renamed only once complete, .json last, so a killed run leaves no half-written cache that looks valid.
        os.replace(self.cache + ".bin.part", self.cache + ".bin")
        json.dump(meta, open(self.cache + ".json.part", "w"))
        os.replace(self.cache + ".json.part", self.cache + ".json")
        return meta

def main(argv=None):
    args = parse_args(argv)
    torch.manual_seed(args.seed)  # the same command gives the same run: initial weights, dropout
    if args.resume and args.init_from:
        raise SystemExit("--resume continues a run; --init-from starts a new one from a model's weights: pick one")
    ckpt = read_checkpoint(args.resume) if args.resume else None
    if ckpt and "opt" not in ckpt:
        raise SystemExit(f"{args.resume} has no optimizer state: resume from the <out>.last.pt checkpoint, which does")
    init = read_checkpoint(args.init_from) if args.init_from else None
    source = ckpt or init  # either way the run keeps that model's tokenizer, so its ids mean the same tokens
    init_from = os.path.basename(args.init_from) if init else (ckpt or {}).get("init_from")
    corpus = Corpus(args.text, args.val_frac, args.bpe, args.bpe_chars, from_checkpoint(source) if source else None)
    tok, meta, train_data, val_data = corpus.load()
    n_train, n_val = len(train_data), len(val_data)
    if not n_val:
        raise SystemExit(f"{args.text} gave no validation tokens; raise --val-frac or use a longer text")
    chars_per_token = meta["val_chars"] / n_val
    print(f"vocab {tok.vocab_size}, {chars_per_token:.2f} chars/token, {n_train} train tokens")
    if args.tokenize_only:
        return

    if ckpt:
        cfg = Config(**ckpt["cfg"])
    elif init:
        cfg = Config(**{**init["cfg"], "dropout": args.dropout})
    else:
        cfg = Config(vocab_size=tok.vocab_size, seq_len=args.seq_len, d_model=args.d_model, n_layers=args.layers,
                     n_heads=args.heads, n_kv_heads=args.kv_heads, dropout=args.dropout)
    device = pick_device()
    model = GPT(cfg)
    if init:
        model.load_state_dict(init["model"])
        trained = cfg.seq_len
        model.extend_context(args.seq_len)  # cfg is model.cfg: the run and its checkpoints use the new window
        print(f"initialised from {args.init_from}: context {trained} -> {cfg.seq_len}, RoPE base {cfg.rope_base:,.0f}")
    model.to(device)
    print(f"{sum(p.numel() for p in model.parameters()) / 1e6:.1f}M params on {device}")

    # Warmup is 200 steps, or a tenth of a shorter run, so a short run still reaches the peak LR.
    steps, warmup, batch, accum = args.steps, min(200, args.steps // 10), args.batch, args.accum
    step_tokens = batch * accum * cfg.seq_len
    print(f"{step_tokens:,} tokens/step, {steps:,} steps = {steps * step_tokens / n_train:.2f} passes over the train set")
    opt = make_optimizer(model, args.lr, device)  # AdamW; decays the matrices, not the RMSNorm gains
    sched = cosine_schedule(opt, steps, warmup)

    start, best_val, t0 = 0, float("inf"), time.time()
    windows = Windows(n_train, cfg.seq_len, args.seed)
    if windows.n < batch:
        raise SystemExit(f"train text too short for --batch {batch} at --seq-len {cfg.seq_len}")
    if n_val <= cfg.seq_len + 1:
        raise SystemExit(f"val text too short: {n_val} tokens, needs more than --seq-len {cfg.seq_len} + 1; "
                         "raise --val-frac or lower --seq-len")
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

    fwd, autocast, bf16 = speed_setup(model, device, args.bf16, args.compile)  # bf16 + torch.compile, on by default with CUDA
    print(f"bf16 {bf16}, compiled {fwd is not model}")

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

    # The best checkpoint holds what sampling, serving and fine-tuning need; .last.pt adds the optimizer and schedule
    # state for resuming. Adam's two moments per weight make that state twice the size of the weights.
    def save(path, step, val, resumable=False):
        state = {"model": model.state_dict(), "cfg": asdict(cfg), "tokenizer": tok.state(), "step": step, "val": val,
                 "best_val": best_val, "windows": windows.state()}
        if init_from:  # the model this run started from, kept through resumes
            state["init_from"] = init_from
        if resumable:  # .last.pt: a torch file, as it holds optimizer state
            atomic_save(state | {"opt": opt.state_dict(), "sched": sched.state_dict(), "rng": rng_state(device)}, path)
        else:
            save_checkpoint(state, path)

    last = os.path.splitext(args.out)[0] + ".last.pt"

    # Per-token losses aren't comparable across tokenizers (a BPE token covers several chars), so also report
    # bits per character: the cost of encoding the text, which is the same yardstick for any tokenizer.
    bits_per_char = lambda loss: loss / chars_per_token / math.log(2)

    if ckpt and "rng" in ckpt:  # last, so nothing above draws from the restored state before training does
        set_rng_state(ckpt["rng"], device)
    for step in range(start, steps):
        loss = train_step(model, fwd, opt, sched, autocast, lambda: get_batch(train_data, windows.next(batch)), accum)
        if step % 250 == 0 or step == steps - 1:
            val = val_loss()
            saved = val < best_val
            if saved:  # keep the best-generalising weights, not the last (most overfit) ones
                best_val = val
                save(args.out, step, val)
            save(last, step, val, resumable=True)  # always the latest state, so a run that dies resumes from here, not the last best
            print(step, "train", round(loss.item(), 3), "val", round(val, 3), "bpc", round(bits_per_char(val), 3), f"{time.time() - t0:.0f}s", f"-> saved {args.out}" if saved else "")
        elif step % 100 == 0:
            print(step, "train", round(loss.item(), 3))

    model.eval()  # turn dropout off for sampling
    out = model.generate(torch.tensor([tok.encode("\n")], device=device), 300)
    print(tok.decode(out[0].tolist()))

if __name__ == "__main__":
    main()
