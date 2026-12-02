# my-llm

A small GPT written from scratch in PyTorch, trained on Shakespeare and (as a trial) Wikipedia.
The model is the same recipe as Llama-style LLMs, at toy scale: RoPE positions, RMSNorm pre-norm,
SwiGLU feed-forward, causal attention via `scaled_dot_product_attention` with optional grouped-query attention, and
tied input/output embeddings. Runs on Apple Silicon (MPS), CUDA or CPU.

| File | What it does |
|---|---|
| `src/model.py` | The GPT: `Config`, attention, feed-forward, blocks, sampling |
| `src/tokenizer.py` | Character tokenizer and byte-level BPE (Hugging Face `tokenizers`) |
| `src/train.py` | Training loop: 90/10 train/val split, cached tokens, cosine LR, best-val checkpointing |
| `src/sample.py` | Generate text from a checkpoint |
| `src/serve.py`, `src/web/index.html` | Web page for sampling from checkpoints, with streamed output |
| `src/get_complete_works.py` | Builds `shakespeare_complete.txt` from Project Gutenberg #100 |
| `src/get_wikipedia.py` | Builds a text file of any % of English Wikipedia from `wikimedia/wikipedia`, up to all 41 shards |

`src/shakespeare.txt` (Tiny Shakespeare, 1.1MB) and `src/shakespeare_complete.txt` (complete works, 5.4MB)
are included; both are public domain.

## Usage

```sh
pip install -r requirements.txt
cd src
python train.py shakespeare.txt                                    # char model, 2,500 steps -> ckpt.pt
python train.py shakespeare_complete.txt --bpe 1024 --out bpe.pt   # byte-level BPE with a 1,024-token vocab
python sample.py bpe.pt --prompt "ROMEO:" --tokens 300
python serve.py                                                    # web UI at http://127.0.0.1:8000 for every *.pt in src/
python get_wikipedia.py 1                                          # -> wikipedia_1pct.txt (downloads a 420MB shard)
python train.py wikipedia_1pct.txt 7000 --bpe 32768 --dropout 0 --out wiki.pt
```

The first run on a text tokenizes it in 4M-character chunks and caches the result beside it:
`<name>.<tokenizer>.tokens.bin` holds the train then val token ids as raw uint16 (int32 for vocabs over 65,536), and
`<name>.<tokenizer>.tokens.json` holds the tokenizer and counts, e.g. `wikipedia_1pct.bpe32768.tokens.bin`. Later runs
with the same tokenizer memory-map the `.bin` instead of re-tokenizing: for 1% of Wikipedia that is 0.2s instead of
~22s, most of which is training the BPE. Editing the text rebuilds the cache; delete the files to force it.

Model flags: `--d-model`, `--layers`, `--heads`, `--kv-heads` (grouped-query attention: fewer key/value heads, each
shared by a group of query heads), `--seq-len` (context window, default 256), `--lr`, `--dropout`.
Data flags: `--val-frac` (held-out fraction, default 0.1; part of the cache key), `--seed` (window order).

Training visits the text as non-overlapping `--seq-len` windows, each once per pass in shuffled order, rather than at
random offsets, which would leave ~37% of the data unseen after a pass's worth of steps. Val loss is measured on the
same fixed windows every time. At each eval `<out>.last.pt` is saved with the latest weights and the position in the
data, alongside `<out>` for the best val loss; `--resume <out>.last.pt` continues exactly where a run stopped.
Speed flags: `--batch` (sequences per forward pass, default 32), `--accum` (forward passes per optimizer step, default 1),
`--bf16` and `--compile` (both on by default with CUDA, off otherwise; `--no-bf16` / `--no-compile` turn them off).

## Training on all of Wikipedia

All of English Wikipedia is ~28.7B chars, roughly 6.7B tokens with a 32K BPE, which suits a GPT-2-small-sized model
(110M params with this vocab) more than the default 23M one. `get_wikipedia.py` ends each article with an
`<|endoftext|>` token, so the model learns where articles end; `serve.py` stops generating when it produces one. Build
the text and token cache on a cheap CPU machine, then train on a GPU:

```sh
python get_wikipedia.py 100 --delete-shards       # -> wikipedia_100pct.txt (~29GB); downloads ~17GB of shards one by one
python train.py wikipedia_100pct.txt --bpe 32768 --bpe-chars 500000000 --val-frac 0.005 --tokenize-only  # ~13GB cache
python train.py wikipedia_100pct.txt 13000 --bpe 32768 --bpe-chars 500000000 --val-frac 0.005 --dropout 0 \
    --d-model 768 --layers 12 --heads 12 --kv-heads 4 --seq-len 1024 --lr 6e-4 --batch 16 --accum 32 --out wiki_full.pt
```

- `--bpe-chars` trains the tokenizer on only the first 500M chars; the merges are settled long before 29GB, and
  training on all of it is slow and needs RAM for every distinct word. Pass the same `--bpe-chars` and `--val-frac`
  on every run, since both are part of the cache key.
- `--seq-len 1024 --batch 16 --accum 32` gives 524K tokens per step, so 13,000 steps is about one pass. The run
  prints tokens per step and passes over the data at startup. If the GPU runs out of memory, halve `--batch` and
  double `--accum`; the result is the same.
- `--val-frac 0.005` holds out ~33M tokens, plenty for evaluation, instead of the default 10% (~670M).
- `--kv-heads 4` shares each key/value head among 3 query heads: ~9.4M fewer of the 110M params, and a 3x smaller
  KV cache when generating.
- Keep the text, token cache and checkpoints on a network volume, so they outlive the pod. If the pod dies, resume
  with `--resume wiki_full.last.pt` and the same flags.

## Web UI

`python serve.py` (from `src/`) serves a page for sampling from trained checkpoints at http://127.0.0.1:8000. It uses
only the standard library on top of torch. Pick a checkpoint (its tokenizer, size, step and val loss are shown), type
a prompt, set tokens, temperature and top-k, and the text streams in as it is generated; Stop cancels mid-run.

```sh
python serve.py                         # every *.pt in src/
python serve.py bpe.pt wiki.pt --port 9000
```

- One generation runs at a time and one checkpoint is kept loaded; switching reloads it from disk.
- Generation uses a KV cache: the prompt runs once, then each new token reads the earlier tokens' keys and values
  instead of recomputing them. On an M5 that is ~3x faster for the current 23M models (186 -> 523 tokens/s) and ~8x
  for a 110M, 1024-context one (22 -> 175). When the cache holds a full context window it is rebuilt from the last
  3/4 of it; until then output is identical to the uncached path (`generate(..., use_cache=False)`).
- A char model drops prompt characters it never saw in training instead of failing.
- It binds to localhost. `--host 0.0.0.0` exposes it to your network with no authentication.

## Results

These were measured before the shuffled-window sampler, the fixed val set, the scaled residual init and the
no-decay norm gains. In a 300-step check on Tiny Shakespeare (char, defaults) those changes took val loss from
1.868 to 1.733 at the same speed.

Defaults (d_model 384, 6 layers, 6 heads, ~10.6M params plus embeddings, dropout 0.2, 2,500 steps of
32 x 256 tokens). Bits per character is the comparable number across tokenizers.

| Data | Tokenizer | Val bits/char |
|---|---|---|
| Tiny Shakespeare | char | 2.064 |
| Tiny Shakespeare | BPE 1,024 | 2.129 |
| Complete works | char | 1.937 |
| Complete works | BPE 1,024 | **1.853** |
| 1% Wikipedia (stopped at step 750 of 7,000) | BPE 32,768, dropout 0 | 1.869 |

Without dropout the Tiny Shakespeare model memorises: train loss falls to 0.09 while val loss rises to 4.0.
A 57M-parameter model (d768, 8 layers) on the complete works overfit after ~1,500 steps (best 1.901 bits/char).
The Wikipedia trial was run when the whole corpus was held in memory, which needed more than 16GB of RAM. Now that it
is streamed and cached, a 30-step run from the cache peaks at 8.0GB on MPS (0.65GB resident), mostly the 32K-vocab
logits: 32 x 256 x 32,768 floats is 1GB per batch, before gradients.

## License

MIT; see [LICENSE](LICENSE). The Shakespeare texts are public domain.
