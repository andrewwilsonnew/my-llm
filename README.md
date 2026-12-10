# my-llm

[![tests](https://github.com/andrewwilsonnew/my-llm/workflows/tests/badge.svg)](https://github.com/andrewwilsonnew/my-llm/actions/workflows/tests.yml)
[![coverage](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/andrewwilsonnew/my-llm/badges/coverage.json)](https://github.com/andrewwilsonnew/my-llm/actions/workflows/tests.yml)
[![lines of code](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/andrewwilsonnew/my-llm/badges/loc.json)](src)
[![duplication](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/andrewwilsonnew/my-llm/badges/duplication.json)](.jscpd.json)
[![ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)
[![models](https://img.shields.io/github/v/release/andrewwilsonnew/my-llm?label=models)](https://github.com/andrewwilsonnew/my-llm/releases)
[![license](https://img.shields.io/github/license/andrewwilsonnew/my-llm)](LICENSE)
[![python](https://img.shields.io/badge/python-3.15-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![pytorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)

> [!NOTE]
> **Q:** What is the meaning of life?
>
> **A:** The meaning of life can be divided into several pieces. The first piece, which states that life is essential
> for personal and professional growth, is the concept of nature. It describes how certain things or experiences are
> happening, like a happy, happy, and well-being. Then, it proposes a relationship between the physical world and
> human experiences, resulting in a sense of purpose. Finally, the idea of making time for activities that bring you
> joy and relaxation is another powerful aspect of life.
>
> *Output from the ~$50 training.*

A GPT written from scratch in PyTorch: a 100M-parameter model pretrained on English Wikipedia, fine-tuned for chat,
taught to call tools (a calculator, a Wikipedia lookup over the Model Context Protocol, and Python run in a locked-down
Docker sandbox), and to answer from your own documents through retrieval (RAG, with Chroma). It follows the recipe of
Llama-style LLMs: RoPE positions, RMSNorm pre-norm, SwiGLU feed-forward, causal attention via
`scaled_dot_product_attention` with grouped-query attention, and tied input/output embeddings. It trains and runs on
Apple Silicon (MPS), CUDA or CPU; the larger runs used rented GPUs (Runpod, scripts in `pod/`), and the trained models
are on the [releases](https://github.com/andrewwilsonnew/my-llm/releases). A web page (`serve.py`) chats with them and
shows each tool call. It began with Shakespeare, and those first models are here too.

| File | What it does |
|---|---|
| `src/model.py` | The GPT: `Config`, attention, feed-forward, blocks, sampling |
| `src/wikiclean.py` | Strips Wikipedia back matter (empty reference headings, category tags) from articles |
| `tests/` | pytest suite: tiny random models, no downloads; ~10s |
| `src/common.py` | Shared helpers: device, checkpoint loading, AdamW + LR schedule, bf16/compile, a training step, safe saves and downloads |
| `src/tokenizer.py` | Character tokenizer and byte-level BPE (Hugging Face `tokenizers`) |
| `src/train.py` | Training loop: 90/10 train/val split, cached tokens, cosine LR, best-val checkpointing |
| `src/sample.py` | Generate text from a checkpoint |
| `src/serve.py`, `src/web/index.html` | Web page for sampling from checkpoints, and chatting with fine-tuned ones |
| `src/finetune.py`, `src/chat.py` | Chat fine-tuning (SFT) of a base checkpoint, and the chat template |
| `src/tools/`, `src/get_calc_data.py`, `src/get_wiki_data.py`, `src/get_python_data.py` | Tools a chat model can call (a calculator, Wikipedia lookup, a Python sandbox), and the conversations that teach it to |
| `src/rag/`, `src/get_rag_index.py`, `src/get_rag_data.py` | Retrieval (RAG): embeddings, the reranker, the Chroma store, indexing your documents, and the SQuAD conversations that teach reading |
| `src/mcp_tools/`, `src/get_wiki_index.py` | Model Context Protocol (official SDK): the bridge that gives a chat model a server's tools, the Wikipedia server, and the index it looks up |
| `src/get_chat_data.py` | Builds chat training data from `HuggingFaceTB/smol-smoltalk` |
| `src/get_complete_works.py` | Builds `shakespeare_complete.txt` from Project Gutenberg #100 |
| `src/get_wikipedia.py` | Builds a text file of any % of English Wikipedia from `wikimedia/wikipedia`, up to all 41 shards |
| `src/get_models.py` | Downloads trained models from the GitHub releases, checking each file's SHA-256 |
| `src/export.py` | Converts older `.pt` checkpoints to `.safetensors` |
| `src/evaluate.py` | Loss by position on held-out Wikipedia articles, chat-answer scoring, and each tool and skill: arithmetic, Wikipedia lookups, Python, retrieval, and reading from passages: the tables below |

`data/shakespeare.txt` (Tiny Shakespeare, 1.1MB) and `data/shakespeare_complete.txt` (complete works, 5.4MB)
are included; both are public domain. Everything the scripts download, cache and train goes in `data/` too
(gitignored apart from those two texts), whatever directory they are run from: checkpoints default to `data/`,
`serve.py` lists the models in `data/` (not the resumable `.last.pt` files), and the download scripts write there. A token cache goes beside its text. `get_wikipedia.py` and
`get_chat_data.py` download the Hugging Face dataset revisions the results below used, so a rerun gets the same data.

## Trained models

The full-Wikipedia base model and its chat fine-tune (see Results) are on GitHub releases, ~400MB each:
[models-v2](https://github.com/andrewwilsonnew/my-llm/releases/tag/models-v2) with a 2,048-token context
(`wiki_long`, `chat_long`), and [models-v1](https://github.com/andrewwilsonnew/my-llm/releases/tag/models-v1) with the
original 1,024 (`wiki_full`, `chat`) and the small Shakespeare models. [models-v3](https://github.com/andrewwilsonnew/my-llm/releases/tag/models-v3)
has `chat_wiki`, `chat_long` fine-tuned to call the calculator and look things up in Wikipedia (see Wikipedia and MCP),
[models-v4](https://github.com/andrewwilsonnew/my-llm/releases/tag/models-v4) `chat_python`, which also runs Python in a
sandbox (see Python sandbox), and [models-v5](https://github.com/andrewwilsonnew/my-llm/releases/tag/models-v5) `chat_rag`,
which answers from retrieved passages (see Retrieval).

```sh
python src/get_models.py      # -> data/wiki_long.safetensors, data/chat_long.safetensors (models-v2)
python src/get_models.py wiki_full chat shakespeare_complete_bpe1024   # or any others, by name
python src/serve.py           # chat with chat_long.safetensors, or complete text with wiki_long.safetensors
python src/get_models.py chat_wiki && python src/get_wiki_index.py   # the tool-calling model, and its Wikipedia index
python src/serve.py data/chat_wiki.safetensors --mcp "python src/mcp_tools/wikipedia_server.py"
python src/get_models.py chat_python   # and Python, in Docker:
python src/serve.py data/chat_python.safetensors --mcp "python src/mcp_tools/wikipedia_server.py" --allow-python
python src/get_models.py chat_rag      # and your own documents, from a Chroma collection (see Retrieval):
python src/serve.py data/chat_rag.safetensors --rag notes
```

They are `.safetensors` files: the weights as plain tensors, with the config, tokenizer and training stats as JSON in
the header, so loading one runs no code (a `.pt` checkpoint is a pickle). Every script that reads a checkpoint takes
either format, and `train.py` and `finetune.py` write their models this way; `python src/export.py data/<name>.pt`
converts an older one. `get_models.py` checks each file against the SHA-256 GitHub records for it, and fetches again
a local copy that doesn't match. They hold no optimizer state, so they sample, serve and fine-tune but don't resume.
The base model was trained on English Wikipedia text (CC BY-SA 4.0), the chat models also on smol-smoltalk
(Apache 2.0).

## Usage

```sh
uv sync && source .venv/bin/activate   # Python 3.15 and the locked dependencies (uv.lock), including pytest
python src/train.py data/shakespeare.txt                           # char model, 2,500 steps -> data/ckpt.safetensors
python src/train.py data/shakespeare_complete.txt --bpe 1024 --out data/bpe.safetensors   # byte-level BPE, 1,024 tokens
python src/sample.py data/bpe.safetensors --prompt "ROMEO:" --tokens 300
python src/serve.py                                               # web UI at http://127.0.0.1:8000 for data/'s models
python src/get_wikipedia.py 1                                     # -> data/wikipedia_1pct.txt (downloads a 420MB shard)
python src/train.py data/wikipedia_1pct.txt 7000 --bpe 32768 --dropout 0 --out data/wiki.safetensors
```

The first run on a text tokenizes it in 4M-character chunks and caches the result beside it:
`<name>.<tokenizer>.tokens.bin` holds the train then val token ids as raw uint16 (int32 for vocabs over 65,536), and
`<name>.<tokenizer>.tokens.json` holds the tokenizer and counts, e.g. `wikipedia_1pct.bpe32768.tokens.bin`. Later runs
with the same tokenizer memory-map the `.bin` instead of re-tokenizing: for 1% of Wikipedia that is 0.2s instead of
~22s, most of which is training the BPE. Editing the text rebuilds the cache; delete the files to force it.

Model flags: `--d-model`, `--layers`, `--heads`, `--kv-heads` (grouped-query attention: fewer key/value heads, each
shared by a group of query heads), `--seq-len` (context window, default 256), `--lr`, `--dropout`.
Data flags: `--val-frac` (held-out fraction, default 0.1; part of the cache key), `--seed` (initial weights,
dropout and window order: the same command gives the same run).

Training visits the text as non-overlapping `--seq-len` windows, each once per pass in shuffled order, rather than at
random offsets, which would leave ~37% of the data unseen after a pass's worth of steps. Val loss is measured on the
same fixed windows every time. At each eval `<out>.last.pt` is saved with the latest weights and the position in the
data, alongside `<out>` for the best val loss; `--resume <out>.last.pt` continues exactly where a run stopped.
Only `.last.pt` (a torch file) holds the optimizer, schedule and random-number state (twice the weights' size), so a
resumed run draws the same dropout masks as an uninterrupted one. `<out>` has just what sampling, serving and
fine-tuning need, a third the size, and is written as `.safetensors` (or as a torch file, if its name ends `.pt`).
`--init-from <model>` starts a new run from a finished model's weights and tokenizer (a fresh optimizer and schedule),
for example at a longer `--seq-len`; see "A longer context" under Results.
Speed flags: `--batch` (sequences per forward pass, default 32), `--accum` (forward passes per optimizer step, default 1),
`--bf16` and `--compile` (both on by default with CUDA, off otherwise; `--no-bf16` / `--no-compile` turn them off).

## Training on all of Wikipedia

All of English Wikipedia is ~28.7B chars, roughly 6.7B tokens with a 32K BPE, which suits a GPT-2-small-sized model
(110M params with this vocab) more than the default 23M one. `get_wikipedia.py` ends each article with an
`<|endoftext|>` token, so the model learns where articles end; `serve.py` stops generating when it produces one.
It also strips each article's back matter: the source dataset removes citations and reference lists but keeps the
empty headings around them ("References", "External links"), external-link titles and category tags ("1923 births",
"Living people"). Over 90% of articles end that way, ~5% of the text; left in, the model learns to write that block
before every end-of-article. Ambiguous sections ("Bibliography", "Literature") and list-only articles are kept.
Build the text and token cache on a cheap CPU machine, then train on a GPU. On a Linux GPU machine (a Runpod pod),
`pod/setup.sh` installs uv and the dependencies with `uv sync --no-sources`: `uv.lock` pins Linux to CPU-only torch
for CI, and this resolves the CUDA build from PyPI instead (it rewrites `uv.lock` there; don't commit that). Then run
scripts with `uv run --no-sync python ...`, since plain `uv run` re-syncs to the lock and swaps CPU torch back in.
`pod/` also holds `watchdog.sh`, which stops the pod when the job is done or a time limit passes, and a script per
run (`longctx.sh`); `.claude/skills/pod-training` is the procedure Claude Code follows to rent, run and delete one.

```sh
python src/get_wikipedia.py 100 --delete-shards   # -> data/wikipedia_100pct.txt (~29GB); ~17GB of shards one by one
python src/train.py data/wikipedia_100pct.txt --bpe 32768 --bpe-chars 500000000 --val-frac 0.005 --tokenize-only
python src/train.py data/wikipedia_100pct.txt 13000 --bpe 32768 --bpe-chars 500000000 --val-frac 0.005 --dropout 0 \
    --d-model 768 --layers 12 --heads 12 --kv-heads 4 --seq-len 1024 --lr 6e-4 --batch 16 --accum 32 \
    --out data/wiki_full.safetensors
```

- `--bpe-chars` trains the tokenizer on a 500M-char sample, taken as 4M-char pieces spread evenly through the file;
  the merges are settled long before 29GB, and training on all of it is slow and needs RAM for every distinct word.
  The file is in article-ID order, so its first 500M chars would be the oldest, broadest articles: on the 1% file a
  spread sample compressed held-out articles ~1% better (3.60 vs 3.56 chars/token). Pass the same `--bpe-chars` and
  `--val-frac` on every run, since both are part of the cache key.
- `--seq-len 1024 --batch 16 --accum 32` gives 524K tokens per step, so 13,000 steps is about one pass. The run
  prints tokens per step and passes over the data at startup. If the GPU runs out of memory, halve `--batch` and
  double `--accum`; the result is the same.
- `--val-frac 0.005` holds out ~33M tokens, plenty for evaluation, instead of the default 10% (~670M). In a text of
  `<|endoftext|>`-delimited documents, it holds out every 200th document rather than the end of the file, so val is a
  sample of the whole corpus, not its newest articles. Other texts (Shakespeare) still hold out the tail.
- `--kv-heads 4` shares each key/value head among 3 query heads: ~9.4M fewer of the 110M params, and a 3x smaller
  KV cache when generating.
- Keep the text, token cache and checkpoints on a network volume, so they outlive the pod: make `data/` a symlink
  to a folder on the volume. If the pod dies, resume with `--resume data/wiki_full.last.pt` and the same flags.

## Chat fine-tuning

A base model continues text; it doesn't answer. `finetune.py` turns a BPE checkpoint into a chat model by training on
conversations, with the loss only on the assistant's replies, so it learns the turn-taking format, to answer rather
than carry on the user's text, and to end its reply. It changes how the model talks, not what it knows: a small
model's facts stay as unreliable as they were.

```sh
python src/get_chat_data.py                 # -> data/chat_train.jsonl (~460K conversations), data/chat_val.jsonl; ~970MB
python src/finetune.py data/wiki_full.safetensors    # -> data/chat.safetensors
python src/serve.py data/chat.safetensors            # the page shows a chat view for chat checkpoints
```

- The template adds `<|system|>`, `<|user|>` and `<|assistant|>` as special tokens (and `<|endoftext|>` if the base
  tokenizer predates it), growing the tied embedding by those rows, so any BPE checkpoint can be fine-tuned. Each
  message is `<role>\n<content>`; an assistant reply ends with `<|endoftext|>`, where generation stops.
- Conversations longer than the context window are cut at a turn boundary, keeping whole turns up to the last reply
  that fits. With a 256-token context most smol-smoltalk conversations don't fit (median ~900 tokens), so fine-tune a
  `--seq-len 1024` model.
- Defaults: 1 epoch, LR 1e-4 (a tenth of pretraining's), batch 16, val on 1,000 held-out conversations, best-val
  checkpoint kept. `--max-convs N` runs a quick trial; `--batch`, `--accum`, `--bf16` and `--compile` work as in
  `train.py`. Any JSONL of `{"messages": [{"role", "content"}, ...]}` lines works as `--data` / `--val`.
- Only positions with a target go through the output layer (`sparse_targets`), which roughly halves memory with a 32K
  vocab, since most positions in chat data are prompt or padding.

A trial on this Mac: the 23M 1%-Wikipedia model, fine-tuned for 2 epochs on 6,450 conversations that fit 256 tokens,
went from 5.94 to 4.43 val loss on assistant replies in 4 minutes. It learned the format (replies open "Hello!" or
"Here's…" and end on their own) but not much sense, as expected from that base.

## Calculator

A 100M model can't do arithmetic: asked for 347 x 29 it writes a plausible number. `chat_calc` calls a calculator
instead, and `serve.py` runs the call and gives it the result.

```sh
python src/get_chat_data.py 1          # -> data/chat_train.jsonl, data/chat_val.jsonl (one train shard is enough)
python src/get_calc_data.py            # -> data/calc_train.jsonl, data/calc_val.jsonl
python src/finetune.py data/chat_long.safetensors --data data/calc_train.jsonl --val data/calc_val.jsonl \
    --out data/chat_calc.safetensors --batch 8 --accum 2 --bf16 --eval-every 200
python src/serve.py data/chat_calc.safetensors
```

`pod/calc.sh` does all of this, and the evaluations below, on a Runpod GPU.

- **The call.** The template gains a `<|tool_call|>` token and a `<|tool|>` role. An assistant message can end with
  `<|tool_call|>calculator(347 * 29)` and a newline instead of `<|endoftext|>`; `serve.py` stops the model there, runs
  the call, adds the result as a `<|tool|>` message and lets the model write a new assistant message that uses it.
  In training the call is learned like the rest of the reply, and the result is context only, as user text is.
  The page shows each call and its result in brackets, e.g. `[calculator(347 * 29) = 10063]`.
- **The calculator** (`tools/calculator.py`) parses the expression and evaluates numbers, `+ - * / // % **`, brackets,
  `sqrt(x)` and `round(x, places)` only: never Python's `eval`, since the text comes from the model. It refuses numbers over 10^100 (so
  `9 ** 9 ** 9` can't hang the server) and answers errors in words for the model to read. A reply makes at most 5
  calls.
- **The data** (`get_calc_data.py`): 8,000 generated conversations from 11 templates (sums, brackets, percentages,
  powers and square roots, shopping, bill splitting, change, distance, averages, areas, and a follow-up question on
  the last answer), each a question with random numbers, the call, the calculator's result and a reply using it;
  mixed with 2,000 smoltalk conversations, so the model keeps chatting as before. Only short ones (up to 2,000
  characters, ~500 tokens) and none that ask for arithmetic, so it never sees sums done without the calculator. They
  are still most of the 1.08M tokens: a calculator conversation is ~65 tokens. An equal mix of any length was ~7M
  tokens, over an hour on this Mac, and its longest conversations ran out of GPU memory at batch 8.

`pod/calc.sh` on a Runpod RTX 4090 ($0.89/h, Secure Cloud) took 12 minutes and about $0.18, of which the fine-tune
was 93 seconds (625 steps of 16 conversations; val 3.004 -> **0.393**). On 20 new questions of each kind from the
same templates, greedy (`python src/evaluate.py calc data/chat_long.safetensors data/chat_calc.safetensors`):

| Kind | `chat_long` | `chat_calc` | | Kind | `chat_long` | `chat_calc` |
|---|---|---|---|---|---|---|
| plain | 0 | 18 | | split_bill | 0 | 20 |
| bracketed | 0 | 18 | | change | 0 | 20 |
| percent | 0 | 17 | | distance | 1 | 20 |
| power | 0 | 19 | | average | 0 | 20 |
| shopping | 0 | 20 | | area | 0 | 19 |
| **all** | **1 of 200** | **191 of 200** | | | | |

`chat_calc` called the calculator for all 200. A first run, whose replies rounded sums of money to pennies and added
thousands commas themselves, scored 175: the call was right every time, but rewriting the result's digits went wrong
(15.8225 became £15.83, 1146.6 became £1,1146.60), with 8 of 20 bill splits right. Rounding in the call instead, so
every reply copies its result, took shopping from 15 to 20 and bill splitting from 8 to 20. The questions follow the
training templates, so this shows the mechanism works, not how it handles other phrasings.

Chat, as in the long-context table below (`evaluate.py chat`, one model at a time since `chat_calc` has two more
tokens), loss on the correct answer:

| Asked | `chat_long` | first run | `chat_calc` |
|---|---|---|---|
| recall after 0 turns | 1.675 | 1.356 | 2.217 |
| recall after 12 turns | 2.095 | 1.733 | 2.108 |
| river after 0 turns | 0.445 | 1.104 | 1.027 |
| river after 12 turns | 0.697 | 0.529 | 0.550 |

The two fine-tunes differ only in three templates' money replies, yet moved recall from better than `chat_long`'s to
worse: these are losses on one wording of each answer, too noisy to measure the drift. Both runs are worse on the
river asked at once.

## Wikipedia and MCP

A 100M model recalls few facts, but it can copy from a passage in front of it. The `wikipedia` tool looks a question
up in a local index of Wikipedia, served over the Model Context Protocol (MCP), so `serve.py` can offer any MCP
server's tools the same way.

```sh
python src/get_wiki_index.py            # -> data/wikipedia.db: one shard, 143,932 articles, 807MB, 26s on this Mac
python src/get_wiki_data.py             # -> data/wiki_train.jsonl, data/wiki_val.jsonl (after get_chat_data.py)
python src/finetune.py data/chat_long.safetensors --data data/wiki_train.jsonl --val data/wiki_val.jsonl \
    --out data/chat_wiki.safetensors --batch 16 --eval-every 200
python src/serve.py data/chat_wiki.safetensors --mcp "python src/mcp_tools/wikipedia_server.py"
python src/evaluate.py wiki data/chat_long.safetensors data/chat_wiki.safetensors
```

`pod/wiki.sh` does all of this, and the calculator evaluation, on a Runpod GPU.

- **The lookup** (`tools/wikipedia.py`) is SQLite's FTS5 full-text index (in the standard library) over every prose
  paragraph of the articles in the first `wikimedia/wikipedia` shard, the one `wikipedia_1pct.txt` was cut from. A
  query that is an article's title (any case) gets the article's opening paragraphs; anything else gets the paragraph
  that best matches its words (BM25, title matches weighted 10x). A result is at most 1,000 characters (~250
  tokens), since it shares the 2,048-token context. One shard is ~2.4% of the articles (Alan Turing and Albedo are in
  it, Paris isn't). `--shards 41` indexes all of them, after an 11GB download: 5,879,726 articles, 22.4GB, 31 minutes
  on this Mac in under 1GB of memory. Even then many of the best-known articles are missing, because the dataset
  itself lacks them: of 35 famous titles tried, only 9 are there (Albert Einstein and France are; Paris, London,
  Japan, the Moon, DNA and Shakespeare aren't, and their opening sentences appear nowhere in the 6.4M articles). The
  pretraining text, cut from the same dataset, lacks them too.
- **MCP** (`src/mcp_tools/`), with the official SDK (`mcp` 2.x). `mcp_tools/wikipedia_server.py` serves the lookup
  over stdio, or over Streamable HTTP with `--http PORT`. `serve.py --mcp SERVER` (repeatable) offers a server's
  tools to the model: a command it starts, or a URL. `--mcp-tools a,b` keeps only some, since a model knows only the
  tools it was fine-tuned on. The SDK is async and `serve.py`'s requests run on threads, so `mcp_tools/client.py`
  keeps each session open on an event loop in a background thread. A call's one argument goes to the tool's first
  required parameter, or is the arguments if it is a JSON object, and a result is cut to 1,200 characters.
- **The data** (`get_wiki_data.py`): 8,000 conversations, each asking about an article in one of 9 phrasings, calling
  `wikipedia( title)`, getting the tool's real result and replying with the article's first sentence or two, copied
  from it; mixed with 4,000 calculator conversations (so the fine-tune keeps that), 6,000 short smoltalk ones that
  don't open with a factual question, and all ~100 short creative requests in smoltalk ("Write a story about..."),
  twice: requests a tool doesn't help with, answered directly.
- **The space in `wikipedia( title)`** matters: the title follows a space in the question ("about Albedo"), and a
  word's tokens after a space differ from its tokens after a bracket (" albedo" is one token, "(albedo" is "(", "al",
  "bedo"). Without it the model must re-spell the title's first word as it copies it, which is where the first run
  went wrong in all 28 of its 28 wrong lookups ("Iris Yamashita" became "Eris Yamashita", "Örebro" "Olebro").
  Validation's articles (a twentieth, by a hash of the title) are never trained on, and `evaluate.py wiki` asks
  about those: did the reply look something up, look up that article, and quote its opening.

`pod/wiki.sh` on a Runpod RTX 4090 ($0.89/h, Secure Cloud) took 23 minutes and about $0.34, of which the fine-tune
was 106 seconds (1,137 steps of 16 conversations; val 2.046 -> 0.714, on a validation set that is now mostly
smoltalk, so not comparable with the first run's). Greedy (`python src/evaluate.py wiki data/chat_long.safetensors
data/chat_wiki.safetensors`), on 200 questions about held-out articles, and the replies that called a tool on 100
ordinary held-out smoltalk requests and on 40 short creative ones ("Write a haiku about autumn."):

| | looked something up | looked up that article | quoted its opening | tool, ordinary | tool, creative |
|---|---|---|---|---|---|
| `chat_long` | 0 | 0 | 0 | 0 | 0 |
| first run | 199 | 172 | 153 | 3 | 27 |
| `chat_wiki` | 198 | **194** | 155 | **0** | **7** |

Arithmetic, as in the Calculator section: **191 of 200**, the same as `chat_calc`, against the first run's 182.

The first run called `wikipedia(title)` with no space and mixed in 2,000 smoltalk conversations, any kind; it took
34 minutes and about $0.50. Asked freely, "Tell me about albedo." looked up "Energizing" and quoted a paragraph about
Schick razors (the tokens problem above: lowercase as such made no difference, 37 of 40 held-out titles right
lowercase against 39 as written), and "Write a haiku about autumn." looked up Autumn. The retrained model looks up
albedo and writes the haiku (badly). "Tell me about Paris." still quotes a cycling race: there is no Paris article.

## Retrieval (RAG)

`serve.py --rag COLLECTION` answers from your own documents: before the model replies, it searches a Chroma
collection with the question and puts the nearest passages in front of the model. It is off unless `--rag` is given: without
it `serve.py` doesn't contact Chroma or load the embedder.

```sh
docker run -d --name my-llm-chroma --restart unless-stopped -p 127.0.0.1:8765:8000 \
    -v "$PWD/data/chroma:/data" -e ANONYMIZED_TELEMETRY=False chromadb/chroma
python src/get_rag_index.py ~/notes --collection notes     # every .txt and .md file under ~/notes
python src/serve.py data/chat_wiki.safetensors --rag notes
```

- **Chroma** stores the passages and finds the nearest ones; it runs as a server (Docker above, data in
  `data/chroma/`), and `serve.py` and `get_rag_index.py` use its thin client, `chromadb-client`. The full `chromadb`
  package can't be installed here: it needs `onnxruntime`, which has no build for Python 3.15. Telemetry is off in
  both the client and the container.
- **Embeddings** come from `BAAI/bge-small-en-v1.5` (33M parameters, downloaded from Hugging Face on first use) run
  with `transformers` on this machine's GPU, not by Chroma (`rag/embed.py`). `--embedder` picks another; the index
  and the server must use the same one.
- **Passages** are paragraphs packed up to 800 characters (`get_rag_index.py --size`). Re-indexing a file replaces
  its passages. Each question gets at most 3 (`--rag-k`), at most 1,500 characters in all.
- **A reranker** (`rag/rerank.py`, `cross-encoder/ms-marco-MiniLM-L6-v2`, 22M parameters) reads the question and each
  of the 20 nearest passages together and orders them; those it scores below 0 (`--rag-min-score`) are left out, so
  a question the documents don't cover gets none. `--rerank none` uses the embedding alone, keeping passages within
  cosine distance 0.34 (`--rag-distance`).
- **In the prompt**, a model fine-tuned for tools (`chat_wiki`) sees the passages as a search it made,
  `search( question)` and a tool result of "file: passage", the shape it learned to quote from; a model without
  tools gets them as a system message. The page shows them in brackets, like a tool call.

Retrieval, on 300 SQuAD validation questions over its 2,067 paragraphs (`python src/evaluate.py retrieval`):

| | answering paragraph first | in the top 3 | off-topic requests given passages (of 40) |
|---|---|---|---|
| embedding only | 194 | 239 | 0 |
| + MiniLM reranker | **238** | **261** | 0 |
| + `BAAI/bge-reranker-base` (278M) | 128 | 162 | 0 |

The reranker's cut-off of 0 loses 6 of the 261 (2%) and keeps out every off-topic request ("Write a haiku about
autumn."). The larger bge reranker doing worse than none is suspect (more likely how it is called than the model)
and wasn't looked into, since the small one wins.

**Answering from passages** (`get_rag_data.py`, `pod/rag.sh`): on this README as the documents, `chat_wiki` quoted
the start of a passage whatever was asked. `chat_rag` is `chat_long` fine-tuned on `get_wiki_data.py`'s mix plus
8,000 SQuAD questions, each with its paragraph among two from other articles (or, for 15%, only theirs) in serve.py's
format, replying with the paragraph's sentence that holds the answer, or that the passages don't say. On an A100
($2.19/h; no RTX 4090 was free) the run took 21 minutes and about $0.77, the fine-tune 129 seconds (26,190
conversations, 2.06M trained tokens, val 1.978 -> 0.696). On 300 held-out SQuAD questions (`evaluate.py rag`) and the
earlier evaluations, greedy:

| | holds the answer (of 237) | ...in a reply of <= 250 chars | wrongly "don't say" | right "don't say" (of 63) | mean reply |
|---|---|---|---|---|---|
| `chat_wiki` | 135 | 85 | 3 | 1 | 224 chars |
| `chat_rag` | 124 | **96** | 42 | **27** | 154 chars |

| | Wikipedia: that article | quoted | tool, ordinary | tool, creative | arithmetic |
|---|---|---|---|---|---|
| `chat_wiki` | 194 | 155 | 0 | 7 | 191 |
| `chat_rag` | 191 | 136 | 1 | 0 | 186 |

So the fine-tune is a trade: shorter replies that more often pick out the answer, and an honest "the passages don't
say" four times in ten where `chat_wiki` almost never says it, but also that reply on 18% of questions it could have
answered, and slightly less quoting and arithmetic. `chat_wiki` stays the default; `chat_rag` suits `--rag` over
documents, where not making an answer up matters more.

## Python sandbox

`serve.py --allow-python` offers a `python` tool: the model writes `python(code)` and gets back what the code
printed, or its error, so it can check its work. The code comes from a model, so it runs in a throwaway Docker
container (`tools/python.py`), never on this machine directly:

- no network (`--network none`); a read-only filesystem but for a 16MB `/tmp` it can't run programs from; the
  `nobody` user, with every capability dropped and no way to gain one;
- 256MB of memory and no swap, one CPU, 64 processes, and 10 seconds: a loop is killed inside the container, and the
  container from outside if it hangs before that. Output is cut to 1,000 characters.
- the official `python:3.13-alpine` image (74MB), pulled on first use; each run starts in about 0.2 seconds.

It is off by default, and needs Docker running. Tried against it: an endless loop (stopped at the limit), a 600MB
allocation and a fork bomb (both stopped), writing to `/etc` (refused), and opening a connection (no route). A call
is one line, so the model writes newlines in its code as `\n`; they are undone only if the code doesn't parse as
written.

**`chat_python`** calls it (`get_python_data.py`, `pod/python.sh`): `chat_long` fine-tuned on `get_wiki_data.py`'s mix
plus 8,000 questions a few lines of code answer exactly, of 15 kinds (the nth Fibonacci number, primes below n, is n
prime, factorials, digit sums, reversing or counting letters in a string, sorting, days between dates, the weekday of
a date, gcd, binary, Collatz steps, sums of squares), each with the code, what it printed and a reply copying it. A
tenth first forget to `print`, get "(no output)", and call again with it. On an RTX 4090 ($0.89/h) the fine-tune took
145 seconds (26,190 conversations, 2.07M trained tokens, val 2.361 -> 0.518); the run cost about $0.83, of which ~$0.35
was the pod idling after it finished while this laptop was closed. On 20 new questions of each kind, greedy
(`python src/evaluate.py python data/chat_wiki.safetensors data/chat_python.safetensors`):

| | ran code | without an error | right answer |
|---|---|---|---|
| `chat_wiki` | 0 | 0 | 43 (guesses, mostly vowel counts and gcds) |
| `chat_python` | **300** | **299** | **292** of 300 |

It kept the rest: Wikipedia, the right article 189 of 200 (`chat_wiki` 194) and tool calls on 1 of 100 ordinary and
0 of 40 creative requests (0 and 7); arithmetic 193 of 200 (191). The questions follow the training templates, and
asked otherwise it picks the nearest one: "How many letters are in 'antidisestablishmentarianism'?" ran the vowel
count and answered 11. It runs code it has seen the shape of; it hasn't learned to write new programs.

## Web UI

`python src/serve.py` serves a page for sampling from trained checkpoints at http://127.0.0.1:8000. It uses
only the standard library on top of torch. Pick a checkpoint (its tokenizer, size, step and val loss are shown), type
a prompt, set tokens, temperature and top-k (`--top-k` for `sample.py`), and the text streams in as it is generated; Stop cancels mid-run.
A chat checkpoint from `finetune.py` gets a Chat view (with an optional system prompt) as well as Complete.
Repeat penalty (default 1.1 on the page, `--repetition-penalty` for `sample.py`, 1.0 = off) makes tokens from the last
256 less likely, dividing a positive logit by it and multiplying a negative one. Small models loop easily: on the
Wikipedia base model 28% of generated 3-token sequences were repeats at 1.0, 2.9% at 1.1 and 0.6% at 1.2 (chat model:
15.4%, 2.5%, 1.1%), averaged over 3 prompts x 3 seeds. Much higher starts avoiding words an answer needs. A chat
reply penalises only its own tokens, not the prompt's: penalising those stopped the model copying from what a tool
returned. For `chat_wiki` at the page's sampling (temperature 0.8, top-k 50), on 40 open-ended requests, 40
Wikipedia questions and 40 sums:

| penalty | on | open-ended replies looping | Wikipedia openings quoted | sums right |
|---|---|---|---|---|
| 1.0 | | 7 | 28 | 34 |
| 1.1 | prompt and reply | 0 | 19 | 33 |
| 1.2 | prompt and reply | 0 | 8 | 32 |
| 1.3 | prompt and reply | 0 | 3 | 26 |
| **1.1** | **reply only** | **0** | **27** | **34** |
| 1.2 | reply only | 0 | 27 | 34 |
| 1.3 | reply only | 1 | 20 | 33 |

One sampled reply per question, so differences of one or two are noise.

```sh
python src/serve.py                                   # every *.pt in data/
python src/serve.py data/bpe.safetensors data/wiki.safetensors --port 9000
```

- One generation runs at a time and one checkpoint is kept loaded; switching reloads it from disk.
- Generation uses a KV cache: the prompt runs once, then each new token reads the earlier tokens' keys and values
  instead of recomputing them. On an M5 that is ~3x faster for the current 23M models (186 -> 523 tokens/s) and ~8x
  for a 110M, 1024-context one (22 -> 175). When the cache holds a full context window it is rebuilt from the last
  3/4 of it; until then output is identical to the uncached path (`generate(..., use_cache=False)`).
- A char model drops prompt characters it never saw in training instead of failing (so does `sample.py`).
- A chat longer than the context window loses its oldest turns whole, keeping the system prompt and room for the
  reply, rather than being cut off mid-message.
- A checkpoint that fails to load (a truncated download, a foreign file) shows the reason on the page.
- It binds to localhost and answers only requests addressed to localhost, with a JSON content type, so other web
  pages open in your browser can't use it. `--host 0.0.0.0` exposes it to your network with no authentication.
- `--log FILE` appends a line of JSON per generation: the time, the client (and a reverse proxy's
  `X-Forwarded-For`), the checkpoint, the question (a chat's last message) or prompt, the reply as the page showed
  it, each tool call with its exact result, the settings, and whether the reader pressed Stop. The file is created
  readable only by you. `tail -f FILE | jq` follows it.
- A link to the page shows a preview (WhatsApp, Slack, iMessage): a summary and `src/web/og.png`. Apps fetch the
  image themselves and most need its full address, so behind a reverse proxy pass `--public-url https://your.host`.
  The image is rendered from `src/web/og.html`: `"/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
  --headless --hide-scrollbars --force-device-scale-factor=1 --window-size=1200,630 --screenshot=src/web/og.png
  src/web/og.html`.

## IntelliJ IDEA / PyCharm

The project is set up as a Python module: `src/` is the sources root (so `from model import GPT` resolves), `tests/`
the test root with pytest as the runner, and `data/` (and any stray `*.pt`, parquet shards or token caches) is
excluded from indexing. Its interpreter is named `uv (my-llm)` and points at `.venv`; on a new machine, create
the venv (see Usage), then add it once in Settings > Project > Python Interpreter > Add Interpreter > Add Local
Interpreter > Select existing, `.venv/bin/python`. Shared run configurations in `.run/` (serve, sample, a quick
Shakespeare training run, the test suite) load `.env`, which holds only non-secret settings.

## Tests

```sh
python -m pytest        # from the repo root (or uv run pytest); pyproject.toml puts src/ on the path
python -m pytest --cov  # with line coverage, including serve.py running as a real server
ruff check src tests    # bug-finding lint rules (pyflakes, bugbear); CI runs it too
npx jscpd               # copy-paste detector (.jscpd.json): CI fails above 1% duplicated lines
```

GitHub Actions runs the suite on every push (`.github/workflows/tests.yml`: Python 3.15, CPU-only torch), with
coverage: a per-file table in the run's summary page and the HTML report as the `coverage-html` artifact.
The run fails below 99% (`fail_under` in `pyproject.toml`); the README badges show main's latest
figures, and lines of code (non-blank) for `src/` and `tests/`.

Each script keeps its work in `main(argv)` behind an `if __name__ == "__main__"` guard, so tests import it and call
`main()` with a command line instead of starting a new Python each time; `serve.py` alone runs as a real server.

The suite checks invariants whose bugs would give plausible but wrong results rather than errors, on tiny random
models and synthetic text, with no downloads or checkpoints:

- KV-cached generation matches the uncached path, including past a cache rebuild
- `sparse_targets` loss equals the full loss; grouped-query attention trains; pre-GQA checkpoints still load
- the repetition penalty's maths, and that 1.0 leaves output unchanged
- the chat template: what the loss mask trains on, cutting at reply boundaries, vocab growth keeping old weights tied
- the window sampler covers each window once per pass and resumes in order
- back-matter stripping keeps real content (bibliographies, list-only articles)
- `train.py` gives the same run for the same command (and seed), and a resumed run matches an uninterrupted one, keeps optimizer state out of the best checkpoint,
  explains texts too short to train or validate on, holds out every Nth document for val, resumes from `.last.pt` and from old-format checkpoints, and
  trains the BPE on pieces spread through the text (`--bpe-chars`), not its start
- `finetune.py` still writes its output when val never beats the base model; its batches cover every conversation
  once per pass with similar lengths together, and padding is never trained on
- `sample.py` prints the checkpoint's step and val loss, then the prompt and exactly `--tokens` more tokens
- the data scripts, on tiny parquet files with downloads faked: `get_wikipedia.py` stops at the requested share
  (and deletes shards it has read), `get_chat_data.py` writes the requested shards as UTF-8 JSONL, and
  `get_complete_works.py` strips Gutenberg's header and footer, makes the text ASCII and falls back to the mirror
- the web server: every endpoint over HTTP with tiny base and chat checkpoints, bad requests rejected, and its
  streaming stops at end-of-text or a new user turn and never sends half a multi-byte character, and a client leaving
  mid-stream doesn't block later requests
- `download()` retries, resumes with HTTP Range, finishes a complete `.part` on a 416, and gives up after its attempts

## Results

The table below was measured before the shuffled-window sampler, the fixed val set, the scaled residual init and the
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

The four Shakespeare models are on the [models-v1 release](https://github.com/andrewwilsonnew/my-llm/releases/tag/models-v1)
as `tiny_shakespeare_char`, `tiny_shakespeare_bpe1024`, `shakespeare_complete_char` and `shakespeare_complete_bpe1024`
(plus `tiny_shakespeare_char_nodropout`, the overfitting run below), e.g. `python src/get_models.py
shakespeare_complete_bpe1024`. They hold only the weights, so they sample and serve but can't be resumed. The 1%
Wikipedia checkpoint wasn't kept.

Without dropout the Tiny Shakespeare model memorises: train loss falls to 0.09 while val loss rises to 4.0.
A 57M-parameter model (d768, 8 layers) on the complete works overfit after ~1,500 steps (best 1.901 bits/char).
The Wikipedia trial was run when the whole corpus was held in memory, which needed more than 16GB of RAM. Now that it
is streamed and cached, a 30-step run from the cache peaks at 8.0GB on MPS (0.65GB resident), mostly the 32K-vocab
logits: 32 x 256 x 32,768 floats is 1GB per batch, before gradients.

### All of English Wikipedia, then chat fine-tuning (one H100)

Run on a Runpod H100 SXM ($4.39/h) with the commands in "Training on all of Wikipedia" (`--batch 32 --accum 16`, the
same 524K tokens per step) and "Chat fine-tuning".

| | |
|---|---|
| Data | all 41 shards: 6,407,814 articles, 18.4B chars after stripping back matter |
| Tokenizer | BPE 32,768, trained on a 500M-char sample spread through the file; 4.20 chars/token |
| Tokens | 4,346,961,939 train, every 200th article held out for val |
| Model | 100.7M params: d768, 12 layers, 12 heads with 4 key/value heads (GQA), 1,024-token context |
| Training | 8,292 steps of 524,288 tokens = one pass; bf16 + `torch.compile`; ~1.0 s/step, ~520K tokens/s |
| Time and cost | data prep 44 min (on the GPU pod; no CPU pod was free), training 2h17m; $13.34 in all |
| Val loss | 10.46 at step 0, 3.74 at 500, 2.96 at 3,500, **2.782** at the end: **0.955 bits/char** |
| Checkpoints kept | `wiki_full.safetensors` (the final weights, best val) and `chat.safetensors`, on the models-v1 release; the resumable `wiki_full.last.pt` (1.2GB, with optimizer state) was deleted, so training this model further means a new run |

Val loss was still falling slightly at the end, as the learning rate decayed. The model writes fluent, encyclopedic
text whose facts are often invented ("The Eiffel Tower is a long high tower on the western shore of the island of
Santiago, Chile"). It leaves double spaces where the dataset dropped numbers from unit-conversion templates. This
corpus was built before two `wikiclean.py` fixes: some articles still end in an empty table heading, and some lost
a closing sentence that mentioned "alumni" or "people from".

Chat fine-tuning on smol-smoltalk:

| | |
|---|---|
| Data | 451,118 conversations (9,223 dropped: first reply over 1,024 tokens), 220M assistant tokens trained on |
| Training | 7,049 steps (one epoch) of 32 x 2 conversations, LR 1e-4; 13.5 min, after ~20 min encoding on the CPU |
| Val loss (assistant replies) | 2.830 for the base model, **1.476** fine-tuned |

The chat model takes turns, answers in an assistant's voice ("The capital of France is Paris. Paris is a city known
for its historical landmarks...") and ends its replies, but its facts are no better than the base model's.
Encoding the conversations one message at a time in Python took longer than the training. `finetune.py` now encodes
them in batches across all cores, ~2.5x faster with identical output (measured since, not on this run).

On the M5 MacBook (16GB) the same model trains at ~2,500 tokens/s (bf16 on MPS): about 31 days for the pretraining
and ~1.5-2 days for the fine-tune, against 2h17m and 13.5 min on the H100.

### A longer context without retraining

The Wikipedia model was trained on 1,024-token windows. Loss by position on 48 long articles from shard 0 (seen in
training, so optimistic, but the comparison holds), with the window stretched to 2,048 three ways:

| Positions | 0-511 | 512-1,023 | 1,024-1,535 | 1,536-2,047 |
|---|---|---|---|---|
| Trained (1,024) | 2.806 | 2.910 | | |
| Positions simply continued | 2.806 | 2.910 | 3.751 | 5.798 |
| Position interpolation x2 | 3.229 | 3.394 | 3.477 | 3.469 |
| NTK-aware RoPE base x2 (`GPT.extend_context`) | 2.818 | 2.924 | 2.974 | 3.060 |

Continuing the positions breaks it; interpolation, untrained, hurts everywhere. Raising RoPE's base keeps the first
1,024 tokens almost unchanged and the rest coherent, but loss past 1,024 is higher than inside the window: the model
keeps working with the extra context rather than getting better from it. For chat it was worse than dropping old
turns: given a 12-turn history and "What is the longest river in Africa?", the chat model at 1,024 tokens (oldest
turns dropped) mostly answered the Nile, while at 2,048 it mostly answered wrongly or rambled. So the window is only
worth stretching with training at the new length: `train.py --init-from <model> --seq-len 2048` starts a run from a
model's weights and tokenizer with the scaled base, for it to learn to use the longer context. In shard 0, 44% of the
text lies beyond its article's first 1,024 tokens.

### A 2,048-token context, trained (one H100)

`pod/longctx.sh` on a Runpod H100 SXM ($4.39/h, Secure Cloud) took `wiki_full` to a 2,048-token window, then redid the
chat fine-tune at that length: `wiki_long` and `chat_long`, on the models-v2 release.

| | |
|---|---|
| Data | a quarter of Wikipedia (the first 17 shards): 2,553,523 articles, 1.70B tokens with `wiki_full`'s tokenizer |
| Training | `--init-from wiki_full --seq-len 2048`: RoPE base 20,452, 2,000 steps of 524,288 tokens (0.62 passes), LR 2e-4 |
| Val loss at 2,048 | 2.752 at step 0, 2.711 at 1,000, **2.683** at the end: 0.920 bits/char |
| Chat fine-tune | 456,253 conversations (4,088 dropped, against 9,223 at 1,024), 313M trained tokens; val 2.798 -> **1.441** |
| Time and cost | 1h25m: setup and data 14 min (5 lost to a `uv run` re-sync), tokenizing 11, training 36, chat 22; **$5.87** |

These comparisons need the models-v1 originals too (`python src/get_models.py wiki_full chat`) and the first
Wikipedia shard (`python src/get_wikipedia.py 1`). Loss by position on 77 held-out articles (every 200th, which neither model trained on) of at least 2,049 tokens
(`python src/evaluate.py positions data/wiki_full.safetensors data/wiki_long.safetensors --stretch`):

| Positions | 0-511 | 512-1,023 | 1,024-1,535 | 1,536-2,047 |
|---|---|---|---|---|
| `wiki_full` (1,024) | 2.803 | 2.913 | | |
| `wiki_full` stretched to 2,048, untrained | 2.813 | 2.923 | 2.867 | 2.975 |
| `wiki_long` | **2.781** | **2.888** | **2.830** | **2.830** |

It is better everywhere, partly from the extra billion tokens, and its loss on the last quarter is now below the
second quarter's: later text has become easier to predict, not harder. In chat, average loss on the correct answer
(lower is better), each model given the context `serve.py` would give it
(`python src/evaluate.py chat data/chat.safetensors data/chat_long.safetensors`, which also scores N = 4):

| Asked, after a system prompt and N filler turns | Context | `chat` (1,024) | `chat_long` (2,048) |
|---|---|---|---|
| "What is my name, and which city do I live in?" (told in turn 1), N = 0 | 63 | 1.733 | **1.675** |
| the same, N = 8 | 647 | 2.128 | **1.877** |
| the same, N = 12 | 944 | 3.123 (fact dropped to fit) | **2.095** |
| "What is the longest river in Africa?", N = 12 | 902 | 0.770 | **0.697** |

Once a conversation outgrows the old window the fact is gone; the new model still sees it. Sampled replies show how
far that is from using it well: in three samples each neither model said "Marguerite", and on the river question
`chat_long` answered the Nile in 2 of 6 samples against `chat`'s 5 of 6. At 100M parameters, the right answer is
more likely than before, not yet likely.

### Next

[docs/plan-1b.md](docs/plan-1b.md) is a costed plan for a 1B-parameter model on 36B tokens of FineWeb-Edu for about
£1,000, with GPT-2's tokenizer, the changes expected to get the most from that money, a maths and code data mix,
and tools for the model (a calculator, Wikipedia lookup, MCP, a Python runner).

## License

Apache 2.0; see [LICENSE](LICENSE). Anyone who redistributes this code or the trained models, changed or not, must
include the license and the [NOTICE](NOTICE) file crediting this project, and mark the files they changed. Versions
published before 2026-12-09 were MIT, and copies taken under MIT stay MIT.

The Shakespeare texts are public domain. The models are trained on Wikipedia (CC BY-SA 4.0) and smol-smoltalk
(Apache 2.0) text, whose own terms apply to that data.
