# Plan: a 1B-parameter model for £1,000

Written 2026-12-07. Status: proposed, nothing run yet.

## Goal

Train the largest model that £1,000 (about $1,270) of rented GPU time trains well, with this repo's code, and
fine-tune it for chat: about 10x the parameters of `wiki_long` on about 8x the data. Then publish it as `models-v3`
and run it on the laptop, where a model this size generates about 48 tokens/s in 6.5GB (measured on the M5 MacBook
Air with random weights of this shape).

## The model

| | `wiki_long` (today) | Planned |
|---|---|---|
| Parameters | 100.7M | **967M** |
| Width x layers | 768 x 12 | 1,792 x 26 |
| Heads (key/value heads) | 12 (4) | 28 (7), 64 dims each |
| Context | 2,048 | 2,048 |
| Vocabulary | 32,768 (own BPE) | 50,257 (GPT-2's) + 3 chat role tokens |
| Pretraining tokens | 4.3B + 1.05B | **36B** (37 per parameter) |

Why this size: one H100-hour did about 1.06e18 FLOPs of training in the long-context run (490K tokens/s on a 100M
model, at 6 x parameters x tokens). About $900 of pretraining at $4.39/h is 205 hours, 2.2e20 FLOPs. The
compute-optimal split of that (20 tokens per parameter) is 1.3B parameters on 27B tokens; this plan goes a little
smaller and longer, which costs the same, runs faster afterwards, and is the direction labs lean for models meant
to be used.

## The tokenizer: GPT-2's, not our own

Use GPT-2's byte-level BPE (50,257 tokens) as it stands, instead of training a tokenizer on the new data.

- **It is the standard for from-scratch models of this size** (nanoGPT, llm.c, most published small-model results),
  so losses are comparable token for token with published numbers and with GPT-2 itself: the four GPT-2 sizes
  (124M to 1.5B) can be scored on the same held-out text as a baseline.
- **FineWeb-Edu is measured in it.** Its sample sizes ("100BT" = 100 billion tokens) and its per-document
  `token_count` column are GPT-2 tokens, so the data budget is exact before anything is tokenized.
- **No code change to load it.** `BPETokenizer(Tokenizer.from_pretrained("gpt2"))` works with the existing wrapper:
  it is byte-level BPE like ours, and its end-of-text token is the same `<|endoftext|>` string (id 50256).
  `add_chat_tokens` adds the three role tokens as now.
- **It still fits the 2-byte token cache** (50,260 ids < 65,536), so 36B tokens are 72GB on disk, not 144GB.
- **It compresses as well as ours.** Measured on 20M characters of Wikipedia: ours 4.38 chars/token (and it was
  trained on Wikipedia), GPT-2's 4.43. On chat text with emoji and other scripts GPT-2's does better (1.88 against
  1.61); on Python code ours does better (2.78 against 2.49), GPT-2's known weakness with runs of spaces.

Rejected: GPT-4's `cl100k` (100K tokens) and Llama 3's (128K). At this width their embeddings would be 180M and
230M parameters, 17% and 21% of the model, against 90M (9%) for GPT-2's; their ids need a 4-byte cache; and the
Llama tokenizer carries Llama's licence. They earn their size in multilingual and code-heavy models far larger than
this one. A bigger vocabulary is the first thing to revisit if a later model is aimed at code.

## The data

- **Pretraining: FineWeb-Edu** (`HuggingFaceFW/fineweb-edu`, ODC-By), the educational slice of a cleaned web crawl.
  The `sample-100BT` subset is 97.3M documents, 286GB of parquet, 479GB of text. This run takes about 36% of it:
  **36B tokens**, about 103GB of parquet and 172GB of text, each document ending in `<|endoftext|>` like the
  Wikipedia text, so `train.py` holds out every Nth document for validation as it does now.
- Wikipedia alone (6.7B tokens) would be seen five times over at this size and memorised.
- **Chat fine-tune: smoltalk** (`HuggingFaceTB/smoltalk`, config `all`): 1.10M conversations, 2.1GB, the full set
  that smol-smoltalk was cut down from for small models. Licence to confirm on its card before publishing.
- Both pinned to a dataset revision, as the existing download scripts are.

## Budget

| Item | Cost |
|---|---|
| Pilot: the full pipeline at about 1/50 scale, to measure throughput and settle the learning rate | $30 |
| Data: download, tokenize (about 4 hours of CPU work), and a 300GB network volume for three weeks | $50 |
| **Pretraining: 36B tokens, about 200 H100-hours** | **$880** |
| Chat fine-tune on 1.1M conversations | $40 |
| Evaluation, the GPT-2 baselines, and contingency for one restart | $250 |
| **Total** | **$1,250 (about £985)** |

Prices are Runpod Secure Cloud H100 SXM at $4.39/h, the only H100 stock found on 2026-12-06. Community Cloud at
$2.69/h would cut pretraining to about $540 when it has stock.

## Steps

1. **Code** (no GPU; one PR, tested on tiny models as usual):
   - `get_fineweb.py`: download N billion tokens of `sample-100BT` by its `token_count` column, write the text.
   - `train.py --tokenizer gpt2` (a named standard tokenizer instead of training one), `--warmup` (the fixed 200
     steps is too short for a 69,000-step run) and `--eval-every` (an eval and a 12GB `.last.pt` save every 250
     steps is too often).
   - `get_chat_data.py`: the full smoltalk as an option.
   - The training recipe (below): the Muon optimizer as an option, and larger micro-batches.
   - `pod/onebillion.sh`, from `pod/longctx.sh`, with a network volume this time.
2. **Pilot** (about $30): 700M tokens, the planned model, a few hundred steps at two or three learning rates, with
   AdamW and with Muon. Go only if throughput is at least 45K tokens/s and loss falls smoothly; use Muon only if
   it is clearly ahead at equal tokens. Otherwise shrink the model or the token count to fit the budget before
   committing it.
3. **Data** (about $50): download and tokenize onto the volume.
4. **Pretrain** (about 8.5 days on one H100): 68,700 steps of 524,288 tokens, resumable from `.last.pt`, with the
   watchdog's limit set per day and renewed, so a stall costs hours, not days.
5. **Chat fine-tune** (about 2 hours), as `finetune.py` does now.
6. **Evaluate and publish**: `evaluate.py` on held-out FineWeb-Edu and the chat scoring, GPT-2's four sizes scored
   on the same tokens, then `models-v3` and the README results.

## Getting more from the same money

Four changes that cost programming time, not compute, ranked by expected gain. The gains are estimates from
published results and the scaling fit (loss falls about 0.08 for 2x the effective compute at this size, 0.13 for
3x), not measurements; the pilot and the evaluation replace them with numbers.

| | Change | Improves | Estimated gain | When |
|---|---|---|---|---|
| 1 | Retrieval and tools around the model: search over Wikipedia put in the prompt, a calculator | factual accuracy, arithmetic | factual questions about 2-3x more often right when the answer is in a retrieved passage; sums exact | its own project, in the Tools section below; works with `chat_long` today |
| 2 | Training recipe: Muon for the weight matrices, a tuned schedule, fuller use of the GPU | the model, on everything | 2-3x the effective compute: loss 0.08-0.13 lower, perhaps +3-6 points on HellaSwag | in this plan: step 1, tested in the pilot |
| 3 | Data mix: maths, code and instruction-style text added to pretraining, the best data last | skills FineWeb-Edu barely teaches | maths word problems from about 0-3% to perhaps 10-20%; little change in general loss | optional in this plan, detailed below: +$10 if it replaces web text, +$185 if added |
| 4 | Fine-tuning and decoding: chat data at the full context, sample several answers and keep the most consistent | chat reliability | a few points on instructions and facts, at 3-5x the compute per answer (free on the laptop) | after this run |

**The recipe (2), in this plan.** The long-context run used about 30% of the H100's peak throughput and 20GB of
its 80GB: larger micro-batches with less accumulation should reach 40-45%, about 1.4x the tokens per dollar. Muon
(orthogonalised updates for the 2-D weights, AdamW kept for embeddings and gains) is the main ingredient of the
nanoGPT speedruns and has been used at scale; reports put it at 1.3-2x AdamW's training efficiency. Both are
settled by the pilot at equal tokens, and either can be dropped without changing the rest of the plan. If they
deliver, the same $880 trains this model as though on 70-100B tokens.

**Retrieval and tools (1)** are the next section: they are a project of their own, after this run or alongside it.

**The data mix (3), in detail.** FineWeb-Edu is web pages about school and university subjects: plenty of prose
about maths and programming, little worked maths and almost no code. The mix replaces a fifth of it with text that
has them. Sizes were read from Hugging Face on 2026-12-07; token counts marked ~ are from the datasets' cards and
the SmolLM2 paper, to be re-counted with GPT-2's tokenizer when the download script is written.

| Source | What it is | Whole set | This run takes | Licence, access |
|---|---|---|---|---|
| FineWeb-Edu, `sample-100BT` | educational web pages | 97.3M documents, 286GB download, 100B tokens | **28.8B tokens (80%)**, 82GB | ODC-By, direct |
| FineMath, `finemath-4plus` | web pages with maths, the top quality tier: explanations, worked problems | 6.7M documents, 18GB download, 36GB of text, ~9.6B tokens | **2.9B (8%)**, 5.5GB | ODC-By, direct |
| Cosmopedia v2 (in `smollm-corpus`) | synthetic textbook chapters and explanations written by a larger model: instruction-style prose | 39.1M documents, 122GB download, 211GB of text, ~28B tokens | **2.2B (6%)**, 10GB | ODC-By, direct |
| Python-Edu (in `smollm-corpus`) | educational Python files from The Stack v2, quality-filtered | 7.7M files, ~4B tokens; the dataset is a 0.6GB list of file ids | **1.4B (4%)**, ~2.7M files | per-file licences (permissive), each file fetched from Software Heritage's public store |
| OpenMathInstruct-2 | 22M maths problems with step-by-step solutions, generated by Llama 3.1 405B | 12.6GB download, 26GB of text, ~6B tokens | **0.7B (2%)**, 1.5GB | CC-BY-4.0, direct |

The 80/20 split is close to what SmolLM2 used in its later training stages (roughly 10-20% maths and code, from
memory of the paper), where small models gained those skills without losing much general ability. Python only, because one language learned passably beats fifteen learned
badly at this size. OpenMathInstruct-2 is written as "Problem: ... Solution: ..." text here; the chat fine-tune
needs nothing added, since smoltalk already contains maths, code and function-calling conversations
(`metamathqa-50k`, `numina-cot-100k`, `self-oss-instruct`, `apigen-80k`).

All five are written into one text file, each document ending in `<|endoftext|>`, so `train.py`'s shuffled
windows mix them evenly through the run and its every-Nth-document split holds out some of each. SmolLM2 staged
its data (web first, more maths and code later); with one optimizer run and no restart, an even mix is the
version of that this code does without change.

Time and cost, two ways:

| | Tokens | Pretraining | Extra data work | Total against the base plan |
|---|---|---|---|---|
| **Replace** a fifth of FineWeb-Edu (recommended) | 36B | unchanged: 200 H100-hours, 8.5 days, $880 | +2 hours and about $10: 17GB more to download, 2.7M small files to fetch, 7B tokens that are slower to tokenize than prose | **+$10** |
| **Add** the 7.2B tokens on top | 43.2B | 240 H100-hours, 10 days, $1,055 | the same | **+$185**, taking the plan to about $1,435 (£1,130) |

What it buys and costs (estimates): maths word problems from about 0-3% right to perhaps 10-20%, with the
calculator tool of change 1 doing the arithmetic those solutions set up; short Python functions that sometimes
run, where a web-only model writes code-shaped text; and a model that has read far more step-by-step explanation.
Replacing rather than adding costs general ability a little: 20% fewer web tokens is about 0.03 higher loss on
held-out FineWeb-Edu by the scaling fit. `evaluate.py` should report held-out loss per source, so the trade is
measured, not assumed.

Code: about 250 lines and their tests. `get_fineweb.py` becomes `get_pretrain_data.py` with a token budget per
source, a parallel fetcher for the Python files, and the problem-and-solution formatting; `evaluate.py` gains the
per-source loss. The pilot runs on the same mix at 1/50 scale, which also times the file fetching.

Not planned: distilling from a larger model, whose teacher would have to read the same 36B tokens at more cost
than training the student, and architecture changes, whose gains are small beside the optimizer's and the data's.

## Tools: a calculator, Wikipedia, Python and MCP

Pieces 1 to 5 below (the tool-call format, the calculator, the Wikipedia lookup, an MCP client and the Python
runner, in Docker) now exist: see the
README's Calculator, Wikipedia and MCP, and Python sandbox sections. MCP uses the official SDK (`mcp` 2.x).
Tools are the change with the largest effect on how useful the model is, because they work round what a 1B model
is worst at (recalling facts, doing sums) instead of pushing against it. A model this size can't hold much of the world in its weights, but answering
from a passage in front of it is far easier, and `evaluate.py chat` already shows the 2,048-token model using
what is in its context.

Built in this order, each usable on its own:

| | Piece | What it is | Size | Gain (estimate) |
|---|---|---|---|---|
| 1 | Tool calls in the chat template | A format for the model to ask for a tool and read the result (two more special tokens beside the role markers), and fine-tuning conversations that show it: smoltalk's `apigen-80k` (80K function-calling conversations) plus generated calculator and lookup examples | ~150 lines and the data | none alone; everything below needs it |
| 2 | Calculator | A safe arithmetic evaluator (parsed, never Python's `eval`), and a loop in `serve.py` that pauses generation at a tool call, runs it and feeds the result back | ~100 lines | sums exact; with the maths data of change 3, word problems from 10-20% right to perhaps 30-40% |
| 3 | Wikipedia lookup | A local full-text index over the Wikipedia text already in `data/` (SQLite's FTS5: no new dependency), returning the best paragraph or two | ~150 lines | factual questions about 2-3x more often right when the answer is in the passage |
| 4 | MCP client | `serve.py` connects to Model Context Protocol servers, reads their tool lists and routes the model's calls. Wikipedia then comes either from our own small MCP server over the local index (offline) or an existing Wikipedia server (live) | ~250 lines, and the `mcp` package: `serve.py`'s first dependency beyond torch | any MCP tool, within the limit below |
| 5 | Python runner | Runs code the model wrote and returns the output or the error, so it can check and correct it | ~200 lines | code that runs more often; needs the Python data of change 3 to be worth having |

About 850 lines in all, with tests. It can be built and tested now against `chat_long`, which will use tools
unreliably at 100M parameters; the 1B model is where it should pay.

**The limit: 2,048 tokens.** Tool descriptions, the call, the result and the conversation all share the context.
So: a handful of tools with one-line descriptions (about 50 tokens each), results cut to about 300 tokens, and the
existing trimming of old turns extended to drop old tool results first. A general MCP client that loads every
tool a server offers would fill the window before the user spoke, and servers written for large models return
pages of text: the client takes an allow-list of tools and truncates what comes back.

**The risk: running model-written code.** The Python runner executes text from a model on the user's machine. It
runs in a separate process with a time and memory limit, no network and an empty temporary directory, and is off
unless asked for (`serve.py --allow-python`); a container is the stronger boundary where one is available.
The calculator and the lookup run no model-written code and need none of this.

**What it doesn't change:** the model's reasoning, and any benchmark that forbids tools.

## What to expect

Fluent, mostly coherent text with far better recall of common facts than the 100M model, and a chat model that
follows simple instructions fairly reliably: roughly GPT-2 XL's class (1.5B parameters, trained on 40GB of web
text) with a newer architecture and cleaner data. It will still invent facts and fail at multi-step reasoning;
models of 1-2B parameters that feel capable were trained on hundreds of times more tokens.

Estimated scores, against published ones: HellaSwag about 45-52% (GPT-2 XL about 49%, Llama 3.2 1B 61.2%,
SmolLM2 1.7B 68.7% after 11T tokens); MMLU-Pro about 10-12%, where chance is 10% (SmolLM2 1.7B: 19.4%); maths word
problems (GSM8K) about 0-3%. On the Artificial Analysis Intelligence Index, where Gemma 3 1B and Llama 3.2 1B score
about 1 of 100, it would score 0-1: that index is built from tasks no model this size can do, so it can't tell a
good 1B model from a poor one.

Training on all 1.3T tokens of FineWeb-Edu instead would lower loss by about 0.29 on the scaling fit, more than
any change above, for about $31,000 of pretraining; the whole 100B-token sample would cost about $2,400.

Success is measured, not judged by feel: held-out loss below GPT-2 XL's on the same FineWeb-Edu tokens, and
`evaluate.py chat` scores below `chat_long`'s on every row.

## Risks

- **Throughput is an assumption until the pilot.** The budget assumes the 1B model uses the GPU as efficiently as
  the 100M one did. Larger models usually do slightly better, but this is the number the whole plan rests on.
- **A nine-day run on one pod.** A bad setting found on day six is expensive: hence the pilot, daily checks of the
  loss curve, and a contingency. Four H100s for two days costs the same and shortens the exposure, but needs
  multi-GPU training code (about 100 lines, since the model fits on each GPU) that this repo doesn't have yet.
- **Stock.** Community Cloud refused every H100 and H200 request on 2026-12-06. The budget uses the Secure price.
- **Memory.** The model's weights, gradients and optimizer state are about 16GB; an 80GB H100 leaves ample room at
  batch 8 x 2,048 with accumulation.

## Decisions to make before starting

1. Go ahead with the code PR (free), including the Muon option?
2. One GPU for nine days, or add multi-GPU training first and use four for two days?
3. Add maths, code and instruction text to the pretraining mix (change 3)? If so, replacing a fifth of FineWeb-Edu
   (+$10) or adding to it (+$185)?
4. Publish the result as `models-v3` when it is done?
5. Tools (calculator, Wikipedia, MCP, Python) as the next project, and built now against `chat_long` or after the
   1B model exists?
