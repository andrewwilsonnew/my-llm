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
| 1 | Retrieval and tools around the model: search over Wikipedia put in the prompt, a calculator | factual accuracy, arithmetic | factual questions about 2-3x more often right when the answer is in a retrieved passage; sums exact | its own project, after this run; works with `chat_long` today |
| 2 | Training recipe: Muon for the weight matrices, a tuned schedule, fuller use of the GPU | the model, on everything | 2-3x the effective compute: loss 0.08-0.13 lower, perhaps +3-6 points on HellaSwag | in this plan: step 1, tested in the pilot |
| 3 | Data mix: maths, code and instruction-style text added to pretraining, the best data last | skills FineWeb-Edu barely teaches | maths word problems from about 0-3% to perhaps 10-20%; little change in general loss | optional in this plan; decide after the pilot |
| 4 | Fine-tuning and decoding: chat data at the full context, sample several answers and keep the most consistent | chat reliability | a few points on instructions and facts, at 3-5x the compute per answer (free on the laptop) | after this run |

**The recipe (2), in this plan.** The long-context run used about 30% of the H100's peak throughput and 20GB of
its 80GB: larger micro-batches with less accumulation should reach 40-45%, about 1.4x the tokens per dollar. Muon
(orthogonalised updates for the 2-D weights, AdamW kept for embeddings and gains) is the main ingredient of the
nanoGPT speedruns and has been used at scale; reports put it at 1.3-2x AdamW's training efficiency. Both are
settled by the pilot at equal tokens, and either can be dropped without changing the rest of the plan. If they
deliver, the same $880 trains this model as though on 70-100B tokens.

**Retrieval and tools (1), afterwards.** A 1B model cannot hold much of the world in its weights, but answering
from a passage in front of it is far easier, and `evaluate.py chat` already shows the 2,048-token model using
what is in its context. The work: a search index over the Wikipedia text, tool calls in `serve.py`, and
fine-tuning conversations that show the model how to use both. It leaves reasoning, and benchmarks that forbid
tools, where they were.

Not planned: distilling from a larger model, whose teacher would have to read the same 36B tokens at more cost
than training the student, and architecture changes, whose gains are small beside the optimizer's and the data's.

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
3. Add maths, code and instruction text to the pretraining mix (change 3), or keep it to FineWeb-Edu?
4. Publish the result as `models-v3` when it is done?
5. Retrieval and tools (change 1) as the next project?
