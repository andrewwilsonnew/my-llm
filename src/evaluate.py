# Evaluations behind the README's long-context results.
#   positions: loss by position on held-out Wikipedia articles, for models with different context windows.
#   chat: how likely chat models find a known correct answer, after a fact given N turns back or a question asked late.
#   calc: how often chat models get arithmetic right, with the calculator for a model that calls it (tools/).
#   wiki: how often chat models look up held-out Wikipedia articles and answer from the result (tools/wikipedia.py).
#   rag: how often chat models answer a held-out SQuAD question from passages holding the answer, and say so when
#        the passages don't (get_rag_data.py's format, as serve.py --rag gives them).
#   python: how often chat models answer held-out get_python_data.py questions by running code (tools/python.py).
#   retrieval: how often the search finds the paragraph that answers a SQuAD question, by embedding alone and with
#        each reranker (rag/; needs the Chroma server; takes no models).
# Usage: python src/evaluate.py positions data/wiki_full.safetensors data/wiki_long.safetensors --stretch
#        python src/evaluate.py chat data/chat.safetensors data/chat_long.safetensors
#        python src/evaluate.py calc data/chat_long.safetensors data/chat_calc.safetensors
#        python src/evaluate.py wiki data/chat_calc.safetensors data/chat_wiki.safetensors
#        python src/evaluate.py rag data/chat_wiki.safetensors data/chat_rag.safetensors
#        python src/evaluate.py python data/chat_wiki.safetensors data/chat_python.safetensors
#        python src/evaluate.py retrieval
import argparse, os, random, re
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
from chat import chat_prompt, encode_message
from common import data_path, load_checkpoint, pick_device
from get_calc_data import KINDS, chats, follow_up
from get_wiki_data import QUESTIONS, asks_a_fact, opening, titles
from get_python_data import KINDS as PY_KINDS, output
from get_rag_data import reading_conversation, squad
import serve
from serve import chat_reply
import tools
from tools.wikipedia import connect, lookup
from wikiclean import format_article

# The articles of a get_wikipedia.py shard that train.py held out for validation: with documents, every Nth (N =
# round(1 / val_frac), 200 for the README's runs) in file order, the same ones whatever share of Wikipedia a run
# took, since the file keeps the shards' order. Only those at least `length` + 1 tokens long, cut to that.
def held_out_articles(shard, tok, length, val_frac=0.005, limit=None):
    every = max(2, round(1 / val_frac))
    seqs, i = [], 0
    for batch in pq.ParquetFile(shard).iter_batches(1000, columns=["title", "text"]):
        for a in batch.to_pylist():
            if i % every == every - 1:
                ids = tok.encode(format_article(a["title"], a["text"]))
                if len(ids) > length:
                    seqs.append(ids[:length + 1])
                    if len(seqs) == limit:
                        return seqs
            i += 1
    return seqs

# Mean loss at each position over the sequences, averaged in buckets of `bucket` positions.
@torch.no_grad()
def loss_by_position(model, seqs, bucket=512, batch=4):
    device = next(model.parameters()).device
    T = min(len(seqs[0]) - 1, model.cfg.seq_len)
    x = torch.tensor(seqs)
    rows = []
    for i in range(0, len(x), batch):
        b = x[i:i + batch, :T + 1].to(device)
        logits = model(b[:, :-1])[0].float()
        rows.append(F.cross_entropy(logits.flatten(0, 1), b[:, 1:].flatten(), reduction="none").view(len(b), T).cpu())
    loss = torch.cat(rows)
    return [loss[:, a:a + bucket].mean().item() for a in range(0, T, bucket)]

# Mean loss on the tokens of `answer` as the assistant's reply to `messages`, given the prompt serve.py would build:
# the conversation trimmed to leave room for a `reply_tokens` reply. Also whether `needle` survived the trimming.
@torch.no_grad()
def answer_loss(model, tok, messages, answer, reply_tokens=300, needle=None):
    device = next(model.parameters()).device
    room = model.cfg.seq_len - min(reply_tokens, model.cfg.seq_len // 4)
    prompt = chat_prompt(tok, messages, room)
    ids, mask = encode_message(tok, {"role": "assistant", "content": answer})
    body = [i for i, k in zip(ids, mask, strict=True) if k]  # after the role marker, through EOT
    logits = model(torch.tensor([prompt + body], device=device))[0][0].float()
    loss = F.cross_entropy(logits[len(prompt) - 1:-1], torch.tensor(body, device=device)).item()
    return loss, needle is None or needle in tok.decode(prompt)

TOPICS = ["the Roman Empire", "photosynthesis", "the French Revolution", "volcanoes", "the Moon landing", "jazz music",
          "the printing press", "black holes", "the Great Wall of China", "honey bees", "the Olympic Games", "glaciers"]

def filler(n):  # n questions and generic answers, ~75 tokens a turn pair
    turns = []
    for t in TOPICS[:n]:
        turns += [{"role": "user", "content": f"Can you explain {t} in a few sentences?"},
                  {"role": "assistant", "content": f"Sure. {t[0].upper() + t[1:]} is a widely studied subject. Historians "
                   "and scientists have written a great deal about it, and its effects are still discussed today. Many "
                   f"books, documentaries and museums cover {t} in depth, and it remains a popular topic in schools "
                   "around the world."}]
    return turns

SYSTEM = [{"role": "system", "content": "You are a helpful assistant."}]
FACT = [{"role": "user", "content": "My name is Marguerite and I live in Lisbon. Please remember that."},
        {"role": "assistant", "content": "Of course, Marguerite. I will remember that you live in Lisbon."}]

# (label, conversation, correct answer, needle): a fact told in the first turn and asked for after n filler turns, and
# a general question asked after n turns.
def chat_cases(fillers=(0, 4, 8, 12)):
    cases = [(f"recall after {n} turns", SYSTEM + FACT + filler(n) +
              [{"role": "user", "content": "What is my name, and which city do I live in?"}],
              "Your name is Marguerite and you live in Lisbon.", "Marguerite") for n in fillers]
    cases += [(f"river after {n} turns", SYSTEM + filler(n) + [{"role": "user", "content":
               "What is the longest river in Africa?"}], "The longest river in Africa is the Nile.", None)
              for n in (fillers[0], fillers[-1])]
    return cases

# Questions from get_calc_data.py's templates, `per_kind` of each kind (with a seed the training data doesn't use), as
# (kind, the question, the calculator's answer to it).
def calc_questions(per_kind, seed=1234):
    r, out = random.Random(seed), []
    for kind in dict.fromkeys(k for k in KINDS if k is not follow_up):  # in order, without plain's repeat
        for _ in range(per_kind):
            convo = kind(r)
            out.append((kind.__name__, convo[0]["content"], convo[2]["content"]))
    return out

CALL_SHOWN = re.compile(r" \[\w+\(.*?\) = [^\]]*\] ")  # how chat_reply shows a call and its result

# Whether the model's own words in `reply` (not the calculator results shown in it) hold the number `expected`, to
# the penny: replies about money round to two places. Also whether it called a tool.
def score_reply(reply, expected):
    words = CALL_SHOWN.sub(" ", reply)
    numbers = [float(x.replace(",", "")) for x in re.findall(r"-?\d[\d,]*(?:\.\d+)?", words)]
    return any(abs(x - float(expected)) < 0.006 for x in numbers), CALL_SHOWN.search(reply) is not None

# Greedy replies (top_k 1) to each question, as serve.py would give them; counts right answers and calls by kind.
def calc_scores(model, tok, questions, reply_tokens=100):
    room = model.cfg.seq_len - reply_tokens
    scores = {}
    for kind, question, expected in questions:
        reply = "".join(chat_reply(model, tok, [{"role": "user", "content": question}], room, reply_tokens, 1.0, 1, 1.0))
        right, called = score_reply(reply, expected)
        row = scores.setdefault(kind, [0, 0, 0])
        row[0], row[1], row[2] = row[0] + right, row[1] + called, row[2] + 1
    return scores

# Questions about articles get_wiki_data.py keeps for validation, n of them, as (question, title, the reply's expected
# opening: the article's first sentence or two).
def wiki_questions(db, n, seed=1234):
    r = random.Random(seed)
    return [(r.choice(QUESTIONS).format(t), t, opening(lookup(db, t)[len(t) + 2:])) for t in r.sample(titles(db, True), n)]

CALL_TITLE = re.compile(r" \[wikipedia\((.*?)\) = ")

# Greedy replies to each question, with the wikipedia tool looking up the index in-process (what wikipedia_server.py
# serves). Counts the replies that looked something up, looked up the article asked about, and quote its opening.
def wiki_scores(model, tok, questions, db, reply_tokens=200):
    room, counts = model.cfg.seq_len - reply_tokens, [0, 0, 0]
    tools.TOOLS["wikipedia"] = lambda query: lookup(db, query)
    for question, title, expected in questions:
        reply = "".join(chat_reply(model, tok, [{"role": "user", "content": question}], room, reply_tokens, 1.0, 1, 1.0))
        called = [c.strip().lower() for c in CALL_TITLE.findall(reply)]
        counts[0] += bool(called)
        counts[1] += title.lower() in called
        counts[2] += expected in CALL_SHOWN.sub(" ", reply)
    return counts

# The first user messages of n held-out smoltalk conversations that ask for no fact (get_wiki_data.py trains on such
# conversations without a tool), and how many of them a model answers by calling one anyway.
def ordinary_requests(path, n):
    return [next(m["content"] for m in c if m["role"] == "user") for c in chats(path, n, 1000, asks_a_fact)]

# Short requests that name a topic but want writing, not facts: they look most like the lookup questions.
CREATIVE = [f.format(t) for f in ("Write a haiku about {}.", "Write a short poem about {}.", "Tell me a joke about {}.",
                                  "Write a limerick about {}.") for t in ("autumn", "the sea", "cats", "coffee", "rain",
                                  "Mondays", "the moon", "friendship", "a lost sock", "trains")]

def tool_calls(model, tok, requests, reply_tokens=40):  # a call comes first if at all, so a short reply shows it
    room = model.cfg.seq_len - reply_tokens
    return sum(CALL_SHOWN.search("".join(chat_reply(model, tok, [{"role": "user", "content": q}], room, reply_tokens,
                                                    1.0, 1, 1.0))) is not None for q in requests)

# Held-out SQuAD questions, n of them, a share with passages from other articles only, as (question, the passages
# text, the answers or None). Built as get_rag_data.py builds its conversations, from the validation split.
def rag_questions(n, none_share=0.2, seed=1234):
    r, by_context = random.Random(seed), {}
    for row in squad("validation"):
        by_context.setdefault(row["context"], row)
    firsts, out = list(by_context.values()), []
    r.shuffle(firsts)
    for row in firsts:
        answerable = r.random() >= none_share
        others = [o for o in r.sample(firsts, 8) if o["title"] != row["title"]]
        if convo := reading_conversation(r, row, others, answerable):
            out.append((row["question"], convo[-2]["content"], row["answers"]["text"] if answerable else None))
            if len(out) == n:
                break
    return out

DECLINED = re.compile(r"don't say|doesn't say|couldn't find|can't find|don't answer|not (in|mentioned)|no information", re.I)

# Greedy replies to each question with its passages retrieved for it (through serve.py's --rag path). Counts, of the
# questions the passages answer, the replies that hold an answer; and of those they don't, the replies that say so.
def rag_scores(model, tok, questions, reply_tokens=80):
    room, right, declined = model.cfg.seq_len - reply_tokens, 0, 0
    for question, text, answers in questions:
        serve.retrieve = lambda q, text=text: text
        reply = CALL_SHOWN.sub(" ", "".join(chat_reply(model, tok, [{"role": "user", "content": question}], room,
                                                       reply_tokens, 1.0, 1, 1.0)))
        if answers:
            right += any(a.lower() in reply.lower() for a in answers)
        else:
            declined += bool(DECLINED.search(reply))
    serve.retrieve = None
    return right, declined

# get_python_data.py's questions, per_kind of each kind with a seed training doesn't use, as (kind, question, the
# answer: what the right code prints, and for "is it prime?" the reply's yes or no).
def python_questions(per_kind, seed=1234):
    r, out = random.Random(seed), []
    for kind in PY_KINDS:
        for _ in range(per_kind):
            question, code, reply = kind(r)
            printed = output(code)
            out.append((kind.__name__, question, reply(printed).split(",")[0] if printed in ("True", "False") else printed))
    return out

PY_RESULT = re.compile(r" \[python\(.*?\) = ([^\]]*)\] ")

# Greedy replies, with the python tool running what the model writes (run_python in Docker, or run_unsandboxed
# where there is none: a rented GPU). Counts by kind: replies that ran code, whose code ran without an error, and
# that give the answer in the model's own words.
def python_scores(model, tok, questions, run, reply_tokens=150):
    room, scores = model.cfg.seq_len - reply_tokens, {}
    tools.TOOLS["python"] = run
    for kind, question, answer in questions:
        reply = "".join(chat_reply(model, tok, [{"role": "user", "content": question}], room, reply_tokens, 1.0, 1, 1.0))
        results = PY_RESULT.findall(reply)
        ran = any(not (x.startswith(("Traceback", "error")) or "Error:" in x) for x in results)
        row = scores.setdefault(kind, [0, 0, 0])
        for i, hit in enumerate((bool(results), ran, answer in CALL_SHOWN.sub(" ", reply))):
            row[i] += hit
    return scores

# The SQuAD validation paragraphs in a Chroma collection (indexed once), and n of their questions as (question, the
# paragraph that answers it).
def retrieval_questions(store, n, seed=1234):
    rows = squad("validation")
    by_title = {}
    for row in rows:
        by_title.setdefault(row["title"], {})[row["context"]] = None  # in order, once each
    if store.count() != sum(map(len, by_title.values())):
        for title, contexts in by_title.items():
            store.add(title, list(contexts))
    return [(row["question"], row["context"]) for row in random.Random(seed).sample(rows, n)]

# How often the answering paragraph comes first, and is in the top 3; and how many off-topic requests (CREATIVE) get
# passages at all, at the cut-off serve.py uses.
def retrieval_scores(store, questions, rerank=None, max_distance=0.34, min_score=0.0):
    first = top3 = 0
    for question, context in questions:
        texts = [t for _, t, _ in store.search(question, 3, 2.0, rerank)]
        first, top3 = first + (texts[:1] == [context]), top3 + (context in texts)
    off = sum(bool(store.search(q, 3, max_distance, rerank, min_score=min_score)) for q in CREATIVE)
    return first, top3, off

def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("eval", choices=["positions", "chat", "calc", "wiki", "rag", "python", "retrieval"])
    p.add_argument("models", nargs="*", help="checkpoints to compare (.safetensors or .pt)")
    p.add_argument("--shard", default=data_path("wikipedia-00000.parquet"), help="positions: a Wikipedia shard")
    p.add_argument("--length", type=int, default=2048, help="positions: tokens of each article to score")
    p.add_argument("--val-frac", type=float, default=0.005, help="positions: the runs' --val-frac (every 200th article)")
    p.add_argument("--articles", type=int, help="positions: score at most this many articles")
    p.add_argument("--stretch", action="store_true",
                   help="positions: also score each shorter-context model stretched to --length (GPT.extend_context)")
    p.add_argument("--per-kind", type=int, default=20, help="calc, python: questions of each kind")
    p.add_argument("--index", default=data_path("wikipedia.db"), help="wiki: the index from get_wiki_index.py")
    p.add_argument("--questions", type=int, default=200, help="wiki: how many to ask")
    p.add_argument("--requests", type=int, default=100, help="wiki: ordinary requests, from --chat-val, that need no tool")
    p.add_argument("--chat-val", default=data_path("chat_val.jsonl"), help="wiki: held-out smoltalk (get_chat_data.py)")
    p.add_argument("--squad", type=int, default=300, help="rag, retrieval: SQuAD validation questions to ask")
    p.add_argument("--collection", default="squad-validation", help="retrieval: the Chroma collection to index them in")
    p.add_argument("--chroma", default="http://localhost:8765", help="retrieval: the Chroma server")
    p.add_argument("--rerankers", default="cross-encoder/ms-marco-MiniLM-L6-v2,BAAI/bge-reranker-base",
                   help="retrieval: cross-encoders to compare with embedding alone (comma-separated)")
    args = p.parse_args(argv)
    if args.eval == "retrieval":
        return retrieval(args)
    if not args.models:
        p.error(f"{args.eval} needs the models to evaluate")
    device = pick_device()
    loaded = [(os.path.basename(m), *load_checkpoint(m)) for m in args.models]
    tok = loaded[0][2]
    if args.eval not in ("calc", "wiki", "rag", "python") and any(t.state() != tok.state() for _, _, t, _ in loaded):
        raise SystemExit("the models must share a tokenizer, so their losses are over the same tokens")
    if args.eval == "positions":
        seqs = held_out_articles(args.shard, tok, args.length, args.val_frac, args.articles)
        if not seqs:
            raise SystemExit(f"no held-out article in {args.shard} has more than {args.length} tokens")
        print(f"loss by position on {len(seqs)} held-out articles of over {args.length} tokens")
        rows = []
        for name, model, _, _ in loaded:
            model.to(device).eval()
            rows.append((f"{name} ({model.cfg.seq_len})", loss_by_position(model, seqs)))
            if args.stretch and model.cfg.seq_len < args.length:
                model.extend_context(args.length)
                rows.append((f"{name} stretched to {args.length}", loss_by_position(model, seqs)))
            model.cpu()
        buckets = range(0, args.length, 512)
        print(f"{'':40}" + "".join(f"{f'{a}-{a + 511}':>11}" for a in buckets))
        for label, losses in rows:
            print(f"{label:40}" + "".join(f"{v:>11.3f}" for v in losses))
    elif args.eval == "calc":
        questions = calc_questions(args.per_kind)
        print(f"right answers (and calculator calls) of {args.per_kind} questions of each kind, greedy replies")
        table = []
        for _, model, mtok, _ in loaded:
            table.append(calc_scores(model.to(device).eval(), mtok, questions))
            model.cpu()
        print(f"{'':14}" + "".join(f"{n:>26}" for n, *_ in loaded))
        for kind in table[0]:
            print(f"{kind:14}" + "".join(f"{f'{s[kind][0]} ({s[kind][1]})':>26}" for s in table))
        print(f"{'all':14}" + "".join(f"{f'{sum(r[0] for r in s.values())} ({sum(r[1] for r in s.values())}) of {len(questions)}':>26}"
                                      for s in table))
    elif args.eval == "rag":
        questions = rag_questions(args.squad)
        answerable = sum(a is not None for *_, a in questions)
        print(f"of {answerable} held-out SQuAD questions whose passages hold the answer, greedy replies that give it; and "
              f"of {len(questions) - answerable} whose passages don't, replies that say so")
        for name, model, mtok, _ in loaded:
            right, declined = rag_scores(model.to(device).eval(), mtok, questions)
            print(f"{name:26}{right:>6} of {answerable}{declined:>8} of {len(questions) - answerable}")
            model.cpu()
    elif args.eval == "python":
        from tools.python import available, run_python, run_unsandboxed
        sandboxed = available()[0]
        questions = python_questions(args.per_kind)
        print(f"of {args.per_kind} questions of each kind, greedy replies that ran code / without an error / gave the "
              f"answer ({'in the Docker sandbox' if sandboxed else 'unsandboxed: no Docker here'})")
        table = []
        for _, model, mtok, _ in loaded:
            table.append(python_scores(model.to(device).eval(), mtok, questions, run_python if sandboxed else run_unsandboxed))
            model.cpu()
        print(f"{'':14}" + "".join(f"{n:>28}" for n, *_ in loaded))
        for kind in table[0]:
            print(f"{kind:14}" + "".join(f"{'%d / %d / %d' % tuple(s[kind]):>28}" for s in table))
        print(f"{'all':14}" + "".join(f"{'%d / %d / %d of %d' % (*(sum(r[i] for r in s.values()) for i in range(3)), len(questions)):>28}"
                                      for s in table))
    elif args.eval == "wiki":
        db = connect(args.index)
        questions = wiki_questions(db, args.questions)
        print(f"of {len(questions)} questions about held-out articles, greedy replies that:")
        requests = ordinary_requests(args.chat_val, args.requests)
        print(f"and the replies that called a tool, of {len(requests)} ordinary requests from {os.path.basename(args.chat_val)}"
              f" and of {len(CREATIVE)} short creative ones (\"{CREATIVE[0]}\")")
        print(f"{'':26}{'looked up':>11}{'the article':>13}{'quoted it':>11}{'tool, ordinary':>16}{'tool, creative':>16}")
        for name, model, mtok, _ in loaded:
            model.to(device).eval()
            scores = (*wiki_scores(model, mtok, questions, db), tool_calls(model, mtok, requests),
                      tool_calls(model, mtok, CREATIVE))
            print(f"{name:26}" + "".join(f"{c:>{w}}" for c, w in zip(scores, (11, 13, 11, 16, 16), strict=True)))
            model.cpu()
    else:
        print("loss on the correct answer's tokens (lower: the model finds it likelier); * = the fact was trimmed away")
        print(f"{'':24}{'context':>9}" + "".join(f"{n:>26}" for n, *_ in loaded))
        for label, convo, answer, needle in chat_cases():
            cells = []
            for _, model, _, _ in loaded:
                model.to(device).eval()
                loss, kept = answer_loss(model, tok, convo, answer, needle=needle)
                cells.append(f"{loss:.3f}{'' if kept else ' *'}")
                model.cpu()
            context = sum(len(encode_message(tok, m)[0]) for m in convo)
            print(f"{label:24}{context:>9}" + "".join(f"{c:>26}" for c in cells))

def retrieval(args):
    from rag.embed import Embedder
    from rag.rerank import Reranker
    from rag.store import Store
    device = pick_device()
    store = Store(args.collection, Embedder(device=device), args.chroma)
    questions = retrieval_questions(store, args.squad)
    print(f"of {len(questions)} SQuAD validation questions over {store.count():,} paragraphs, the answering paragraph "
          f"first and in the top 3; and of {len(CREATIVE)} off-topic requests, those given passages")
    for name in ["embedding only", *args.rerankers.split(",")]:
        rerank = None if name == "embedding only" else Reranker(name, device)
        first, top3, off = retrieval_scores(store, questions, rerank)
        print(f"{name:40}{first:>6}{top3:>6}{off:>6}")

if __name__ == "__main__":
    main()
