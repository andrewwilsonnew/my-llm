# Builds data/rag_train.jsonl and data/rag_val.jsonl for finetune.py: get_wiki_data.py's mix (lookups, calculator,
# ordinary chats) plus conversations that teach a model to answer from retrieved passages, as serve.py --rag gives
# them. Each asks a SQuAD question (rajpurkar/squad, CC BY-SA 4.0: questions on Wikipedia paragraphs, with the
# answer's place in the paragraph), "searches" for it, and gets the paragraph among others from other articles,
# formatted as serve.py formats retrieved passages. The reply is the paragraph's sentence that holds the answer,
# copied: the first chat_wiki, given passages, quoted the first one's opening whatever was asked. A sixth get only
# other articles' paragraphs, and reply that the passages don't say, so the model doesn't make an answer up from
# whatever is retrieved. SQuAD's validation split, whose articles train never has, gives the validation file.
# Usage: python src/get_rag_data.py [--train 8000] [--val 400] [--none 0.15]   (after get_wiki_data.py)
import argparse, json, os, random
import pyarrow.parquet as pq
from common import data_path, download
from get_calc_data import SYSTEMS
from get_wiki_data import SENTENCE
from rag.prompt import RAG_CHARS, passages, query

REVISION = "7b6d24c440a36b6815f21b70d25016731768db1f"  # pinned, so a rerun gets the same questions
URL = f"https://huggingface.co/datasets/rajpurkar/squad/resolve/{REVISION}/plain_text/{{}}-00000-of-00001.parquet"
NOT_FOUND = ["The passages I found don't say.", "I couldn't find that in the documents.",
             "The documents I found don't answer that."]

def squad(split):  # "train" (87,599 questions, 14MB) or "validation" (10,570, 2MB), as dicts
    return pq.read_table(download(URL.format(split), data_path(f"squad-{split}.parquet"))).to_pylist()

# The sentence of context around character `start` (where the answer begins), with SENTENCE's idea of a sentence end.
def sentence_at(context, start):
    pos = 0
    for s in SENTENCE.split(context):
        pos = context.index(s, pos)
        if pos <= start < pos + len(s):
            return s
        pos += len(s)
    return context  # pragma: no cover (start is always inside the context)

# The passages for a question: its own paragraph (or none) among two of `others` from other articles, in random
# order, as many as fit RAG_CHARS with the right one whole. None if the right paragraph alone doesn't fit.
def retrieved(r, row, others, answerable):
    found = [(row["title"].replace("_", " "), row["context"])] if answerable else []
    found += [(o["title"].replace("_", " "), o["context"]) for o in r.sample(others, 2)]
    r.shuffle(found)
    while answerable and row["context"] not in passages(found):
        if len(found) == 1:
            return None
        found.remove(next(f for f in found if f[1] != row["context"]))
    return passages(found)

def reading_conversation(r, row, others, answerable):
    text = retrieved(r, row, others, answerable)
    if text is None:
        return None
    reply = sentence_at(row["context"], row["answers"]["answer_start"][0]) if answerable else r.choice(NOT_FOUND)
    if answerable and row["answers"]["text"][0] not in reply:  # an answer that runs across a sentence end
        return None
    return ([{"role": "system", "content": r.choice(SYSTEMS)}] if r.random() < 0.3 else []) + [
        {"role": "user", "content": row["question"]},
        {"role": "assistant", "content": "", "tool_call": f"search( {query(row['question'])})"},
        {"role": "tool", "content": text},
        {"role": "assistant", "content": reply}]

# n reading conversations from a SQuAD split, one question per paragraph so no paragraph is seen twice; the
# distractors come from other articles, so they can't hold the answer.
def reading(rows, n, none_share, seed):
    r = random.Random(seed)
    by_context = {}
    for row in rows:
        by_context.setdefault(row["context"], row)
    firsts = list(by_context.values())
    r.shuffle(firsts)
    out = []
    for row in firsts:
        others = [o for o in r.sample(firsts, 8) if o["title"] != row["title"]]
        if len(others) >= 2 and (c := reading_conversation(r, row, others, r.random() >= none_share)):
            out.append(c)
            if len(out) == n:
                break
    return out

def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--train", type=int, default=8000, help="reading conversations to generate for training")
    p.add_argument("--val", type=int, default=400, help="and for validation")
    p.add_argument("--none", type=float, default=0.15, help="share whose passages don't hold the answer")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args(argv)
    for name, split, n, seed in (("val", "validation", args.val, args.seed + 1), ("train", "train", args.train, args.seed)):
        mix = data_path(f"wiki_{name}.jsonl")
        if not os.path.exists(mix):
            raise SystemExit(f"{mix} not found: run get_wiki_data.py first")
        rows = [json.loads(line) for line in open(mix, encoding="utf-8")]
        new = [{"messages": m} for m in reading(squad(split), n, args.none, seed)]
        rows += new
        random.Random(seed).shuffle(rows)
        out = data_path(f"rag_{name}.jsonl")
        with open(out + ".part", "w", encoding="utf-8") as f:
            f.writelines(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
        os.rename(out + ".part", out)
        print(f"{out}: {len(new):,} reading conversations (passages up to {RAG_CHARS:,} characters) and "
              f"{len(rows) - len(new):,} from {os.path.basename(mix)}")

if __name__ == "__main__":
    main()
