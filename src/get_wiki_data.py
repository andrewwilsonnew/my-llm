# Builds data/wiki_train.jsonl and data/wiki_val.jsonl for finetune.py: conversations that teach a chat model to look
# things up with the wikipedia tool (served by mcp_tools/wikipedia_server.py), mixed with calculator conversations so a
# model fine-tuned from chat_calc keeps using that, and short ordinary smoltalk ones so it keeps chatting. Three of
# those per four lookups, none opening with a factual question: they are the requests a tool doesn't help with
# (writing, rewriting, advice, code), so the model learns to answer them directly. The first chat_wiki saw one per
# four, and looked up "Autumn" when asked for a haiku about it.
# A lookup conversation asks about an article from the index (data/wikipedia.db, from get_wiki_index.py), calls
# wikipedia(title), gets what the tool really returns for it, and replies with the article's first sentence or two,
# copied from the result: copying from its context is what a small model does reliably, and the point of the tool is
# that the answer comes from the passage, not from the model's memory. Validation takes different articles.
# Usage: python src/get_wiki_data.py [--train 8000] [--val 400] [--calc-share 0.5] [--chat-share 0.25]   (after get_chat_data.py)
import argparse, json, os, random, re, zlib
from common import data_path
from get_calc_data import SYSTEMS, calc_conversation, chats, write
from tools.wikipedia import connect, lookup

QUESTIONS = ["Tell me about {}.", "What is {}?", "Who or what is {}?", "What do you know about {}?",
             "Can you look up {} on Wikipedia?", "What does Wikipedia say about {}?", "Give me a short summary of {}.",
             "I'd like to know about {}.", "{}?"]
LEAD_INS = ["", "", "", "Let me look that up.", "I'll check Wikipedia.", "Let me find that."]
OPENINGS = ["", "", "", "According to Wikipedia: ", "From Wikipedia: ", "Here's what I found. "]
# A conversation whose first message asks for a fact ("What is...", "Who was...", "Tell me about..."): the lookup's job.
FACTUAL = re.compile(r"\s*(what|who|whom|whose|which|when|where|why|how (many|much|old|long|big|far|tall)|tell me|"
                     r"describe|explain what|define|give me (some )?(info|facts|a summary)|is|are|was|were|did|does)\b", re.I)
# A short request for writing ("Write a story about a snowboarding competition."): the kind of question that names a
# topic and most looks like a lookup. Smoltalk has only ~100 under 200 characters, so the mix takes them all, twice.
CREATIVE = re.compile(r"\b(poem|haiku|story|joke|limerick|song|verse|rhyme|slogan|tagline)\b", re.I)
first_request = lambda messages: next(m["content"] for m in messages if m["role"] == "user")
short_creative = lambda messages: len(first_request(messages)) < 200 and bool(CREATIVE.search(first_request(messages)))
asks_a_fact = lambda messages: bool(FACTUAL.match(first_request(messages)))
SENTENCE = re.compile(r"(?<=[a-z0-9)]{2}[.!?])\s+(?=[A-Z])")  # a sentence end, not "St. Louis" or "U.S. Navy"

def opening(text, chars=120):  # sentences from the start of text, at least chars of them where there are, at most two
    sentences = SENTENCE.split(text)
    return " ".join(sentences[:1 if len(sentences[0]) >= chars else 2])

# The call has a space before the title, "wikipedia( Albedo)": the question has one before it too ("about Albedo"),
# and a word's tokens after a space aren't its tokens after a bracket (" albedo" is one token, "(albedo" is "(", "al",
# "bedo"). Without the space the model must re-spell the title's first word as it copies it, and that is where the
# first chat_wiki went wrong in all 28 of the 200 lookups it got wrong ("Iris Yamashita" became "Eris Yamashita").
# Titles that read as a subject of a question: no "List of ...", disambiguation pages or bracketed qualifiers.
def titles(db, val):
    rows = db.execute("SELECT title FROM articles WHERE length(lead) >= 150 ORDER BY title").fetchall()
    return [t for (t,) in rows if not re.search(r"[(),:]|^List of|disambiguation", t)
            and (zlib.crc32(t.encode()) % 20 == 0) == val]  # a twentieth of the articles are validation's

def lookup_conversation(r, db, title):
    result = lookup(db, title)
    text = result[len(title) + 2:]  # after "Title: "
    return [{"role": "user", "content": r.choice(QUESTIONS).format(title)},
            {"role": "assistant", "content": r.choice(LEAD_INS), "tool_call": f"wikipedia( {title})"},
            {"role": "tool", "content": result},
            {"role": "assistant", "content": r.choice(OPENINGS) + opening(text)}]

# This mix for split name ("train" or "val") with the conversations `new` added, shuffled and written to
# data/<prefix>_<name>.jsonl: how get_rag_data.py and get_python_data.py build theirs. Returns how many came from the mix.
def add_to_mix(name, new, prefix, seed):
    mix = data_path(f"wiki_{name}.jsonl")
    if not os.path.exists(mix):
        raise SystemExit(f"{mix} not found: run get_wiki_data.py first")
    rows = [json.loads(line) for line in open(mix, encoding="utf-8")]
    n = len(rows)
    rows += [{"messages": m} for m in new]
    random.Random(seed).shuffle(rows)
    out = data_path(f"{prefix}_{name}.jsonl")
    with open(out + ".part", "w", encoding="utf-8") as f:
        f.writelines(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
    os.rename(out + ".part", out)
    return out, n

def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--train", type=int, default=8000, help="lookup conversations to generate for training")
    p.add_argument("--val", type=int, default=400, help="and for validation")
    p.add_argument("--calc-share", type=float, default=0.5, help="calculator conversations per lookup one")
    p.add_argument("--chat-share", type=float, default=0.75, help="smoltalk conversations per lookup one")
    p.add_argument("--chat-chars", type=int, default=2000, help="longest smoltalk conversation to take, in characters")
    p.add_argument("--index", default=data_path("wikipedia.db"))
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args(argv)
    if not os.path.exists(args.index):
        raise SystemExit(f"{args.index} not found: run get_wiki_index.py first")
    db = connect(args.index)
    for name, n, seed in (("val", args.val, args.seed + 1), ("train", args.train, args.seed)):
        chat_file = data_path(f"chat_{name}.jsonl")
        if not os.path.exists(chat_file):
            raise SystemExit(f"{chat_file} not found: run get_chat_data.py first")
        r = random.Random(seed)
        pool = titles(db, name == "val")
        lookups = [([{"role": "system", "content": r.choice(SYSTEMS)}] if r.random() < 0.3 else [])
                   + lookup_conversation(r, db, t) for t in r.sample(pool, min(n, len(pool)))]
        calcs = [calc_conversation(r) for _ in range(round(n * args.calc_share))]
        creative = chats(chat_file, 10**9, args.chat_chars, lambda m: asks_a_fact(m) or not short_creative(m)) * 2
        write(data_path(f"wiki_{name}.jsonl"), lookups + calcs + creative, chat_file, round(n * args.chat_share),
              args.chat_chars, seed, f"{len(lookups):,} lookup, {len(calcs):,} calculator and {len(creative):,} short "
              "creative conversations", asks_a_fact)

if __name__ == "__main__":
    main()
