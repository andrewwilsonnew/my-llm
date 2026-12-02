# Builds wikipedia_<percent>pct.txt: the first <percent>% (by characters) of English Wikipedia, from the cleaned
# plain-text Hugging Face dataset wikimedia/wikipedia (20231101.en, 41 parquet shards, ~6.4M articles, markup stripped).
# Shards are downloaded only as far as the target needs: 1% fits in the first, 100% takes all 41 (~17GB of parquet,
# ~29GB of text out). --delete-shards removes each shard once it has been read, to save disk on a pod.
# Usage: python get_wikipedia.py [percent] [--delete-shards]
import argparse, os, urllib.request
import pyarrow.compute as pc
import pyarrow.parquet as pq
from tokenizer import EOT

p = argparse.ArgumentParser()
p.add_argument("percent", type=float, nargs="?", default=1.0)
p.add_argument("--delete-shards", action="store_true", help="delete each parquet shard after reading it")
args = p.parse_args()

SHARDS = 41
URL = "https://huggingface.co/datasets/wikimedia/wikipedia/resolve/main/20231101.en/train-{:05d}-of-00041.parquet"

def shard(i):  # ~420MB each; one shard is ~2.4% of the articles
    path = f"wikipedia-{i:05d}.parquet"
    if not os.path.exists(path):
        print(f"downloading shard {i + 1}/{SHARDS}")
        urllib.request.urlretrieve(URL.format(i), path + ".part")
        os.rename(path + ".part", path)  # only a complete download gets the real name
    return path

# The dataset strips citations and reference lists but keeps the back matter around them: section headings with
# nothing under them ("References", "External links"), the titles of external links, and the article's category tags
# ("1923 births", "British businesspeople", "Living people"). Over 90% of articles end this way, ~4-5% of all text.
# Left in, the model learns to write a block of headings and categories before every EOT. strip_tail cuts from the
# first back-matter heading whose section has no prose after it, then drops trailing lines that are clearly
# category tags, and up to two empty headings (a table section, whose table was stripped). Real end-of-article lists
# (a disambiguation page's entries, a list of office-holders) are kept, and list-only articles are left whole.
import re
# Not "Bibliography" or "Literature": in an author's or a name's article those sections are the content (the works,
# the people with that name).
BACK_MATTER = {"see also", "notes", "references", "external links", "further reading", "sources", "citations",
               "footnotes", "works cited", "notes and references", "references and notes", "explanatory notes",
               "general references", "cited sources"}
CATEGORY = re.compile(r"^(living people|\d{1,4}s?( bc| bce)? (births|deaths)|.*\b(dis)?establishments in\b.*|"
                      r"\d+(st|nd|rd|th)-century\b.*|.*\bpeople from\b.*|.*\balumni\b.*|.*\bstubs?)$", re.I)
HEADING = re.compile(r"^([A-Z][A-Za-z&'-]*( [A-Za-z&'-]+){0,3}|\|[}-]?)$")  # "Charts", "Release history", "|}"
is_prose = lambda line: len(line) >= 150 or (len(line) >= 60 and line.rstrip().endswith((".", "!", "?")))

def strip_tail(text):
    lines = text.rstrip().split("\n")
    for i, line in enumerate(lines):
        if line.strip().lower() in BACK_MATTER and not any(is_prose(l) for l in lines[i + 1:]):
            lines = lines[:i]
            break
    while lines and (not lines[-1].strip() or CATEGORY.match(lines[-1].strip())):
        lines.pop()
    for _ in range(2):  # an emptied table section leaves one or two headings ("Charts", "Certifications")
        if lines and HEADING.match(lines[-1].strip()):
            lines.pop()
    # A list article (places, companies, acronyms) can be all short lines; if nothing prose-like survives, the rules
    # above were cutting content, not back matter, so keep the article as it was.
    return "\n".join(lines).rstrip() if any(is_prose(l) for l in lines) else text.strip()

batches = lambda f, *cols: f.iter_batches(1000, columns=list(cols))  # 1,000 articles at a time, never a whole shard
# Estimate the whole of Wikipedia as 41 copies of the first shard, then keep articles until we hit the target size.
# Lengths are summed in Arrow (code points, same as Python len) so no Python strings are built for this pass.
# 100% skips the estimate and takes every article.
first = pq.ParquetFile(shard(0))
target = (float("inf") if args.percent >= 100 else
          int(sum(pc.sum(pc.utf8_length(b.column("text"))).as_py() for b in batches(first, "text")) * SHARDS * args.percent / 100))
name = f"wikipedia_{args.percent:g}pct.txt"
kept = size = used = 0
with open(name + ".part", "w", encoding="utf-8") as out:
    for i in range(SHARDS):
        if size >= target:
            break
        path, used = shard(i), used + 1
        for a in (a for b in batches(pq.ParquetFile(path), "title", "text") for a in b.to_pylist()):
            if size >= target:
                break
            body = strip_tail(a["text"])
            s = f"{a['title']}\n\n{body}\n{EOT}\n"  # title as a heading; EOT on its own line after the body
            out.write(s)
            kept, size = kept + 1, size + len(s)
        if args.delete_shards:
            os.remove(path)
os.rename(name + ".part", name)  # a killed run leaves only the .part file
print(f"{name}: {kept:,} articles from {used} shard(s), {size:,} chars")
