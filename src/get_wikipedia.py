# Builds wikipedia_1pct.txt: the first ~1% (by characters) of English Wikipedia, from the cleaned plain-text
# Hugging Face dataset wikimedia/wikipedia (20231101.en, 41 parquet shards, ~6.4M articles, markup already stripped).
# Usage: python get_wikipedia.py [percent]
import os, sys, urllib.request
import pyarrow.parquet as pq

SHARDS = 41
URL = "https://huggingface.co/datasets/wikimedia/wikipedia/resolve/main/20231101.en/train-00000-of-00041.parquet"
SHARD = "wikipedia-00000.parquet"  # ~420MB; one shard is ~2.4% of the articles, enough for anything up to ~2%
percent = float(sys.argv[1]) if len(sys.argv) > 1 else 1.0

if not os.path.exists(SHARD):
    print(f"downloading {URL}")
    urllib.request.urlretrieve(URL, SHARD + ".part")
    os.rename(SHARD + ".part", SHARD)  # only a complete download gets the real name

articles = pq.read_table(SHARD, columns=["title", "text"]).to_pylist()
# Estimate the whole of Wikipedia as 41 copies of this shard, then keep articles until we hit the target size.
target = int(sum(len(a["text"]) for a in articles) * SHARDS * percent / 100)
out, size = [], 0
for a in articles:
    if size >= target:
        break
    out.append(f"{a['title']}\n\n{a['text'].strip()}\n\n\n")  # title as a heading; two blank lines between articles
    size += len(out[-1])

name = f"wikipedia_{percent:g}pct.txt"
open(name, "w", encoding="utf-8").write("".join(out))
print(f"{name}: {len(out):,} of {len(articles):,} articles, {size:,} chars")
