# Builds wikipedia_1pct.txt: the first ~1% (by characters) of English Wikipedia, from the cleaned plain-text
# Hugging Face dataset wikimedia/wikipedia (20231101.en, 41 parquet shards, ~6.4M articles, markup already stripped).
# Usage: python get_wikipedia.py [percent]
import os, sys, urllib.request
import pyarrow.compute as pc
import pyarrow.parquet as pq

SHARDS = 41
URL = "https://huggingface.co/datasets/wikimedia/wikipedia/resolve/main/20231101.en/train-00000-of-00041.parquet"
SHARD = "wikipedia-00000.parquet"  # ~420MB; one shard is ~2.4% of the articles, enough for anything up to ~2%
percent = float(sys.argv[1]) if len(sys.argv) > 1 else 1.0

if not os.path.exists(SHARD):
    print(f"downloading {URL}")
    urllib.request.urlretrieve(URL, SHARD + ".part")
    os.rename(SHARD + ".part", SHARD)  # only a complete download gets the real name

shard = pq.ParquetFile(SHARD)
batches = lambda *cols: shard.iter_batches(1000, columns=list(cols))  # 1,000 articles at a time, never the whole shard
# Estimate the whole of Wikipedia as 41 copies of this shard, then keep articles until we hit the target size.
# Lengths are summed in Arrow (code points, same as Python len) so no Python strings are built for this pass.
target = int(sum(pc.sum(pc.utf8_length(b.column("text"))).as_py() for b in batches("text")) * SHARDS * percent / 100)
name = f"wikipedia_{percent:g}pct.txt"
kept = size = 0
with open(name, "w", encoding="utf-8") as out:
    for a in (a for b in batches("title", "text") for a in b.to_pylist()):
        if size >= target:
            break
        s = f"{a['title']}\n\n{a['text'].strip()}\n\n\n"  # title as a heading; two blank lines between articles
        out.write(s)
        kept, size = kept + 1, size + len(s)
print(f"{name}: {kept:,} of {shard.metadata.num_rows:,} articles, {size:,} chars")
