# Builds data/wikipedia.db, the full-text index tools/wikipedia.py looks things up in, from the Wikipedia shards
# get_wikipedia.py downloads (one by default: ~156K articles, the ones wikipedia_1pct.txt was cut from; a few minutes
# and ~1GB). Each shard is downloaded if it isn't in data/ already.
# Usage: python src/get_wiki_index.py [--shards 1] [--max-articles N]
import argparse, os
from itertools import islice
import pyarrow.parquet as pq
from common import data_path
from get_wikipedia import SHARDS, batches, shard
from tools.wikipedia import build

def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--shards", type=int, default=1, help=f"how many of the {SHARDS} shards to index")
    p.add_argument("--max-articles", type=int, help="index only the first N articles (for a quick trial)")
    p.add_argument("--out", default=data_path("wikipedia.db"))
    args = p.parse_args(argv)
    articles = ((a["title"], a["text"]) for i in range(args.shards)
                for b in batches(pq.ParquetFile(shard(i)), "title", "text") for a in b.to_pylist())
    if os.path.exists(args.out + ".part"):
        os.remove(args.out + ".part")
    n = build(islice(articles, args.max_articles), args.out + ".part")
    os.replace(args.out + ".part", args.out)  # a killed run leaves only the .part file
    print(f"{args.out}: {n:,} articles from {args.shards} shard(s)")

if __name__ == "__main__":
    main()
