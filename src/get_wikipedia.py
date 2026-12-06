# Builds data/wikipedia_<percent>pct.txt: the first <percent>% (by characters) of English Wikipedia, from the cleaned
# plain-text Hugging Face dataset wikimedia/wikipedia (20231101.en, 41 parquet shards, ~6.4M articles, markup stripped).
# Shards are downloaded only as far as the target needs: 1% fits in the first, 100% takes all 41 (~17GB of parquet,
# ~29GB of text out). --delete-shards removes each shard once it has been read, to save disk on a pod.
# Usage: python get_wikipedia.py [percent] [--delete-shards]
import argparse, os
import pyarrow.compute as pc
import pyarrow.parquet as pq
from tokenizer import EOT
from common import data_path, download
from wikiclean import strip_tail

SHARDS = 41
# Pinned to the dataset revision the README's runs used, so a rerun downloads the same data.
REVISION = "b04c8d1ceb2f5cd4588862100d08de323dccfbaa"
URL = f"https://huggingface.co/datasets/wikimedia/wikipedia/resolve/{REVISION}/20231101.en/train-{{:05d}}-of-00041.parquet"

def shard(i):  # ~420MB each; one shard is ~2.4% of the articles
    path = data_path(f"wikipedia-{i:05d}.parquet")
    if not os.path.exists(path):
        print(f"downloading shard {i + 1}/{SHARDS}")
    return download(URL.format(i), path)

batches = lambda f, *cols: f.iter_batches(1000, columns=list(cols))  # 1,000 articles at a time, never a whole shard

def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("percent", type=float, nargs="?", default=1.0)
    p.add_argument("--delete-shards", action="store_true", help="delete each parquet shard after reading it")
    args = p.parse_args(argv)

    # Estimate the whole of Wikipedia as 41 copies of the first shard, then keep articles until we hit the target size.
    # Lengths are summed in Arrow (code points, same as Python len) so no Python strings are built for this pass.
    # 100% skips the estimate and takes every article.
    first = pq.ParquetFile(shard(0))
    target = (float("inf") if args.percent >= 100 else
              int(sum(pc.sum(pc.utf8_length(b.column("text"))).as_py() for b in batches(first, "text")) * SHARDS * args.percent / 100))
    name = data_path(f"wikipedia_{args.percent:g}pct.txt")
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

if __name__ == "__main__":
    main()
