# Builds data/chat_train.jsonl and data/chat_val.jsonl for finetune.py from HuggingFaceTB/smol-smoltalk (Apache-2.0): ~460K
# conversations written for models of ~100-400M params, so short, plain answers rather than long essays. Each output
# line is {"messages": [{"role": "system"|"user"|"assistant", "content": "..."}, ...]}; any file in that format works
# with finetune.py.
# Usage: python get_chat_data.py [train shards, 1-4, default 4]   (each train shard is ~230MB; val is the 48MB test split)
import argparse, json, os
import pyarrow.parquet as pq
from common import data_path, download

# Pinned to the dataset revision the README's runs used, so a rerun downloads the same data.
REVISION = "f73fe857d519ff6ac5af2ea67c4d3834da7b8bcc"
URL = f"https://huggingface.co/datasets/HuggingFaceTB/smol-smoltalk/resolve/{REVISION}/data/{{}}.parquet"

def fetch(name):
    path = data_path(f"smoltalk-{name}.parquet")
    if not os.path.exists(path):
        print(f"downloading {name}")
    return download(URL.format(name), path)

def write(out, shards):
    n = 0
    with open(out + ".part", "w", encoding="utf-8") as f:
        for s in shards:
            for b in pq.ParquetFile(fetch(s)).iter_batches(1000, columns=["messages"]):
                for row in b.to_pylist():
                    f.write(json.dumps({"messages": row["messages"]}, ensure_ascii=False) + "\n")
                    n += 1
    os.rename(out + ".part", out)
    print(f"{out}: {n:,} conversations")

def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("shards", type=int, nargs="?", default=4, choices=range(1, 5), help="train shards, ~230MB each")
    args = p.parse_args(argv)
    write(data_path("chat_val.jsonl"), ["test-00000-of-00001"])
    write(data_path("chat_train.jsonl"), [f"train-{i:05d}-of-00004" for i in range(args.shards)])

if __name__ == "__main__":
    main()
