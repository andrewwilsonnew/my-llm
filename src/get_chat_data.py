# Builds chat_train.jsonl and chat_val.jsonl for finetune.py from HuggingFaceTB/smol-smoltalk (Apache-2.0): ~460K
# conversations written for models of ~100-400M params, so short, plain answers rather than long essays. Each output
# line is {"messages": [{"role": "system"|"user"|"assistant", "content": "..."}, ...]}; any file in that format works
# with finetune.py.
# Usage: python get_chat_data.py [train shards, 1-4, default 4]   (each train shard is ~230MB; val is the 48MB test split)
import json, os, sys, urllib.request
import pyarrow.parquet as pq

URL = "https://huggingface.co/datasets/HuggingFaceTB/smol-smoltalk/resolve/main/data/{}.parquet"
n_shards = int(sys.argv[1]) if len(sys.argv) > 1 else 4

def fetch(name):
    path = f"smoltalk-{name}.parquet"
    if not os.path.exists(path):
        print(f"downloading {name}")
        urllib.request.urlretrieve(URL.format(name), path + ".part")
        os.rename(path + ".part", path)  # only a complete download gets the real name
    return path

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

write("chat_val.jsonl", ["test-00000-of-00001"])
write("chat_train.jsonl", [f"train-{i:05d}-of-00004" for i in range(n_shards)])
