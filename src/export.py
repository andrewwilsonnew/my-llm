# Converts .pt checkpoints to .safetensors beside them, for sharing: the weights and the fields sampling, serving and
# fine-tuning need, without optimizer state or pickled Python. Each is read back and checked against the original.
# Usage: python src/export.py data/wiki_full.pt data/chat.pt
import argparse, os
import torch
from common import read_checkpoint, save_safetensors

def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("ckpts", nargs="+", help=".pt checkpoints to convert")
    args = p.parse_args(argv)
    for path in args.ckpts:
        out = os.path.splitext(path)[0] + ".safetensors"
        ckpt = read_checkpoint(path)
        save_safetensors(ckpt, out)
        back = read_checkpoint(out)
        assert all(torch.equal(v, back["model"][k]) for k, v in ckpt["model"].items()), f"{out}: weights differ"
        print(f"{out}: {os.path.getsize(out) / 1e6:,.0f}MB (from {os.path.getsize(path) / 1e6:,.0f}MB)")

if __name__ == "__main__":
    main()
