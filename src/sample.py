import argparse
import torch
from common import data_path, load_checkpoint, pick_device
from tokenizer import encode_prompt

def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("ckpt", nargs="?", default=data_path("ckpt.safetensors"))
    p.add_argument("--prompt", default="\n")
    p.add_argument("--tokens", type=int, default=500, help="how many tokens to generate (chars for a char model)")
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--top-k", type=int, default=50, help="sample only from the k likeliest tokens")
    p.add_argument("--repetition-penalty", type=float, default=1.0, help="> 1 discourages repeating recent tokens; try 1.1-1.2")
    args = p.parse_args(argv)

    model, tok, ckpt = load_checkpoint(args.ckpt)
    device = pick_device()
    model.to(device).eval()
    print(f"step {ckpt['step']}, val loss {ckpt['val']:.3f}\n")

    idx = torch.tensor([encode_prompt(tok, args.prompt)], device=device)
    out = model.generate(idx, args.tokens, temperature=args.temperature, top_k=args.top_k,
                         repetition_penalty=args.repetition_penalty)
    print(tok.decode(out[0].tolist()))

if __name__ == "__main__":
    main()
