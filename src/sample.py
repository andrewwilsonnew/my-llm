import argparse
import torch
from model import Config, GPT
from tokenizer import from_checkpoint

p = argparse.ArgumentParser()
p.add_argument("ckpt", nargs="?", default="ckpt.pt")
p.add_argument("--prompt", default="\n")
p.add_argument("--tokens", type=int, default=500, help="how many tokens to generate (chars for a char model)")
p.add_argument("--temperature", type=float, default=0.8)
p.add_argument("--repetition-penalty", type=float, default=1.0, help="> 1 discourages repeating recent tokens; try 1.1-1.2")
args = p.parse_args()

ckpt = torch.load(args.ckpt)
tok = from_checkpoint(ckpt)
device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
model = GPT(Config(**ckpt["cfg"])).to(device).eval()
model.load_state_dict(ckpt["model"])
print(f"step {ckpt['step']}, val loss {ckpt['val']:.3f}\n")

idx = torch.tensor([tok.encode(args.prompt)], device=device)
out = model.generate(idx, args.tokens, temperature=args.temperature, repetition_penalty=args.repetition_penalty)
print(tok.decode(out[0].tolist()))
