# my-llm

A small GPT written from scratch in PyTorch, trained on Shakespeare and (as a trial) Wikipedia.
The model is the same recipe as Llama-style LLMs, at toy scale: RoPE positions, RMSNorm pre-norm,
SwiGLU feed-forward, causal multi-head attention via `scaled_dot_product_attention`, and tied
input/output embeddings. Runs on Apple Silicon (MPS), CUDA or CPU.

| File | What it does |
|---|---|
| `src/model.py` | The GPT: `Config`, attention, feed-forward, blocks, sampling |
| `src/tokenizer.py` | Character tokenizer and byte-level BPE (Hugging Face `tokenizers`) |
| `src/train.py` | Training loop: 90/10 train/val split, cosine LR, best-val checkpointing |
| `src/sample.py` | Generate text from a checkpoint |
| `src/get_complete_works.py` | Builds `shakespeare_complete.txt` from Project Gutenberg #100 |
| `src/get_wikipedia.py` | Builds a ~1% English Wikipedia text file from `wikimedia/wikipedia` |

`src/shakespeare.txt` (Tiny Shakespeare, 1.1MB) and `src/shakespeare_complete.txt` (complete works, 5.4MB)
are included; both are public domain.

## Usage

```sh
pip install -r requirements.txt
cd src
python train.py shakespeare.txt                                    # char model, 2,500 steps -> ckpt.pt
python train.py shakespeare_complete.txt --bpe 1024 --out bpe.pt   # byte-level BPE with a 1,024-token vocab
python sample.py bpe.pt --prompt "ROMEO:" --tokens 300
```

Model size flags: `--d-model`, `--layers`, `--heads`, `--lr`, `--dropout`. `--resume ckpt.pt` continues a run.

## Results

Defaults (d_model 384, 6 layers, 6 heads, ~10.6M params plus embeddings, dropout 0.2, 2,500 steps of
32 x 256 tokens). Bits per character is the comparable number across tokenizers.

| Data | Tokenizer | Val bits/char |
|---|---|---|
| Tiny Shakespeare | char | 2.064 |
| Tiny Shakespeare | BPE 1,024 | 2.129 |
| Complete works | char | 1.937 |
| Complete works | BPE 1,024 | **1.853** |
| 1% Wikipedia (stopped at step 750 of 7,000) | BPE 32,768, dropout 0 | 1.869 |

Without dropout the Tiny Shakespeare model memorises: train loss falls to 0.09 while val loss rises to 4.0.
A 57M-parameter model (d768, 8 layers) on the complete works overfit after ~1,500 steps (best 1.901 bits/char).
The Wikipedia trial needs more than 16GB of RAM as written: the whole corpus and the 32K-vocab logits
are held in memory at once.

## License

MIT; see [LICENSE](LICENSE). The Shakespeare texts are public domain.
