import copy, os, subprocess, sys
from pathlib import Path
import pytest
import torch
from model import Config, GPT
from chat import ROLES
from tokenizer import EOT, BPETokenizer

SRC = Path(__file__).resolve().parent.parent / "src"

# Tiny random models and data, so the whole suite runs on a laptop CPU in seconds, with no downloads or checkpoints.

@pytest.fixture
def tiny_model():
    def make(vocab=300, seq_len=32, n_kv_heads=None, seed=0):
        torch.manual_seed(seed)
        return GPT(Config(vocab_size=vocab, seq_len=seq_len, d_model=48, n_layers=2, n_heads=4, n_kv_heads=n_kv_heads)).eval()
    return make

@pytest.fixture(scope="session")
def tiny_text():
    words = "the cat sat on a mat while my dog ran far away from home and back again".split()
    lines = [" ".join(words[(i * 7 + j) % len(words)] for j in range(9)) for i in range(400)]
    return "\n".join(lines) + "\n"

@pytest.fixture(scope="session")
def bpe(tiny_text):
    return BPETokenizer.train(tiny_text, 300)

@pytest.fixture
def chat_tok(bpe):  # the tiny BPE plus the chat role tokens
    tok = copy.deepcopy(bpe)
    tok.add_special([EOT, *ROLES.values()])
    return tok

# Runs one of the project's scripts as the user would, in a temporary directory, and returns its output. Fails the
# test with the output if the script exits non-zero.
@pytest.fixture
def run_script(tmp_path):
    def run(script, *args):
        r = subprocess.run([sys.executable, str(SRC / script), *map(str, args)], cwd=tmp_path, capture_output=True,
                           text=True, env={**os.environ, "PYTHONPATH": str(SRC)}, timeout=300)
        assert r.returncode == 0, f"{script} failed:\n{r.stdout}\n{r.stderr}"
        return r.stdout
    return run
