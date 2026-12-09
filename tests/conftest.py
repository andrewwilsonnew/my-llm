import copy, importlib
from dataclasses import asdict
import common
from pathlib import Path
import pytest
import torch
from model import Config, GPT
from chat import CHAT_TOKENS
from tokenizer import BPETokenizer

SRC = Path(__file__).resolve().parent.parent / "src"

# Saves a model as a .pt checkpoint the way the scripts do, with its tokenizer (if given) and any other fields.
def save_ckpt(model, path, tok=None, step=0, val=5.0, **fields):
    torch.save({"model": model.state_dict(), "cfg": asdict(model.cfg), "step": step, "val": val,
                **({"tokenizer": tok.state()} if tok else {}), **fields}, path)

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
def chat_tok(bpe):  # the tiny BPE plus the chat role and tool-call tokens
    tok = copy.deepcopy(bpe)
    tok.add_special(CHAT_TOKENS)
    return tok

# A one-conversation get_wiki_data.py mix in data/, for the scripts that add to it (get_rag_data.py, get_python_data.py).
def wiki_mix(data):
    import json
    for name in ("train", "val"):
        (data / f"wiki_{name}.jsonl").write_text(
            json.dumps({"messages": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "Hello."}]}) + "\n")

# serve.main() with a server that returns at once instead of serving forever, so a test can call main() and then look
# at what it set up.
@pytest.fixture
def no_server(monkeypatch):
    import serve
    monkeypatch.setattr(serve, "CKPTS", {})
    monkeypatch.setattr(serve, "ThreadingHTTPServer", lambda *a: type("NoServer", (), {"serve_forever": lambda s: None})())

# Runs one of the project's scripts as the user would, from a temporary directory, by calling its main() with the
# arguments, and returns what it printed. In-process rather than a new Python per run: no torch start-up each time.
# Its data/ folder (default paths, downloads) is tmp_path/data, apart from the working directory.
@pytest.fixture
def run_script(tmp_path, monkeypatch, capsys):
    (tmp_path / "data").mkdir()
    monkeypatch.setattr(common, "DATA", str(tmp_path / "data"))
    def run(script, *args):
        monkeypatch.chdir(tmp_path)
        precision = torch.get_float32_matmul_precision()  # speed_setup() sets it for the whole process
        try:
            importlib.import_module(script.removesuffix(".py")).main([str(a) for a in args])
        finally:
            torch.set_float32_matmul_precision(precision)
        return capsys.readouterr().out
    return run
