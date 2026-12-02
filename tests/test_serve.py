import copy, json, os, socket, subprocess, sys, time, urllib.error, urllib.request
from dataclasses import asdict
import pytest
import torch
import serve
from chat import ROLES, add_chat_tokens
from conftest import SRC

# The web server, two ways: stream()'s stopping and character handling with a scripted fake model, and the real
# serve.py over HTTP with two tiny checkpoints (a base model and a chat model).

class Scripted:  # stands in for GPT: "generates" a fixed list of token ids
    def __init__(self, ids):
        self.ids = ids

    def stream(self, idx, n, **kw):
        for t in self.ids[:n]:
            yield torch.tensor([[t]])

def run_stream(tok, ids, n=50):
    return list(serve.stream(Scripted(ids), tok, tok.encode("x"), n, 0.8, 50, 1.0))

def test_stream_stops_at_eot(chat_tok):
    pieces = run_stream(chat_tok, chat_tok.encode("Hello") + [chat_tok.eot] + chat_tok.encode(" never shown"))
    assert "".join(pieces) == "Hello"

def test_stream_stops_when_the_model_starts_the_users_turn(chat_tok):
    user = chat_tok.tok.token_to_id(ROLES["user"])
    assert "".join(run_stream(chat_tok, chat_tok.encode("Sure.") + [user] + chat_tok.encode("thanks"))) == "Sure."

def test_stream_never_sends_half_a_character(chat_tok):
    ids = chat_tok.encode("café ☕")  # é and ☕ are several byte-level tokens each with this tiny ASCII-trained BPE
    assert len(ids) > len("café ☕")
    pieces = run_stream(chat_tok, ids)
    assert "".join(pieces) == "café ☕" and not any("�" in p for p in pieces)

# Over HTTP.

@pytest.fixture(scope="module")
def server(tmp_path_factory, bpe):
    d = tmp_path_factory.mktemp("serve")
    torch.manual_seed(0)
    from model import Config, GPT
    model = GPT(Config(vocab_size=bpe.vocab_size, seq_len=64, d_model=48, n_layers=2, n_heads=4))
    torch.save({"model": model.state_dict(), "cfg": asdict(model.cfg), "tokenizer": bpe.state(), "step": 1, "val": 5.0},
               d / "base.pt")
    tok = copy.deepcopy(bpe)
    add_chat_tokens(model, tok)
    torch.save({"model": model.state_dict(), "cfg": asdict(model.cfg), "tokenizer": tok.state(), "step": 2, "val": 4.0,
                "chat": True, "base": "base.pt"}, d / "chat.pt")
    with socket.socket() as s:  # a free port
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    proc = subprocess.Popen([sys.executable, str(SRC / "serve.py"), d / "base.pt", d / "chat.pt", "--port", str(port)],
                            env={**os.environ, "PYTHONPATH": str(SRC)}, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            text=True)
    url = f"http://127.0.0.1:{port}"
    for _ in range(120):  # startup imports torch; give it up to a minute
        try:
            urllib.request.urlopen(url + "/api/checkpoints", timeout=1)
            break
        except OSError:
            if proc.poll() is not None:
                pytest.fail(f"serve.py exited:\n{proc.stdout.read()}")
            time.sleep(0.5)
    yield url
    proc.terminate()
    proc.wait(timeout=10)

def get(url):
    with urllib.request.urlopen(url, timeout=30) as r:
        return r.status, r.read().decode()

def post(url, body):
    req = urllib.request.Request(url, data=json.dumps(body).encode(), method="POST")
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            return r.status, r.read().decode()
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())["error"]

def test_page_and_checkpoint_list(server):
    status, page = get(server + "/")
    assert status == 200 and "<title>my-llm</title>" in page
    assert json.loads(get(server + "/api/checkpoints")[1])["checkpoints"] == ["base.pt", "chat.pt"]

def test_info(server):
    base, chat = (json.loads(get(f"{server}/api/info/{n}")[1]) for n in ("base.pt", "chat.pt"))
    assert (base["chat"], chat["chat"]) == (False, True)
    assert chat["vocab"] == base["vocab"] + len(ROLES) and chat["base"] == "base.pt"
    with pytest.raises(urllib.error.HTTPError) as e:
        get(server + "/api/info/nope.pt")
    assert e.value.code == 404

def test_generate_streams_text(server):
    status, text = post(server + "/api/generate", {"checkpoint": "base.pt", "prompt": "the cat", "tokens": 12,
                                                   "repetition_penalty": 1.1})
    assert status == 200 and 0 < len(text) <= 12 * 20  # at most 12 tokens' worth (a token here is a few chars)

def test_chat_replies_only_with_a_chat_checkpoint(server):
    msgs = [{"role": "user", "content": "hi"}]
    assert post(server + "/api/chat", {"checkpoint": "chat.pt", "messages": msgs, "tokens": 8})[0] == 200
    status, error = post(server + "/api/chat", {"checkpoint": "base.pt", "messages": msgs})
    assert status == 400 and "not a chat checkpoint" in error

@pytest.mark.parametrize("path,body,code", [
    ("/api/generate", {"checkpoint": "nope.pt"}, 404),
    ("/api/generate", {"prompt": "no checkpoint named"}, 400),
    ("/api/chat", {"checkpoint": "chat.pt", "messages": [{"role": "bot", "content": "hi"}]}, 400),
    ("/api/chat", {"checkpoint": "chat.pt", "messages": []}, 400),
    ("/api/nothing", {}, 404),
])
def test_bad_requests_are_rejected(server, path, body, code):
    assert post(server + path, body)[0] == code
