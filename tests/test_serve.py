import copy, http.client, json, os, shutil, socket, struct, subprocess, sys, time, urllib.error, urllib.request
import pytest
import torch
import common
import serve
from chat import CALL, CHAT_TOKENS, ROLES, add_chat_tokens
from conftest import SRC, save_ckpt
from tokenizer import CharTokenizer, encode_prompt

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

# Tool calls: the call is collected, not shown, and chat_reply runs it and lets the model continue.

class Calls(Scripted):  # a different fixed list of ids for each generation, as the model writes a call then a reply
    def __init__(self, scripts):
        self.scripts = iter(scripts)

    def stream(self, idx, n, **kw):
        self.ids = next(self.scripts)
        return super().stream(idx, n, **kw)

def call_ids(tok, text, call):
    return tok.encode(text) + [tok.tok.token_to_id(CALL)] + tok.encode(call + "\n") + tok.encode("not run")

def run_stream_result(tok, ids, n=50):
    gen = serve.stream(Scripted(ids), tok, tok.encode("x"), n, 0.8, 50, 1.0)
    pieces = []
    while True:
        try:
            pieces.append(next(gen))
        except StopIteration as done:
            return pieces, done.value

def test_stream_collects_a_tool_call_without_showing_it(chat_tok):
    pieces, (text, call, used) = run_stream_result(chat_tok, call_ids(chat_tok, "Let me see.", "calculator(2 * 3)"))
    assert "".join(pieces) == text == "Let me see." and call == "calculator(2 * 3)"
    assert used < len(call_ids(chat_tok, "Let me see.", "calculator(2 * 3)"))  # stopped at the call's newline

def test_stream_returns_no_call_for_a_plain_reply(chat_tok):
    assert run_stream_result(chat_tok, chat_tok.encode("Hi") + [chat_tok.eot])[1][1] is None

def test_chat_reply_runs_the_call_and_continues(chat_tok):
    model = Calls([call_ids(chat_tok, "", "calculator(17 * 23)"), chat_tok.encode("391.") + [chat_tok.eot]])
    reply = "".join(serve.chat_reply(model, chat_tok, [{"role": "user", "content": "17 * 23?"}], 100, 50, 0.8, 50, 1.0))
    assert reply == " [calculator(17 * 23) = 391] 391."

def test_chat_reply_records_each_call_and_its_exact_result(chat_tok):
    model = Calls([call_ids(chat_tok, "", "calculator(2 ** 10)"), chat_tok.encode("1024.") + [chat_tok.eot]])
    calls = []
    reply = "".join(serve.chat_reply(model, chat_tok, [{"role": "user", "content": "?"}], 100, 50, 0.8, 50, 1.0, calls=calls))
    assert calls == [{"call": "calculator(2 ** 10)", "result": "1024"}] and reply.endswith("1024.")

def test_chat_reply_stops_after_max_calls(chat_tok, monkeypatch):
    monkeypatch.setattr(serve, "MAX_CALLS", 2)
    model = Calls([call_ids(chat_tok, "", "calculator(1 + 1)")] * 5)
    reply = "".join(serve.chat_reply(model, chat_tok, [{"role": "user", "content": "again"}], 100, 1000, 0.8, 50, 1.0))
    assert reply.count("= 2]") == 2

def test_chat_reply_stops_when_the_token_budget_is_spent(chat_tok):
    script = call_ids(chat_tok, "", "calculator(1 + 1)")
    model = Calls([script] * 5)
    used = len(script) - len(chat_tok.encode("not run"))
    reply = "".join(serve.chat_reply(model, chat_tok, [{"role": "user", "content": "again"}], 100, used, 0.8, 50, 1.0))
    assert reply == ""  # the call used the whole budget: no room to run it and reply

# Over HTTP.

@pytest.fixture(scope="module")
def server(tmp_path_factory, bpe):
    d = tmp_path_factory.mktemp("serve")
    torch.manual_seed(0)
    from model import Config, GPT
    model = GPT(Config(vocab_size=bpe.vocab_size, seq_len=64, d_model=48, n_layers=2, n_heads=4))
    save_ckpt(model, d / "base.pt", bpe, step=1)
    tok = copy.deepcopy(bpe)
    add_chat_tokens(model, tok)
    save_ckpt(model, d / "chat.pt", tok, step=2, val=4.0, chat=True, base="base.pt")
    shutil.copy(d / "base.pt", d / "my run.pt")  # a name the page must URL-encode
    (d / "broken.safetensors").write_bytes(b"not a checkpoint")  # fails to load
    with socket.socket() as s:  # a free port
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    proc = subprocess.Popen([sys.executable, str(SRC / "serve.py"), d / "base.pt", d / "chat.pt", d / "my run.pt", d / "broken.safetensors",
                             "--port", str(port), "--log", d / "generations.jsonl"],
                            env={**os.environ, "PYTHONPATH": str(SRC)}, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            text=True)
    url = f"http://127.0.0.1:{port}"
    SERVER_LOG.append(d / "generations.jsonl")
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

SERVER_LOG = []  # the server fixture's --log file

def get(url):
    with urllib.request.urlopen(url, timeout=30) as r:
        return r.status, r.read().decode()

def post(url, body):
    req = urllib.request.Request(url, data=json.dumps(body).encode(), method="POST",
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            return r.status, r.read().decode()
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())["error"]

def test_page_and_checkpoint_list(server):
    status, page = get(server + "/")
    assert status == 200 and "<title>my-llm</title>" in page
    listing = json.loads(get(server + "/api/checkpoints")[1])
    assert listing["checkpoints"] == ["base.pt", "chat.pt", "my run.pt", "broken.safetensors"]
    assert listing["tools"] == ["calculator"] and listing["rag"] is None  # what the page shows a chat model can use
    assert 'id="tools"' in page

def test_info(server):
    base, chat = (json.loads(get(f"{server}/api/info/{n}")[1]) for n in ("base.pt", "chat.pt"))
    assert (base["chat"], chat["chat"]) == (False, True)
    assert (base["tools"], chat["tools"]) == (False, True)  # chat.pt has the tool-call token
    assert chat["vocab"] == base["vocab"] + len(CHAT_TOKENS) - 1 and chat["base"] == "base.pt"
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

def test_chat_takes_earlier_tool_calls_and_results(server):
    # The page sends a reply's calls back as an assistant message with its tool_call and the tool's result.
    msgs = [{"role": "user", "content": "17 * 23?"}, {"role": "assistant", "content": "", "tool_call": "calculator(17 * 23)"},
            {"role": "tool", "content": "391"}, {"role": "assistant", "content": "391."}, {"role": "user", "content": "x2?"}]
    assert post(server + "/api/chat", {"checkpoint": "chat.pt", "messages": msgs, "tokens": 8})[0] == 200

@pytest.mark.parametrize("path,body,code", [
    ("/api/generate", {"checkpoint": "nope.pt"}, 404),
    ("/api/generate", {"prompt": "no checkpoint named"}, 400),
    ("/api/chat", {"checkpoint": "chat.pt", "messages": [{"role": "bot", "content": "hi"}]}, 400),
    ("/api/chat", {"checkpoint": "chat.pt", "messages": []}, 400),
    ("/api/nothing", {}, 404),
    ("/api/generate", {"checkpoint": "base.pt", "tokens": 1e999}, 400),   # int(inf) raised OverflowError (finding 6)
    ("/api/generate", {"checkpoint": "base.pt", "top_k": -1e999}, 400),
])
def test_bad_requests_are_rejected(server, path, body, code):
    assert post(server + path, body)[0] == code

def raw(server, request):  # sends bytes as-is and returns the whole response, for what urllib would tidy away
    host, port = server.removeprefix("http://").split(":")
    with socket.create_connection((host, int(port)), timeout=30) as s:
        s.sendall(request)
        s.shutdown(socket.SHUT_WR)
        out = b""
        while chunk := s.recv(65536):
            out += chunk
    return out

def test_streamed_reply_is_valid_http_1_1_chunked(server):
    # Chunked encoding is only defined for HTTP/1.1; Chromium shows the chunk framing in an HTTP/1.0 reply (finding 2).
    body = json.dumps({"checkpoint": "base.pt", "prompt": "the cat", "tokens": 5}).encode()
    out = raw(server, b"POST /api/generate HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nConnection: close\r\nContent-Length: %d\r\n\r\n%s" % (len(body), body))
    head, payload = out.split(b"\r\n\r\n", 1)
    assert head.startswith(b"HTTP/1.1 200") and b"Transfer-Encoding: chunked" in head
    assert payload.endswith(b"0\r\n\r\n")

def test_keep_alive_connection_serves_several_requests(server):
    # With HTTP/1.1 a browser reuses connections, so every reply must be framed and every request body consumed,
    # including one sent to an unknown path.
    host, port = server.removeprefix("http://").split(":")
    c = http.client.HTTPConnection(host, int(port), timeout=30)
    for method, path, body in [("POST", "/api/nothing", b'{"junk": 1}'), ("GET", "/api/checkpoints", None),
                               ("POST", "/api/generate", b'{"checkpoint": "base.pt", "tokens": 3}'),
                               ("GET", "/api/info/base.pt", None)]:
        c.request(method, path, body=body, headers={"Content-Type": "application/json"} if body else {})
        r = c.getresponse()
        r.read()
        assert r.status == (404 if path == "/api/nothing" else 200)
    c.close()

def test_info_url_decodes_the_checkpoint_name(server):
    status, info = get(server + "/api/info/my%20run.pt")  # what encodeURIComponent sends (finding 7)
    assert status == 200 and json.loads(info)["step"] == 1

def test_malformed_requests_get_an_error_reply(server):
    # log_message read self.path before it was set, so a bad request line dropped the connection (finding 5).
    assert b" 400 " in raw(server, b"NOT A VALID REQUEST LINE\r\n\r\n").split(b"\r\n")[0]
    deep = b"[" * 100_000  # deeper than json can parse: RecursionError (finding 6)
    out = raw(server, b"POST /api/generate HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nConnection: close\r\nContent-Length: %d\r\n\r\n%s" % (len(deep), deep))
    assert out.startswith(b"HTTP/1.1 400")


def test_unknown_get_path_is_404(server):
    with pytest.raises(urllib.error.HTTPError) as e:
        get(server + "/api/nothing")
    assert e.value.code == 404

def test_bad_content_length_is_rejected(server):
    out = raw(server, b"POST /api/generate HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: abc\r\n\r\n")
    assert out.startswith(b"HTTP/1.1 400")

def test_client_leaving_mid_stream_frees_the_server(server):
    # The browser's Stop button drops the connection while tokens are still streaming: the server must stop writing
    # and release the model lock, or every later request would hang.
    host, port = server.removeprefix("http://").split(":")
    body = json.dumps({"checkpoint": "base.pt", "prompt": "the cat", "tokens": 2000}).encode()
    s = socket.create_connection((host, int(port)), timeout=30)
    s.sendall(b"POST /api/generate HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: %d\r\n\r\n%s" % (len(body), body))
    assert s.recv(64).startswith(b"HTTP/1.1 200")  # streaming has started
    s.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))  # close with a reset, as a dropped tab
    s.close()
    start = time.time()
    assert post(server + "/api/generate", {"checkpoint": "base.pt", "tokens": 3})[0] == 200
    assert time.time() - start < 20

def test_prompt_drops_characters_a_char_model_never_saw():
    tok = CharTokenizer(list("\nabc"))
    assert encode_prompt(tok, "a?b!c") == tok.encode("abc")
    assert encode_prompt(tok, "???") == tok.encode("\n")  # nothing left: start from a newline

def test_main_exits_when_there_are_no_checkpoints(tmp_path, monkeypatch):
    monkeypatch.setattr(common, "DATA", str(tmp_path))  # an empty directory, not data/ (which has checkpoints locally)
    monkeypatch.setattr(serve, "CKPTS", {})
    monkeypatch.setattr(sys, "argv", ["serve.py"])
    with pytest.raises(SystemExit, match="no checkpoints found"):
        serve.main()


# Review 3: load failures get a reply, and only this machine's pages can use the server.

def test_a_checkpoint_that_fails_to_load_gets_an_error_reply(server):
    with pytest.raises(urllib.error.HTTPError) as e:
        get(server + "/api/info/broken.safetensors")
    assert e.value.code == 500 and "can't load broken.safetensors" in json.loads(e.value.read())["error"]
    status, error = post(server + "/api/generate", {"checkpoint": "broken.safetensors", "tokens": 3})
    assert status == 500 and "can't load" in error
    assert post(server + "/api/generate", {"checkpoint": "base.pt", "tokens": 3})[0] == 200  # still serving

def test_requests_naming_another_host_are_refused(server):
    host, port = server.removeprefix("http://").split(":")
    for request in (b"GET /api/checkpoints HTTP/1.1\r\nHost: evil.example:%s\r\nConnection: close\r\n\r\n" % port.encode(),
                    b"POST /api/generate HTTP/1.1\r\nHost: evil.example\r\nContent-Type: application/json\r\n"
                    b"Connection: close\r\nContent-Length: 2\r\n\r\n{}"):
        assert raw(server, request).startswith(b"HTTP/1.1 403")
    for name in (b"localhost", b"127.0.0.1", b"[::1]"):
        assert raw(server, b"GET /api/checkpoints HTTP/1.1\r\nHost: %s:%s\r\nConnection: close\r\n\r\n"
                   % (name, port.encode())).startswith(b"HTTP/1.1 200")

def test_a_form_post_cannot_start_a_generation(server):
    body = json.dumps({"checkpoint": "base.pt", "tokens": 3}).encode()
    req = urllib.request.Request(server + "/api/generate", data=body, method="POST",
                                 headers={"Content-Type": "text/plain"})  # what a cross-site form can send
    with pytest.raises(urllib.error.HTTPError) as e:
        urllib.request.urlopen(req, timeout=30)
    assert e.value.code == 415

def test_serving_the_network_accepts_any_host(tmp_path, no_server):
    (tmp_path / "a.pt").touch()
    serve.main([str(tmp_path / "a.pt"), "--host", "0.0.0.0"])
    assert serve.local_only is False
    serve.main([str(tmp_path / "a.pt")])
    assert serve.local_only is True


# --log: one line of JSON per generation, readable only by its owner.

def logged():
    return [json.loads(line) for line in SERVER_LOG[0].read_text().splitlines()]

def test_log_records_the_question_reply_and_settings(server):
    before = len(logged())
    msgs = [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "hi"}, {"role": "assistant", "content": "Hello."},
            {"role": "user", "content": "what is 2 + 2?"}]
    status, reply = post(server + "/api/chat", {"checkpoint": "chat.pt", "messages": msgs, "tokens": 8, "temperature": 0.5})
    req = urllib.request.Request(server + "/api/generate", method="POST", headers={"Content-Type": "application/json",
                                 "X-Forwarded-For": "203.0.113.7"},
                                 data=json.dumps({"checkpoint": "base.pt", "prompt": "the cat", "tokens": 4}).encode())
    with urllib.request.urlopen(req, timeout=60) as r:
        completion = r.read().decode()
    chat, gen = logged()[before:]
    assert (chat["endpoint"], chat["checkpoint"], chat["question"], chat["turns"], chat["system"]) == \
           ("chat", "chat.pt", "what is 2 + 2?", 4, "Be brief.")
    assert chat["reply"] == reply and chat["tool_calls"] == [] and chat["stopped"] is False
    assert (chat["tokens"], chat["temperature"], chat["client"], chat["forwarded_for"]) == (8, 0.5, "127.0.0.1", None)
    assert (gen["endpoint"], gen["prompt"], gen["reply"], gen["forwarded_for"]) == ("generate", "the cat", completion, "203.0.113.7")
    assert os.stat(SERVER_LOG[0]).st_mode & 0o077 == 0  # questions are private

def test_rejected_requests_are_not_logged(server):
    before = len(logged())
    post(server + "/api/chat", {"checkpoint": "base.pt", "messages": [{"role": "user", "content": "hi"}]})
    assert len(logged()) == before


# Link previews: the page names a summary and an image, absolute with --public-url, which apps such as WhatsApp need.

def test_page_has_a_link_preview_and_serves_its_image(server):
    page = get(server + "/")[1]
    assert 'property="og:title"' in page and 'property="og:image" content="/og.png"' in page
    with urllib.request.urlopen(server + "/og.png", timeout=30) as r:
        assert r.headers["Content-Type"] == "image/png" and r.read().startswith(b"\x89PNG")

def test_public_url_makes_the_preview_absolute(tmp_path, no_server, monkeypatch):
    (tmp_path / "a.pt").touch()
    monkeypatch.setattr(serve, "public_url", "")
    serve.main([str(tmp_path / "a.pt"), "--public-url", "https://llm.example.com/"])
    page = serve.page().decode()
    assert 'property="og:image" content="https://llm.example.com/og.png"' in page
    assert 'property="og:url" content="https://llm.example.com/"' in page
    serve.main([str(tmp_path / "a.pt"), "--public-url", 'https://x"><script>'])
    assert "<script>" not in serve.page().decode().split("<style>")[0]  # escaped into the attribute
