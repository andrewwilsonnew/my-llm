import argparse, glob, html, json, os, threading, time
from urllib.parse import unquote
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import torch
from common import data_path, load_checkpoint, pick_device
from chat import CALL, ROLES, chat_prompt, role_ids
from tokenizer import encode_prompt
from tools import TOOLS, run_tool
from mcp_tools.client import connect
from rag.prompt import passages, query as search_query

# A web page for sampling from trained checkpoints. Standard library only: one HTML page plus a JSON API,
# with generated text streamed back to the browser token by token as a chunked plain-text response.
HERE = os.path.dirname(os.path.abspath(__file__))
CKPTS = {}  # name -> path, filled from the command line in main()
device = pick_device()
rag_collection = None  # with --rag: the Chroma collection, shown on the page
retrieve = None  # with --rag: a function from a question to the passages to answer it from, or "" when none fit
lock = threading.Lock()  # one generation at a time: they share the device, and only one model is kept loaded
loaded = {}  # name -> (model, tokenizer, info); holds a single entry so big checkpoints don't pile up in memory
# Bound to localhost, requests must name it as their Host: a web page in the browser can then neither drive the server
# nor, by pointing its own domain at 127.0.0.1 (DNS rebinding), read its replies. main() lifts this for --host.
LOCAL_HOSTS = {"localhost", "127.0.0.1", "::1"}
local_only = True
public_url = ""  # with --public-url: the address people open the page at, for link previews
log_file = None  # with --log: an open file that each generation is appended to as a line of JSON

def load(name):
    if name not in loaded:
        loaded.clear()
        model, tok, ckpt = load_checkpoint(CKPTS[name])
        info = {"step": ckpt["step"], "val": ckpt["val"], "tokenizer": ckpt.get("tokenizer", {"kind": "char"})["kind"],
                "vocab": tok.vocab_size, "params": sum(p.numel() for p in model.parameters()),
                "chat": bool(ckpt.get("chat")), "tools": has_tools(tok), "base": ckpt.get("base"), **ckpt["cfg"]}
        loaded[name] = (model.to(device).eval(), tok, info)
    return loaded[name]


# Yields the new text as it is generated. Decodes the whole continuation each step and emits what was added,
# because a byte-level BPE token can be half of a multi-byte character; that shows up as a trailing U+FFFD,
# which is held back until the next token completes it. Stops at EOT (the model ended the document or its reply)
# and, for a chat model, at a role marker (it started writing the user's next turn itself). Those stop tokens are
# exempt from the repetition penalty: a chat prompt always holds role markers, and earlier replies end in EOT, so
# penalising them would make the model less and less likely to end its reply as a conversation grows.
# A chat model may instead write the CALL token: what follows, up to the end of its line, is a tool call, which is
# collected rather than shown. Returns (the text written, the call or None, how many tokens were generated).
# penalise_prompt=False confines the repetition penalty to the tokens written here (see chat_reply).
def stream(model, tok, ids, n, temperature, top_k, repetition_penalty, penalise_prompt=True):
    call_id = tok.tok.token_to_id(CALL) if hasattr(tok, "tok") else None
    stop = ({tok.eot} | (role_ids(tok) if hasattr(tok, "tok") else set())) - {None}
    idx = torch.tensor([ids], device=device)
    sent, new, call, used = "", [], None, 0
    for i, nxt in enumerate(model.stream(idx, n, temperature=temperature, top_k=top_k,  # KV-cached
                                         repetition_penalty=repetition_penalty, no_penalty_ids=(stop | {call_id}) - {None},
                                         penalise_prompt=penalise_prompt)):
        used = i + 1
        if nxt.item() in stop:
            break
        if call is not None:
            call.append(nxt.item())
            if "\n" in tok.decode(call):
                break
            continue
        if nxt.item() == call_id:
            call = []
            continue
        new.append(nxt.item())
        text = tok.decode(new)
        if text.endswith("�") and i < n - 1:
            continue
        if len(text) > len(sent):
            yield text[len(sent):]
            sent = text
    return tok.decode(new), None if call is None else tok.decode(call).strip(), used

# A chat reply, streamed, running the tools it calls: each call and its result are shown in brackets, added to the
# conversation as an assistant message and a tool message, and the model continues from there. At most MAX_CALLS
# calls and n tokens in all, so a model that keeps calling can't run forever.
# Its repetition penalty applies to the reply's own tokens only: penalising the prompt's too stopped chat_wiki copying
# from what a tool returned (Wikipedia openings quoted, of 40, fell from 28 to 19 at 1.1 and to 3 at 1.3), while
# penalising the reply alone stopped its loops just as well (7 of 40 open-ended replies looped with no penalty, none
# at 1.1) and kept the quoting (27).
MAX_CALLS = 5

def has_tools(tok):  # a model fine-tuned for tools has the call token (chat.py); others can't encode a tool message
    return hasattr(tok, "tok") and tok.tok.token_to_id(CALL) is not None

# Retrieval (--rag), before the model writes anything: the passages that best match the user's last message are
# added as if the model had searched for them, an assistant call search( question) and a tool message holding the
# passages, "source: text". That is the shape a tool-using model was fine-tuned to answer from (chat_wiki quotes
# what wikipedia returns). A model without tool tokens gets them as a system message instead. Either way the page
# shows them in brackets, like a tool call, and sends them back with the history. Nothing is added when no passage
# is near enough to the question.
def with_passages(tok, convo, found):
    query = search_query(convo[-1]["content"])
    if has_tools(tok):
        convo = convo + [{"role": "assistant", "content": "", "tool_call": f"search( {query})"},
                         {"role": "tool", "content": found}]
    else:
        convo = convo[:-1] + [{"role": "system", "content": f"Passages that may help:\n{found}"}, convo[-1]]
    return convo, f"search({query})"

# calls, if given, collects each tool call and its exact result, {"call", "result"}, retrieval's search included.
def chat_reply(model, tok, messages, room, n, *sampling, calls=None):
    calls = [] if calls is None else calls
    convo = list(messages)
    if not has_tools(tok):  # tool calls and results in the history (from another model, or retrieval) as plain chat
        convo = [{"role": m["role"], "content": m["content"]} for m in convo if m["role"] != "tool"]
    if retrieve and (found := retrieve(convo[-1]["content"])):
        convo, search = with_passages(tok, convo, found)
        calls.append({"call": search, "result": found})
        yield f" [{search} = {found}] "
    for made in range(MAX_CALLS + 1):
        text, call, used = yield from stream(model, tok, chat_prompt(tok, convo, room), n, *sampling, penalise_prompt=False)
        n -= used
        if call is None or made == MAX_CALLS or n <= 0:
            return
        result = run_tool(call)
        calls.append({"call": call, "result": result})
        # Shown with square brackets made round: the page reads a result as ending at the first "]" (a printed list
        # would end it early). The model is given the result exactly.
        yield f" [{call} = {result.replace('[', '(').replace(']', ')')}] "
        convo += [{"role": "assistant", "content": text, "tool_call": call}, {"role": "tool", "content": result}]

# The page, with its link preview's URL and image made absolute when --public-url is given: WhatsApp and most other
# apps that unfurl a link ignore a relative og:image. Read per request, so editing index.html needs no restart.
def page():
    doc = open(os.path.join(HERE, "web", "index.html"), "rb").read()
    if public_url:
        doc = doc.replace(b'content="/og.png"', f'content="{public_url}/og.png"'.encode())
        doc = doc.replace(b'property="og:url" content="/"', f'property="og:url" content="{public_url}/"'.encode())
    return doc

class Handler(BaseHTTPRequestHandler):
    # Chunked transfer encoding (how generations stream) is only defined for HTTP/1.1. The default, HTTP/1.0, made the
    # framing invalid, and Chromium browsers then show the chunk sizes in the text. Every non-streamed reply sets
    # Content-Length, so keep-alive connections stay well-framed.
    protocol_version = "HTTP/1.1"

    def send(self, code, body, kind="application/json"):
        body = body if isinstance(body, bytes) else json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def host_ok(self):  # sends 403 and returns False for a Host that isn't this machine, while local-only
        host = self.headers.get("Host", "")
        host = host[1:host.find("]")] if host.startswith("[") else host.rsplit(":", 1)[0]
        if local_only and host not in LOCAL_HOSTS:
            self.send(403, {"error": "this server only answers requests for localhost"})
            return False
        return True

    # load(name), or None after a 500 that says why the checkpoint can't be loaded (a truncated or foreign file).
    def load_or_fail(self, name):
        try:
            return load(name)
        except (Exception, SystemExit) as e:
            self.send(500, {"error": f"can't load {name}: {e}"})

    def do_GET(self):
        if not self.host_ok():
            return
        if self.path == "/":
            self.send(200, page(), "text/html; charset=utf-8")
        elif self.path == "/og.png":  # the link preview's image
            self.send(200, open(os.path.join(HERE, "web", "og.png"), "rb").read(), "image/png")
        elif self.path == "/api/checkpoints":
            self.send(200, {"checkpoints": list(CKPTS), "device": device, "tools": list(TOOLS), "rag": rag_collection})
        elif self.path.startswith("/api/info/"):
            name = unquote(self.path[len("/api/info/"):])  # the page sends encodeURIComponent(name)
            if name not in CKPTS:
                return self.send(404, {"error": "unknown checkpoint"})
            with lock:
                if m := self.load_or_fail(name):
                    self.send(200, m[2])
        else:
            self.send(404, {"error": "not found"})

    # /api/generate continues {"prompt"}; /api/chat replies to {"messages": [{"role", "content"}, ...]} with a chat
    # checkpoint from finetune.py, running any tool it calls. Both stream the new text back.
    def do_POST(self):
        try:  # read the whole body first: on a kept-alive connection, unread bytes would be taken as the next request
            body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
        except ValueError:
            self.close_connection = True
            return self.send(400, {"error": "bad request"})
        if not self.host_ok():
            return
        if self.path not in ("/api/generate", "/api/chat"):
            return self.send(404, {"error": "not found"})
        # A JSON content type: a page from another site can't send one here without the server's permission (CORS),
        # which it never gives, while a plain form post could otherwise start a generation.
        if self.headers.get_content_type() != "application/json":
            return self.send(415, {"error": "send JSON with Content-Type: application/json"})
        try:
            req = json.loads(body)
            name, prompt = req["checkpoint"], str(req.get("prompt", ""))
            messages = [{"role": m["role"], "content": str(m["content"]),
                         **({"tool_call": str(m["tool_call"])} if m.get("tool_call") else {})}
                        for m in req.get("messages", [])]
            if self.path == "/api/chat" and (not messages or any(m["role"] not in ROLES for m in messages)):
                raise ValueError("messages")
            n = max(1, min(int(req.get("tokens", 300)), 2000))
            temperature = max(0.05, min(float(req.get("temperature", 0.8)), 2.0))  # 0 would divide by zero
            top_k = max(1, int(req.get("top_k", 50)))
            repetition_penalty = max(1.0, min(float(req.get("repetition_penalty", 1.0)), 2.0))
        except (ValueError, KeyError, TypeError, OverflowError, RecursionError):  # e.g. "tokens": 1e999 -> int(inf)
            return self.send(400, {"error": "bad request"})
        if name not in CKPTS:
            return self.send(404, {"error": "unknown checkpoint"})
        with lock:
            if not (m := self.load_or_fail(name)):
                return
            model, tok, info = m
            if self.path == "/api/chat" and not info["chat"]:
                return self.send(400, {"error": "not a chat checkpoint; fine-tune one with finetune.py"})
            # A chat keeps room for the reply (up to a quarter of the context) and drops its oldest turns to fit.
            room = model.cfg.seq_len - min(n, model.cfg.seq_len // 4)
            sampling = (temperature, top_k, repetition_penalty)
            calls, shown, start, stopped = [], [], time.time(), False
            if self.path == "/api/chat":
                pieces = chat_reply(model, tok, messages, room, n, *sampling, calls=calls)
            else:
                pieces = stream(model, tok, encode_prompt(tok, prompt), n, *sampling)
            self.send_response(200)
            self.send_header("Content-Type", "text/plain; charset=utf-8")
            self.send_header("Transfer-Encoding", "chunked")
            self.send_header("X-Accel-Buffering", "no")
            self.end_headers()
            try:
                for piece in pieces:
                    shown.append(piece)
                    data = piece.encode()
                    self.wfile.write(b"%x\r\n%s\r\n" % (len(data), data))
                    self.wfile.flush()
                self.wfile.write(b"0\r\n\r\n")
            except (BrokenPipeError, ConnectionResetError):
                self.close_connection = True  # the browser pressed Stop; free the lock for the next request
                stopped = True
            if log_file:
                self.log_generation(req, messages, prompt, "".join(shown), calls, stopped, time.time() - start)

    # One line of JSON per generation, for --log: who asked (the proxy's X-Forwarded-For too, since behind a reverse
    # proxy every request comes from 127.0.0.1), what they asked (a chat's last message: the page sends the whole
    # history each time, so earlier turns are in earlier lines), the reply as the page showed it (tool calls in
    # brackets), and each call with its exact result. Written under the generation lock, so lines never interleave.
    def log_generation(self, req, messages, prompt, reply, calls, stopped, seconds):
        record = {"time": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "client": self.client_address[0],
                  "forwarded_for": self.headers.get("X-Forwarded-For"), "checkpoint": req["checkpoint"],
                  "endpoint": self.path.removeprefix("/api/"),
                  **({"question": messages[-1]["content"], "turns": len(messages),
                      "system": next((m["content"] for m in messages if m["role"] == "system"), None)}
                     if self.path == "/api/chat" else {"prompt": prompt}),
                  "reply": reply, "tool_calls": calls, "stopped": stopped, "seconds": round(seconds, 2),
                  **{k: req[k] for k in ("tokens", "temperature", "top_k", "repetition_penalty") if k in req}}
        try:
            log_file.write(json.dumps(record, ensure_ascii=False) + "\n")
            log_file.flush()
        except (OSError, ValueError) as e:  # a full disk mustn't take the server down
            print(f"--log: can't write: {e}", flush=True)

    def log_message(self, fmt, *a):
        if not getattr(self, "path", "").startswith("/api/info"):  # path is unset for a malformed request line
            super().log_message(fmt, *a)

def start_rag(args):
    global retrieve, rag_collection
    from rag.embed import Embedder  # loaded only for --rag: transformers takes seconds to import
    from rag.store import Store
    store = Store(args.rag, Embedder(args.embedder, device), args.chroma)
    if not store.count():
        raise SystemExit(f"Chroma collection {args.rag} is empty; index documents with get_rag_index.py")
    rerank = None
    if args.rerank != "none":
        from rag.rerank import Reranker
        rerank = Reranker(args.rerank, device)
    retrieve = lambda question: passages([(source, text) for source, text, _ in store.search(
        question, args.rag_k, 2.0 if rerank else args.rag_distance, rerank, min_score=args.rag_min_score)])
    rag_collection = args.rag
    print(f"retrieval: {store.count():,} passages in {args.rag} at {args.chroma}"
          f"{f', reranked by {args.rerank}' if rerank else ''}", flush=True)

def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("ckpts", nargs="*", help="checkpoints to offer (default: every .pt and .safetensors in data/, except resumable .last.pt files)")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--mcp", action="append", default=[], metavar="SERVER",
                   help='an MCP server whose tools to offer: a command to start, e.g. "python src/mcp_tools/wikipedia_server.py", '
                        'or a URL; repeatable')
    p.add_argument("--mcp-tools", metavar="NAMES", help="offer only these of the MCP servers' tools (comma-separated)")
    p.add_argument("--allow-python", action="store_true",
                   help="offer the python tool: model-written code, run in a locked-down Docker container (tools/python.py)")
    p.add_argument("--rag", metavar="COLLECTION", help="answer from the passages of this Chroma collection (get_rag_index.py)")
    p.add_argument("--chroma", default="http://localhost:8765", help="--rag: the Chroma server's URL")
    p.add_argument("--rag-k", type=int, default=3, help="--rag: passages per question, at most")
    p.add_argument("--rag-distance", type=float, default=0.34,
                   help="--rag without a reranker: leave out passages farther than this from the question (cosine distance, 0-2)")
    p.add_argument("--rerank", default="cross-encoder/ms-marco-MiniLM-L6-v2",
                   help="--rag: a cross-encoder to order the nearest 20 passages, or none (rag/rerank.py)")
    p.add_argument("--rag-min-score", type=float, default=0.0, help="--rag with a reranker: leave out passages scored below this")
    p.add_argument("--public-url", metavar="URL", default="",
                   help="the address people open the page at, e.g. https://llm.example.com, so link previews show its image")
    p.add_argument("--log", metavar="FILE",
                   help="append each question, reply and tool call to FILE as a line of JSON (questions are private: keep it so)")
    p.add_argument("--embedder", default="BAAI/bge-small-en-v1.5", help="--rag: the embedding model get_rag_index.py used")
    args = p.parse_args(argv)
    global local_only, log_file, public_url
    public_url = html.escape(args.public_url.rstrip("/"), quote=True)
    local_only = args.host in LOCAL_HOSTS  # --host 0.0.0.0 serves the network, under whatever name it is reached by
    # A run's .last.pt is for resuming it, not a finished model; name one on the command line to sample it anyway.
    found = sorted(p for p in glob.glob(data_path("*.pt")) + glob.glob(data_path("*.safetensors"))
                   if not p.endswith(".last.pt"))
    CKPTS.update({os.path.basename(c): c for c in (args.ckpts or found)})
    if not CKPTS:
        raise SystemExit("no checkpoints found; train one with train.py or pass paths")
    # A general server can offer dozens of tools, and a model knows only those it was fine-tuned on.
    mcp_tools = {name: tool for command in args.mcp for name, tool in connect(command).items()}
    allow = args.mcp_tools.split(",") if args.mcp_tools else list(mcp_tools)
    if missing := set(allow) - set(mcp_tools):
        raise SystemExit(f"no MCP tool {', '.join(sorted(missing))}; the servers have {', '.join(mcp_tools) or 'none'}")
    TOOLS.update({name: mcp_tools[name] for name in allow})
    if args.allow_python:
        from tools.python import available, run_python
        ok, why = available()
        if not ok:
            raise SystemExit(f"--allow-python needs Docker: {why}")
        TOOLS["python"] = run_python
    if args.rag:
        start_rag(args)
    if args.log:
        fd = os.open(args.log, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o600)  # only you can read what people asked
        log_file = os.fdopen(fd, "a", encoding="utf-8")
        print(f"logging generations to {args.log}", flush=True)
    print(f"tools: {', '.join(TOOLS)}", flush=True)
    print(f"serving {len(CKPTS)} checkpoint(s) on {device} at http://{args.host}:{args.port}", flush=True)
    ThreadingHTTPServer((args.host, args.port), Handler).serve_forever()

if __name__ == "__main__":  # importable without starting a server, so tests can call stream() directly
    main()
