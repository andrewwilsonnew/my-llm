import argparse, glob, json, os, threading
from urllib.parse import unquote
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import torch
from common import data_path, load_checkpoint, pick_device
from chat import ROLES, encode_chat, role_ids

# A web page for sampling from trained checkpoints. Standard library only: one HTML page plus a JSON API,
# with generated text streamed back to the browser token by token as a chunked plain-text response.
HERE = os.path.dirname(os.path.abspath(__file__))
CKPTS = {}  # name -> path, filled from the command line in main()
device = pick_device()
lock = threading.Lock()  # one generation at a time: they share the device, and only one model is kept loaded
loaded = {}  # name -> (model, tokenizer, info); holds a single entry so big checkpoints don't pile up in memory

def load(name):
    if name not in loaded:
        loaded.clear()
        model, tok, ckpt = load_checkpoint(CKPTS[name])
        info = {"step": ckpt["step"], "val": ckpt["val"], "tokenizer": ckpt.get("tokenizer", {"kind": "char"})["kind"],
                "vocab": tok.vocab_size, "params": sum(p.numel() for p in model.parameters()),
                "chat": bool(ckpt.get("chat")), "base": ckpt.get("base"), **ckpt["cfg"]}
        loaded[name] = (model.to(device).eval(), tok, info)
    return loaded[name]

def prompt_ids(tok, prompt):
    if hasattr(tok, "stoi"):  # the char tokenizer can't encode characters it never saw in training
        prompt = "".join(c for c in prompt if c in tok.stoi)
    return tok.encode(prompt) or tok.encode("\n")

# Yields the new text as it is generated. Decodes the whole continuation each step and emits what was added,
# because a byte-level BPE token can be half of a multi-byte character; that shows up as a trailing U+FFFD,
# which is held back until the next token completes it. Stops at EOT (the model ended the document or its reply)
# and, for a chat model, at a role marker (it started writing the user's next turn itself). Those stop tokens are
# exempt from the repetition penalty: a chat prompt always holds role markers, and earlier replies end in EOT, so
# penalising them would make the model less and less likely to end its reply as a conversation grows.
def stream(model, tok, ids, n, temperature, top_k, repetition_penalty):
    stop = ({tok.eot} | (role_ids(tok) if hasattr(tok, "tok") else set())) - {None}
    idx = torch.tensor([ids], device=device)
    sent, new = "", []
    for i, nxt in enumerate(model.stream(idx, n, temperature=temperature, top_k=top_k,  # KV-cached
                                         repetition_penalty=repetition_penalty, no_penalty_ids=stop)):
        if nxt.item() in stop:
            break
        new.append(nxt.item())
        text = tok.decode(new)
        if text.endswith("�") and i < n - 1:
            continue
        if len(text) > len(sent):
            yield text[len(sent):]
            sent = text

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

    def do_GET(self):
        if self.path == "/":
            self.send(200, open(os.path.join(HERE, "web", "index.html"), "rb").read(), "text/html; charset=utf-8")
        elif self.path == "/api/checkpoints":
            self.send(200, {"checkpoints": list(CKPTS), "device": device})
        elif self.path.startswith("/api/info/"):
            name = unquote(self.path[len("/api/info/"):])  # the page sends encodeURIComponent(name)
            if name not in CKPTS:
                return self.send(404, {"error": "unknown checkpoint"})
            with lock:
                self.send(200, load(name)[2])
        else:
            self.send(404, {"error": "not found"})

    # /api/generate continues {"prompt"}; /api/chat replies to {"messages": [{"role", "content"}, ...]} with a chat
    # checkpoint from finetune.py. Both stream the new text back.
    def do_POST(self):
        try:  # read the whole body first: on a kept-alive connection, unread bytes would be taken as the next request
            body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
        except ValueError:
            self.close_connection = True
            return self.send(400, {"error": "bad request"})
        if self.path not in ("/api/generate", "/api/chat"):
            return self.send(404, {"error": "not found"})
        try:
            req = json.loads(body)
            name, prompt = req["checkpoint"], str(req.get("prompt", ""))
            messages = [{"role": m["role"], "content": str(m["content"])} for m in req.get("messages", [])]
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
            model, tok, info = load(name)
            if self.path == "/api/chat" and not info["chat"]:
                return self.send(400, {"error": "not a chat checkpoint; fine-tune one with finetune.py"})
            ids = (encode_chat(tok, messages, generation_prompt=True)[0] if self.path == "/api/chat"
                   else prompt_ids(tok, prompt))
            self.send_response(200)
            self.send_header("Content-Type", "text/plain; charset=utf-8")
            self.send_header("Transfer-Encoding", "chunked")
            self.send_header("X-Accel-Buffering", "no")
            self.end_headers()
            try:
                for piece in stream(model, tok, ids, n, temperature, top_k, repetition_penalty):
                    data = piece.encode()
                    self.wfile.write(b"%x\r\n%s\r\n" % (len(data), data))
                    self.wfile.flush()
                self.wfile.write(b"0\r\n\r\n")
            except (BrokenPipeError, ConnectionResetError):
                self.close_connection = True  # the browser pressed Stop; free the lock for the next request

    def log_message(self, fmt, *a):
        if not getattr(self, "path", "").startswith("/api/info"):  # path is unset for a malformed request line
            super().log_message(fmt, *a)

def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("ckpts", nargs="*", help="checkpoints to offer (default: every .pt and .safetensors in data/, except resumable .last.pt files)")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    args = p.parse_args(argv)
    # A run's .last.pt is for resuming it, not a finished model; name one on the command line to sample it anyway.
    found = sorted(p for p in glob.glob(data_path("*.pt")) + glob.glob(data_path("*.safetensors"))
                   if not p.endswith(".last.pt"))
    CKPTS.update({os.path.basename(c): c for c in (args.ckpts or found)})
    if not CKPTS:
        raise SystemExit("no checkpoints found; train one with train.py or pass paths")
    print(f"serving {len(CKPTS)} checkpoint(s) on {device} at http://{args.host}:{args.port}", flush=True)
    ThreadingHTTPServer((args.host, args.port), Handler).serve_forever()

if __name__ == "__main__":  # importable without starting a server, so tests can call stream() directly
    main()
