import atexit, json, queue, shlex, subprocess, threading
from mcp.server import VERSIONS

# A Model Context Protocol client over stdio: starts a server as a subprocess and talks JSON-RPC 2.0 to it, a line
# each way per message. serve.py uses it to give a chat model the tools of any MCP server, ours (wikipedia_server.py)
# or someone else's.

class MCPError(Exception):
    pass

class Client:
    def __init__(self, command, timeout=30):
        self.proc = subprocess.Popen(shlex.split(command) if isinstance(command, str) else command, text=True,
                                     encoding="utf-8", stdin=subprocess.PIPE, stdout=subprocess.PIPE)
        self.timeout, self.last_id, self.lock, self.lines = timeout, 0, threading.Lock(), queue.Queue()
        threading.Thread(target=self.read, daemon=True).start()  # so a request can give up on a silent server
        atexit.register(self.close)
        self.request("initialize", {"protocolVersion": VERSIONS[0], "capabilities": {},
                                    "clientInfo": {"name": "my-llm", "version": "1"}})
        self.send({"jsonrpc": "2.0", "method": "notifications/initialized"})
        self.tools, cursor = {}, None
        while True:  # the list may come in pages
            page = self.request("tools/list", {"cursor": cursor} if cursor else {})
            self.tools.update({t["name"]: t for t in page["tools"]})
            if not (cursor := page.get("nextCursor")):
                break

    def read(self):
        for line in self.proc.stdout:
            self.lines.put(line)
        self.lines.put(None)  # the server exited

    def send(self, msg):
        self.proc.stdin.write(json.dumps(msg) + "\n")
        self.proc.stdin.flush()

    # Sends a request and waits for its response. Messages in between (notifications, a request from the server,
    # which this client offers none for) are passed over; an error response raises MCPError.
    def request(self, method, params):
        with self.lock:  # serve.py's handler threads share one client
            self.last_id += 1
            try:
                self.send({"jsonrpc": "2.0", "id": self.last_id, "method": method, "params": params})
                while True:
                    line = self.lines.get(timeout=self.timeout)
                    if line is None:
                        self.lines.put(None)  # and every later request fails the same way
                        raise MCPError("the server exited")
                    msg = json.loads(line)
                    if "method" in msg and "id" in msg:
                        self.send({"jsonrpc": "2.0", "id": msg["id"], "error": {"code": -32601, "message": "not supported"}})
                    elif msg.get("id") == self.last_id:
                        if "error" in msg:
                            raise MCPError(msg["error"].get("message", "error"))
                        return msg["result"]
            except queue.Empty:
                raise MCPError(f"no reply in {self.timeout}s") from None
            except (OSError, ValueError) as e:  # a closed pipe, a line that isn't JSON
                raise MCPError(str(e)) from None

    # Calls a tool with a dict of arguments and returns its text, prefixed "error: " if the tool failed.
    def call(self, name, arguments):
        result = self.request("tools/call", {"name": name, "arguments": arguments})
        text = "\n".join(c["text"] for c in result.get("content", []) if c.get("type") == "text")
        return f"error: {text}" if result.get("isError") else text

    def close(self, wait=5):
        if self.proc.poll() is None:
            self.proc.stdin.close()  # a stdio server exits when its input ends
            try:
                self.proc.wait(wait)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait()

MAX_RESULT = 1200  # characters (~300 tokens): servers written for large models can return pages

# The model writes a call as name(argument), one string; an MCP tool takes a JSON object. The string goes to the
# tool's first required parameter (or its first, if none is required), unless it is itself a JSON object, for a tool
# that takes several (get_sum({"a": 1, "b": 2})). The result is cut to MAX_RESULT, with square brackets made round
# ones (the web page marks a result with square brackets).
def as_tool(client, name):
    schema = client.tools[name].get("inputSchema", {})
    params = schema.get("required") or list(schema.get("properties", {})) or ["input"]

    def arguments(argument):
        try:
            if isinstance(parsed := json.loads(argument), dict):
                return parsed
        except ValueError:
            pass
        return {params[0]: argument.strip()}

    def run(argument):
        try:
            text = client.call(name, arguments(argument))
        except MCPError as e:
            text = f"error: {name} failed: {e}"
        text = text.replace("[", "(").replace("]", ")")
        return text if len(text) <= MAX_RESULT else text[:MAX_RESULT - 1] + "…"
    return run

# The tools of the server that command starts, as {name: function(argument) -> text}.
def connect(command):
    client = Client(command)
    return {n: as_tool(client, n) for n in client.tools}
