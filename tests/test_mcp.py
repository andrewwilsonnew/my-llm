import io, json, sys
import pytest
from conftest import SRC
import serve
from mcp import client as mcp_client
from mcp.client import Client, MCPError, as_tool, connect
from mcp.server import VERSIONS, handle, serve as serve_stdio
from test_wikipedia import ARTICLES
from tools import TOOLS, run_tool
from tools.wikipedia import build

# 12. MCP: the stdio server and client, the Wikipedia server, and serve.py offering a server's tools to the model.

TOOLSET = {"echo": ("Echoes.", {"type": "object", "properties": {"text": {"type": "string"}}}, lambda text: text),
           "fail": ("Fails.", {}, lambda: 1 / 0)}

def test_server_handles_the_tool_methods():
    init = handle("t", TOOLSET, {"method": "initialize", "params": {"protocolVersion": "2024-11-05"}})
    assert init["protocolVersion"] == "2024-11-05" and init["capabilities"] == {"tools": {}}
    assert handle("t", TOOLSET, {"method": "initialize", "params": {"protocolVersion": "1999"}})["protocolVersion"] == VERSIONS[0]
    assert handle("t", TOOLSET, {"method": "ping"}) == {}
    assert [t["name"] for t in handle("t", TOOLSET, {"method": "tools/list"})["tools"]] == ["echo", "fail"]
    call = lambda name, args: handle("t", TOOLSET, {"method": "tools/call", "params": {"name": name, "arguments": args}})
    assert call("echo", {"text": "hi"}) == {"content": [{"type": "text", "text": "hi"}]}
    assert call("fail", {}) == {"content": [{"type": "text", "text": "ZeroDivisionError: division by zero"}], "isError": True}
    assert call("echo", {"other": 1})["isError"]  # a bad argument is the model's to see, not a protocol error
    with pytest.raises(LookupError, match="unknown tool"):
        call("nope", {})
    with pytest.raises(LookupError, match="method not found"):
        handle("t", TOOLSET, {"method": "resources/list"})

def test_server_reads_and_writes_a_message_per_line():
    inp = io.StringIO("not json\n" + "\n".join(json.dumps(m) for m in [
        {"jsonrpc": "2.0", "method": "notifications/initialized"}, [1, 2], {"jsonrpc": "2.0", "id": 1, "method": "ping"},
        {"jsonrpc": "2.0", "id": 2, "method": "nope"}]) + "\n")
    out = io.StringIO()
    serve_stdio("t", TOOLSET, inp, out)
    replies = [json.loads(line) for line in out.getvalue().splitlines()]
    assert replies == [{"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": "parse error"}},
                       {"jsonrpc": "2.0", "id": 1, "result": {}},
                       {"jsonrpc": "2.0", "id": 2, "error": {"code": -32601, "message": "method not found: nope"}}]

@pytest.fixture
def wiki_server(tmp_path):
    build(ARTICLES, tmp_path / "w.db")
    return f"{sys.executable} {SRC / 'mcp' / 'wikipedia_server.py'} {tmp_path / 'w.db'}"

def test_client_calls_the_wikipedia_server(wiki_server):
    c = Client(wiki_server)
    assert list(c.tools) == ["wikipedia"] and c.tools["wikipedia"]["inputSchema"]["required"] == ["query"]
    assert c.call("wikipedia", {"query": "Albedo"}).startswith("Albedo: Albedo is the fraction")
    assert c.call("wikipedia", {"q": "Albedo"}).startswith("error: TypeError")
    c.close()
    c.close()  # closing twice is harmless
    with pytest.raises(MCPError):
        c.call("wikipedia", {"query": "Albedo"})

def test_wikipedia_server_needs_its_index(tmp_path):
    from mcp import wikipedia_server
    with pytest.raises(SystemExit, match="get_wiki_index.py"):
        wikipedia_server.main([str(tmp_path / "none.db")])

# A server that misbehaves in the ways a client must survive, chosen by its argument.
FAKE = """
import json, sys, time
mode = sys.argv[1]
send = lambda m: print(json.dumps({"jsonrpc": "2.0", **m}), flush=True)
tool = lambda name, schema: {"name": name, "inputSchema": schema}
for line in sys.stdin:
    msg = json.loads(line)
    if "id" not in msg or "method" not in msg:  # a notification, or the client's answer to its request
        continue
    method = msg["method"]
    if method == "initialize":
        send({"method": "notifications/message", "params": {}})  # a notification before the reply
        send({"id": "s1", "method": "sampling/createMessage", "params": {}})  # a request the client must refuse
        send({"id": msg["id"], "result": {"protocolVersion": "2025-06-18", "capabilities": {}}})
    elif method == "tools/list" and "cursor" not in msg["params"]:
        send({"id": msg["id"], "result": {"tools": [tool("a", {"required": ["x", "y"]})], "nextCursor": "p2"}})
    elif method == "tools/list":
        send({"id": msg["id"], "result": {"tools": [tool("b", {"properties": {"z": {}}}), tool("c", {})]}})
    elif mode == "exit":
        sys.exit()
    elif mode == "hang":
        time.sleep(60)
    elif mode == "garbage":
        print("not json", flush=True)
    elif mode == "error":
        send({"id": msg["id"], "error": {"code": -1, "message": "it broke"}})
    else:
        args = msg["params"]["arguments"]
        send({"id": msg["id"], "result": {"content": [{"type": "image"}, {"type": "text", "text": json.dumps(args)}]}})
"""

@pytest.fixture
def fake(tmp_path):
    (tmp_path / "fake.py").write_text(FAKE)
    return lambda mode: [sys.executable, str(tmp_path / "fake.py"), mode]

def test_client_reads_paged_tool_lists_and_passes_over_other_messages(fake):
    tools = connect(fake("ok"))
    assert list(tools) == ["a", "b", "c"]
    assert json.loads(tools["a"](" 2 + 2 ")) == {"x": "2 + 2"}  # the first required parameter
    assert json.loads(tools["b"]("hi")) == {"z": "hi"}  # or the first parameter
    assert json.loads(tools["c"]("hi")) == {"input": "hi"}
    assert json.loads(tools["a"]('{"x": 1, "y": 2}')) == {"x": 1, "y": 2}  # a JSON object is the arguments
    assert json.loads(tools["a"]('[1]')) == {"x": "(1)"}  # not an object: the parameter (brackets made round)

def test_client_turns_failures_into_errors_for_the_model(fake, monkeypatch):
    for mode, error in (("exit", "the server exited"), ("garbage", "Expecting value"), ("error", "it broke")):
        assert as_tool(Client(fake(mode)), "a")("1").startswith(f"error: a failed: {error}")
    init = Client.__init__
    monkeypatch.setattr(mcp_client.Client, "__init__", lambda self, cmd: init(self, cmd, timeout=0.5))
    c = Client(fake("hang"))
    assert as_tool(c, "a")("1") == "error: a failed: no reply in 0.5s"
    c.close(wait=0.1)  # it ignores its input closing, so it is killed
    assert c.proc.poll() is not None

def test_results_are_cut_and_lose_square_brackets(fake, monkeypatch):
    monkeypatch.setattr(mcp_client, "MAX_RESULT", 20)
    assert connect(fake("ok"))["a"]("[" * 40) == '{"x": "' + "(" * 12 + "…"

def test_serve_offers_the_mcp_servers_tools(wiki_server, fake, no_server, monkeypatch, capsys):
    monkeypatch.setattr("tools.TOOLS", dict(TOOLS))
    monkeypatch.setattr(serve, "TOOLS", sys.modules["tools"].TOOLS)
    serve.main(["c.pt", "--mcp", wiki_server, "--mcp", " ".join(fake("ok")), "--mcp-tools", "wikipedia,b"])
    assert "tools: calculator, wikipedia, b" in capsys.readouterr().out
    assert run_tool("wikipedia(Alan Turing)").startswith("Alan Turing: Alan Mathison Turing")
    assert run_tool("calculator(2 + 2)") == "4"
    with pytest.raises(SystemExit, match="no MCP tool nope; the servers have wikipedia"):
        serve.main(["c.pt", "--mcp", wiki_server, "--mcp-tools", "nope"])
    with pytest.raises(SystemExit, match="the servers have none"):
        serve.main(["c.pt", "--mcp-tools", "nope"])
