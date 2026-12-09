import asyncio, socket, subprocess, sys, time
import pytest
from mcp.server.mcpserver import MCPServer
from conftest import SRC
import serve
from mcp_tools import client as mcp_client
from mcp_tools.client import Connection, MCPError, as_tool, connect
from test_wikipedia import ARTICLES
from tools import TOOLS, run_tool
from tools.wikipedia import build

# 12. MCP through the official SDK: our Wikipedia server, the bridge that gives the model a server's tools, and serve.py
# offering them.

@pytest.fixture
def index(tmp_path):
    build(ARTICLES, tmp_path / "w.db")
    return tmp_path / "w.db"

@pytest.fixture
def wiki_server(index):
    return f"{sys.executable} {SRC / 'mcp_tools' / 'wikipedia_server.py'} {index}"

def test_the_wikipedia_server_over_stdio(wiki_server):
    c = Connection(wiki_server)
    assert list(c.tools) == ["wikipedia"] and c.tools["wikipedia"].input_schema["required"] == ["query"]
    assert c.tools["wikipedia"].description.startswith("Looks something up in Wikipedia")
    assert c.call("wikipedia", {"query": "Albedo"}).startswith("Albedo: Albedo is the fraction")
    assert c.call("wikipedia", {"q": "Albedo"}).startswith("error: ")  # a bad argument: the model sees why
    assert c.call("nope", {}) == "error: Unknown tool: nope"
    c.close()
    c.close()  # closing twice is harmless
    with pytest.raises(MCPError, match="closed"):
        c.call("wikipedia", {"query": "Albedo"})

def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]

def test_the_wikipedia_server_over_http(index):
    port = free_port()
    proc = subprocess.Popen([sys.executable, SRC / "mcp_tools" / "wikipedia_server.py", index, "--http", str(port)],
                            stderr=subprocess.DEVNULL)
    try:
        for _ in range(100):
            try:
                socket.create_connection(("127.0.0.1", port)).close()
                break
            except OSError:
                time.sleep(0.1)
        tools = connect(f"http://127.0.0.1:{port}/mcp")
        assert tools["wikipedia"]("alan turing").startswith("Alan Turing: Alan Mathison Turing")
    finally:
        proc.terminate()
        proc.wait()

def test_wikipedia_server_options(tmp_path, index, monkeypatch):
    from mcp_tools import wikipedia_server
    with pytest.raises(SystemExit, match="get_wiki_index.py"):
        wikipedia_server.main([str(tmp_path / "none.db")])
    runs = []
    monkeypatch.setattr(MCPServer, "run", lambda self, *a, **k: runs.append((a, k)))
    wikipedia_server.main([str(index)])  # the SDK stops the subprocesses above before they can save their coverage
    wikipedia_server.main([str(index), "--http", "8123"])
    assert runs == [((), {}), (("streamable-http",), {"host": "127.0.0.1", "port": 8123})]

# Tools in an MCPServer run in-process, for the bridge's own behaviour.
def toolbox():
    box = MCPServer("box")

    @box.tool()
    def echo(text: str) -> str:
        return text

    @box.tool()
    def get_sum(a: int, b: int = 0) -> str:
        return str(a + b)

    @box.tool()
    def fail(text: str) -> str:
        raise ValueError("it broke")

    @box.tool()
    async def slow(text: str) -> str:
        await asyncio.sleep(5)
        return text
    return box

def test_a_call_takes_one_string_or_json_arguments():
    tools = connect(toolbox())
    assert sorted(tools) == ["echo", "fail", "get_sum", "slow"]
    assert tools["echo"](" hello ") == "hello"  # to the tool's first required parameter
    assert tools["get_sum"]('{"a": 2, "b": 3}') == "5"  # a JSON object is the arguments
    assert tools["echo"]("[1]") == "(1)"  # not an object: the parameter (and the brackets made round)
    assert tools["get_sum"]("x").startswith("error: ")
    assert tools["fail"]("x") == "error: Error executing tool fail"  # the SDK keeps the exception's text to the server

def test_a_tool_with_no_parameters_gets_input(monkeypatch):
    c = Connection(toolbox())
    c.tools["echo"].input_schema = {}  # as a server that declares none would
    seen = []
    monkeypatch.setattr(c, "call", lambda name, args: seen.append(args) or "ok")
    assert as_tool(c, "echo")("hi") == "ok" and seen == [{"input": "hi"}]

def test_results_are_cut(monkeypatch):
    monkeypatch.setattr(mcp_client, "MAX_RESULT", 20)
    assert connect(toolbox())["echo"]("x" * 40) == "x" * 19 + "…"

def test_a_slow_tool_times_out():
    c = Connection(toolbox(), timeout=0.3)
    assert as_tool(c, "slow")("x").startswith("error: slow failed:")
    c = Connection(toolbox(), timeout=10)
    c.timeout = 0.1  # had the SDK's own timeout not come first
    assert as_tool(c, "slow")("x") == "error: slow failed: no reply in 0.1s"

def test_a_server_that_does_not_start_is_an_error():
    with pytest.raises(MCPError, match="can't connect to"):
        Connection(f"{sys.executable} -c pass")  # exits at once
    with pytest.raises(MCPError, match="can't connect to|didn't start"):
        Connection(f"{sys.executable} -c 'import time; time.sleep(30)'", timeout=0.5)  # never answers

def test_a_server_that_dies_is_an_error_for_the_model(tmp_path):
    (tmp_path / "dying.py").write_text(
        "import os\nfrom mcp.server.mcpserver import MCPServer\nbox = MCPServer('dying')\n"
        "@box.tool()\ndef die(text: str) -> str:\n    os._exit(1)\nbox.run()\n")
    c = Connection(f"{sys.executable} {tmp_path / 'dying.py'}", timeout=5)
    assert as_tool(c, "die")("x").startswith("error: die failed:")
    c.close()

def test_serve_offers_the_mcp_servers_tools(wiki_server, no_server, monkeypatch, capsys):
    monkeypatch.setattr("tools.TOOLS", dict(TOOLS))
    monkeypatch.setattr(serve, "TOOLS", sys.modules["tools"].TOOLS)
    monkeypatch.setattr(serve, "connect", lambda s: connect(toolbox()) if s == "box" else connect(s))
    serve.main(["c.pt", "--mcp", wiki_server, "--mcp", "box", "--mcp-tools", "wikipedia,echo"])
    assert "tools: calculator, wikipedia, echo" in capsys.readouterr().out
    assert run_tool("wikipedia(Alan Turing)").startswith("Alan Turing: Alan Mathison Turing")
    assert run_tool("calculator(2 + 2)") == "4"
    with pytest.raises(SystemExit, match="no MCP tool nope; the servers have wikipedia"):
        serve.main(["c.pt", "--mcp", wiki_server, "--mcp-tools", "nope"])
    with pytest.raises(SystemExit, match="the servers have none"):
        serve.main(["c.pt", "--mcp-tools", "nope"])
