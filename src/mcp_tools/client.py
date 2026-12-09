import asyncio, atexit, contextlib, json, shlex, threading
from concurrent.futures import Future, TimeoutError as FutureTimeout
import mcp
from mcp import StdioServerParameters

# The SDK's client is async, and serve.py answers requests on ordinary threads, so each Connection keeps one MCP
# session open on an event loop of its own, in a background thread, and its methods wait for the results there.

class MCPError(Exception):
    pass

class Connection:
    # server: a URL (Streamable HTTP), a command line to start (stdio), or anything else mcp.Client accepts (tests pass
    # an MCPServer, run in-process).
    def __init__(self, server, timeout=30):
        if isinstance(server, str) and not server.startswith(("http://", "https://")):
            command, *args = shlex.split(server)
            server = StdioServerParameters(command=command, args=args)
        self.timeout, self.loop = timeout, asyncio.new_event_loop()
        threading.Thread(target=self.loop.run_forever, daemon=True).start()
        self.opened = Future()  # set once the session is up, or to the error that stopped it
        self.task = asyncio.run_coroutine_threadsafe(self.hold(server), self.loop)
        atexit.register(self.close)
        try:
            self.opened.result(self.timeout + 1)
        except FutureTimeout:
            raise MCPError(f"{server} didn't start in {self.timeout}s") from None
        except Exception as e:
            raise MCPError(f"can't connect to {server}: {e}") from None
        self.tools = {t.name: t for t in self.wait(self.list_tools())}

    async def hold(self, server):  # the session lives while this runs: the SDK's contexts must close where they opened
        self.closing = asyncio.Event()
        try:
            async with mcp.Client(server, read_timeout_seconds=self.timeout) as client:
                self.client = client
                self.opened.set_result(None)
                await self.closing.wait()
        except BaseException as e:
            if not self.opened.done():
                self.opened.set_exception(e)
            raise

    async def list_tools(self):
        tools, cursor = [], None
        while True:  # the list may come in pages
            page = await self.client.list_tools(cursor=cursor)
            tools += page.tools
            if not (cursor := page.next_cursor):
                return tools

    def wait(self, coroutine):
        try:
            return asyncio.run_coroutine_threadsafe(coroutine, self.loop).result(self.timeout + 1)
        except FutureTimeout:  # the SDK's own timeout comes first; this is in case it doesn't
            raise MCPError(f"no reply in {self.timeout}s") from None
        except Exception as e:  # the SDK's errors: the server exited, refused the call, answered nonsense
            raise MCPError(str(e) or type(e).__name__) from None

    # Calls a tool with a dict of arguments and returns its text, prefixed "error: " if the tool failed.
    def call(self, name, arguments):
        if self.task.done():
            raise MCPError("the connection is closed")
        result = self.wait(self.client.call_tool(name, arguments))
        text = "\n".join(c.text for c in result.content if c.type == "text")
        return f"error: {text}" if result.is_error else text

    def close(self):
        if not self.task.done():
            self.loop.call_soon_threadsafe(self.closing.set)
            with contextlib.suppress(Exception):  # a server that had already gone
                self.task.result(5)
        self.loop.call_soon_threadsafe(self.loop.stop)

MAX_RESULT = 1200  # characters (~300 tokens): servers written for large models can return pages

# The model writes a call as name(argument), one string; an MCP tool takes a JSON object. The string goes to the
# tool's first required parameter (or its first, if none is required), unless it is itself a JSON object, for a tool
# that takes several (get_sum({"a": 1, "b": 2})). The result is cut to MAX_RESULT, with square brackets made round
# ones (the web page marks a result with square brackets).
def as_tool(connection, name):
    schema = connection.tools[name].input_schema or {}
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
            text = connection.call(name, arguments(argument))
        except MCPError as e:
            text = f"error: {name} failed: {e}"
        text = text.replace("[", "(").replace("]", ")")
        return text if len(text) <= MAX_RESULT else text[:MAX_RESULT - 1] + "…"
    return run

# The tools of an MCP server (see Connection), as {name: function(argument) -> text}.
def connect(server):
    connection = Connection(server)
    return {n: as_tool(connection, n) for n in connection.tools}
