import json, sys

# A Model Context Protocol server over stdio: JSON-RPC 2.0 messages, one per line, on stdin and stdout (anything else
# a server prints goes to stderr). Just the parts a tool server needs: initialize, ping, tools/list and tools/call.
# tools maps a name to (description, input JSON schema, function); the function is called with the arguments and
# returns text, and an exception it raises is sent back as an error result for the model to read.
VERSIONS = ["2025-06-18", "2025-03-26", "2024-11-05"]  # newest first: the protocol versions this speaks

def handle(name, tools, msg):
    method, params = msg.get("method"), msg.get("params") or {}
    if method == "initialize":  # agree on the client's version if this speaks it, else offer the newest
        version = params.get("protocolVersion") if params.get("protocolVersion") in VERSIONS else VERSIONS[0]
        return {"protocolVersion": version, "capabilities": {"tools": {}}, "serverInfo": {"name": name, "version": "1"}}
    if method == "ping":
        return {}
    if method == "tools/list":
        return {"tools": [{"name": n, "description": d, "inputSchema": s} for n, (d, s, _) in tools.items()]}
    if method == "tools/call":
        if params.get("name") not in tools:
            raise LookupError(-32602, f"unknown tool {params.get('name')}")
        try:
            return {"content": [{"type": "text", "text": tools[params["name"]][2](**params.get("arguments", {}))}]}
        except Exception as e:  # a bad argument or a failing tool: the model sees what went wrong
            return {"content": [{"type": "text", "text": f"{type(e).__name__}: {e}"}], "isError": True}
    raise LookupError(-32601, f"method not found: {method}")

def serve(name, tools, inp=sys.stdin, out=sys.stdout):
    for line in inp:
        try:
            msg = json.loads(line)
        except ValueError:
            msg, reply = {"id": None}, {"error": {"code": -32700, "message": "parse error"}}
        else:
            if not isinstance(msg, dict) or "id" not in msg:  # a notification (e.g. initialized): no reply
                continue
            try:
                reply = {"result": handle(name, tools, msg)}
            except LookupError as e:
                reply = {"error": {"code": e.args[0], "message": e.args[1]}}
        out.write(json.dumps({"jsonrpc": "2.0", "id": msg["id"], **reply}) + "\n")
        out.flush()
