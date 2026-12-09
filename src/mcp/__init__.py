# The Model Context Protocol (https://modelcontextprotocol.io), stdio transport only, in the standard library:
# client.py gives serve.py the tools of MCP servers, server.py is a minimal server, and wikipedia_server.py serves
# the local Wikipedia lookup with it. Not the official `mcp` package, which this directory would shadow: it brings
# pydantic, anyio, httpx and a web server for what is here about 150 lines.
