# An MCP server with one tool, wikipedia: a lookup in the local index that get_wiki_index.py builds. Over stdio by
# default, which is how serve.py --mcp starts it; with --http PORT over Streamable HTTP at http://127.0.0.1:PORT/mcp,
# for clients elsewhere (serve.py --mcp http://127.0.0.1:PORT/mcp).
# Usage: python src/mcp_tools/wikipedia_server.py [data/wikipedia.db] [--http PORT]
import argparse, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # src/, when run as a script
from mcp.server.mcpserver import MCPServer  # noqa: E402
from common import data_path  # noqa: E402
from tools.wikipedia import connect, lookup  # noqa: E402

def server(index):
    db, mcp = connect(index), MCPServer("wikipedia")

    @mcp.tool()
    def wikipedia(query: str) -> str:
        """Looks something up in Wikipedia: the start of the article with that title, or the paragraph that best
        matches the words."""
        return lookup(db, query)
    return mcp

def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("index", nargs="?", default=data_path("wikipedia.db"))
    p.add_argument("--http", type=int, metavar="PORT", help="serve over Streamable HTTP on this port, not stdio")
    args = p.parse_args(argv)
    if not os.path.exists(args.index):
        raise SystemExit(f"{args.index} not found: build it with get_wiki_index.py")
    if args.http:
        server(args.index).run("streamable-http", host="127.0.0.1", port=args.http)
    else:
        server(args.index).run()

if __name__ == "__main__":
    main()
