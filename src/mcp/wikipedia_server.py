# An MCP server (over stdio) with one tool, wikipedia: a lookup in the local index that get_wiki_index.py builds.
# serve.py starts it with --mcp; any other MCP client can too.
# Usage: python src/mcp/wikipedia_server.py [data/wikipedia.db]
import argparse, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # src/, when run as a script
from common import data_path  # noqa: E402
from mcp.server import serve  # noqa: E402
from tools.wikipedia import connect, lookup  # noqa: E402

SCHEMA = {"type": "object", "properties": {"query": {"type": "string", "description": "an article title or some words"}},
          "required": ["query"]}

def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("index", nargs="?", default=data_path("wikipedia.db"))
    args = p.parse_args(argv)
    if not os.path.exists(args.index):
        raise SystemExit(f"{args.index} not found: build it with get_wiki_index.py")
    db = connect(args.index)
    serve("wikipedia", {"wikipedia": ("Looks something up in Wikipedia: the start of the article with that title, or "
                                      "the paragraph that best matches the words.", SCHEMA, lambda query: lookup(db, query))})

if __name__ == "__main__":
    main()
