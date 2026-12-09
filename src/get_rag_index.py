# Indexes your documents for serve.py --rag: every .txt and .md file under the folders given, split into passages
# (rag/store.py's chunk), embedded (rag/embed.py) and stored in a Chroma collection. Re-running it on a changed file
# replaces that file's passages. Chroma runs as a server; start one first (data in data/chroma/):
#   docker run -d --name my-llm-chroma -p 127.0.0.1:8765:8000 -v "$PWD/data/chroma:/data" -e ANONYMIZED_TELEMETRY=False chromadb/chroma
# Usage: python src/get_rag_index.py docs/ [more folders...] [--collection docs] [--chroma http://localhost:8765]
import argparse, os
from common import pick_device
from rag.embed import MODEL, Embedder
from rag.store import CHROMA, Store, chunk

def files(folders):  # (source, path): source is the path from the folder given, which names the passage's file
    for folder in folders:
        for root, _, names in os.walk(folder):
            for name in sorted(names):
                if name.endswith((".txt", ".md")):
                    path = os.path.join(root, name)
                    yield os.path.relpath(path, folder), path

def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("folders", nargs="+")
    p.add_argument("--collection", default="docs")
    p.add_argument("--chroma", default=CHROMA, help="the Chroma server's URL")
    p.add_argument("--embedder", default=MODEL, help="a Hugging Face model for the embeddings; serve.py must use the same")
    p.add_argument("--size", type=int, default=800, help="longest passage, in characters")
    args = p.parse_args(argv)
    found = list(files(args.folders))
    if not found:
        raise SystemExit(f"no .txt or .md files in {', '.join(args.folders)}")
    store = Store(args.collection, Embedder(args.embedder, pick_device()), args.chroma)
    passages = 0
    for source, path in found:
        with open(path, encoding="utf-8", errors="replace") as f:
            chunks = chunk(f.read(), args.size)
        store.add(source, chunks)
        passages += len(chunks)
    print(f"{args.collection}: {passages:,} passages from {len(found):,} files; the collection holds {store.count():,}")

if __name__ == "__main__":
    main()
