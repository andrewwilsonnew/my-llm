import re
from urllib.parse import urlsplit
import chromadb
from chromadb.config import Settings

# Passages in a Chroma collection: each has an id ("source#n"), its text, the file it came from as metadata, and the
# embedding the Embedder gave it. Distances are cosine (0 for the same direction, up to 2), so a threshold is
# meaningful whatever the collection holds.
CHROMA = "http://localhost:8765"  # where `docker run -p 127.0.0.1:8765:8000 chromadb/chroma` puts the server

def client(url=CHROMA):  # with Chroma's anonymous usage telemetry off
    parts = urlsplit(url)
    return chromadb.HttpClient(host=parts.hostname, port=parts.port or 8000, ssl=parts.scheme == "https",
                               settings=Settings(anonymized_telemetry=False))

# A document split at blank lines into passages of at most size characters: paragraphs are packed together while
# they fit, and one longer than size is cut at sentence ends (or, failing those, every size characters).
def chunk(text, size=800):
    pieces = []
    for para in (p.strip() for p in re.split(r"\n\s*\n", text)):
        while len(para) > size:
            end = para.rfind(". ", 0, size) + 1 or size
            pieces.append(para[:end].strip())
            para = para[end:].strip()
        if para:
            pieces.append(para)
    out = []
    for p in pieces:
        if out and len(out[-1]) + 2 + len(p) <= size:
            out[-1] += "\n\n" + p
        else:
            out.append(p)
    return out

class Store:
    def __init__(self, collection, embed, url=CHROMA):
        self.embed = embed
        self.collection = client(url).get_or_create_collection(collection, metadata={"hnsw:space": "cosine"})

    # Replaces what the store holds for source with these passages, so re-indexing a changed file leaves no stale ones.
    def add(self, source, passages):
        self.collection.delete(where={"source": source})
        if passages:
            self.collection.upsert(ids=[f"{source}#{i}" for i in range(len(passages))], documents=passages,
                                   metadatas=[{"source": source}] * len(passages), embeddings=self.embed(passages))

    def count(self):
        return self.collection.count()

    # The k passages that best match the query, best first, as (source, text, score). By embedding alone the score is
    # the cosine distance, and passages farther than max_distance are left out: a question the documents don't cover
    # then gets nothing, not their least-bad passages. With a reranker, the nearest `candidates` by embedding are
    # scored by it instead, and kept from the highest score down if they reach min_score.
    def search(self, query, k=3, max_distance=1.0, rerank=None, candidates=20, min_score=0.0):
        r = self.collection.query(query_embeddings=self.embed([query], query=True), n_results=candidates if rerank else k,
                                  include=["documents", "metadatas", "distances"])
        found = [(m["source"], d, dist) for d, m, dist in zip(r["documents"][0], r["metadatas"][0], r["distances"][0],
                                                              strict=True) if dist <= max_distance]
        if rerank and found:
            scored = zip(found, rerank(query, [text for _, text, _ in found]), strict=True)
            found = [(source, text, score) for (source, text, _), score in sorted(scored, key=lambda f: -f[1])
                     if score >= min_score]
        return found[:k]
