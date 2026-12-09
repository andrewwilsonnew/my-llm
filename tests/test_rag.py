import math, re
import pytest
import torch
import serve
from rag import store as store_module
from rag.embed import Embedder
from rag.store import Store, chunk, client
from test_serve import Calls

# 14. Retrieval (RAG): passages from your documents, embedded and kept in Chroma, put in front of the model by serve.py.
# Chroma is a fake here (FakeChroma, same calls) and the embedder a bag of words, so the tests need no server or
# downloads; test_embedder builds a tiny random BERT for the real Embedder.

def bag_of_words(texts, query=False):  # a stand-in Embedder: one dimension per word of VOCAB, normalised
    out = []
    for t in texts:
        v = [float(w in re.findall(r"\w+", t.lower())) for w in VOCAB]
        n = math.sqrt(sum(x * x for x in v)) or 1
        out.append([x / n for x in v])
    return out

VOCAB = "holiday requests hr portal expenses director wifi password monday book time off".split()

class FakeCollection:
    def __init__(self):
        self.rows = {}  # id -> (document, metadata, embedding)

    def delete(self, where):
        self.rows = {i: r for i, r in self.rows.items() if r[1]["source"] != where["source"]}

    def upsert(self, ids, documents, metadatas, embeddings):
        self.rows.update({i: (d, m, e) for i, d, m, e in zip(ids, documents, metadatas, embeddings, strict=True)})

    def count(self):
        return len(self.rows)

    def query(self, query_embeddings, n_results, include):
        q = query_embeddings[0]
        ranked = sorted(self.rows.values(), key=lambda r: 1 - sum(a * b for a, b in zip(q, r[2], strict=True)))[:n_results]
        return {"documents": [[r[0] for r in ranked]], "metadatas": [[r[1] for r in ranked]],
                "distances": [[1 - sum(a * b for a, b in zip(q, r[2], strict=True)) for r in ranked]]}

class FakeChroma:
    collections, made = {}, []

    def __init__(self, host, port, ssl, settings):
        assert settings.anonymized_telemetry is False
        FakeChroma.made.append((host, port, ssl))

    def get_or_create_collection(self, name, metadata):
        assert metadata == {"hnsw:space": "cosine"}
        return FakeChroma.collections.setdefault(name, FakeCollection())

@pytest.fixture
def chroma(monkeypatch):
    FakeChroma.collections, FakeChroma.made = {}, []
    monkeypatch.setattr(store_module.chromadb, "HttpClient", FakeChroma)
    return FakeChroma

def test_chunk_packs_paragraphs_and_splits_long_ones():
    assert chunk("One.\n\nTwo.\n\n\nThree.", size=12) == ["One.\n\nTwo.", "Three."]
    long = "First sentence here. Second sentence here. Third one."
    assert chunk(long, size=25) == ["First sentence here.", "Second sentence here.", "Third one."]
    assert chunk("x" * 25, size=10) == ["x" * 10, "x" * 10, "x" * 5]  # no sentence end: cut at the size
    assert chunk("  \n\n ") == []

def test_client_reads_the_url(chroma):
    client("http://localhost:8765")
    client("https://chroma.example.com")
    assert chroma.made == [("localhost", 8765, False), ("chroma.example.com", 8000, True)]

def test_store_replaces_a_files_passages_and_searches_by_distance(chroma):
    s = Store("docs", bag_of_words)
    s.add("hr.md", ["Holiday requests go through the HR portal.", "Book time off two weeks ahead."])
    s.add("it.md", ["The wifi password changes every Monday."])
    assert s.count() == 3
    s.add("hr.md", ["Holiday requests go through the HR portal."])  # re-indexed: the old second passage is gone
    s.add("empty.md", [])
    assert s.count() == 2
    found = s.search("holiday requests", k=2)
    assert [f[:2] for f in found] == [("hr.md", "Holiday requests go through the HR portal."),
                                      ("it.md", "The wifi password changes every Monday.")]
    assert found[0][2] < 0.5 < found[1][2]
    assert [f[0] for f in s.search("holiday requests", k=2, max_distance=0.5)] == ["hr.md"]  # the far one left out

# A tiny random BERT of the given kind, saved with a tokenizer for these words, as a Hugging Face model directory.
def tiny_bert(path, model_class, words, **config):
    from transformers import BertConfig, BertTokenizerFast
    vocab = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", *words]
    (path / "vocab.txt").write_text("\n".join(vocab))
    BertTokenizerFast(str(path / "vocab.txt")).save_pretrained(path)
    torch.manual_seed(0)
    model_class(BertConfig(vocab_size=len(vocab), hidden_size=16, num_hidden_layers=1, num_attention_heads=2,
                           intermediate_size=32, **config)).save_pretrained(path)
    return str(path)

def test_embedder(tmp_path):
    from transformers import BertModel
    tiny_bert(tmp_path, BertModel, ["represent", "holiday", "requests", "wifi", "password"])
    embed = Embedder(str(tmp_path), query_prefix="represent ")
    passages = embed(["holiday requests", "wifi password", "wifi"], batch=2)  # two batches
    assert len(passages) == 3 and all(abs(sum(x * x for x in v) - 1) < 1e-5 for v in passages)  # normalised
    assert embed(["wifi password"], query=True) != [passages[1]]  # a query has the prefix in front

def test_get_rag_index_indexes_text_and_markdown(run_script, tmp_path, chroma, monkeypatch):
    import get_rag_index
    monkeypatch.setattr(get_rag_index, "Embedder", lambda model, device: bag_of_words)
    docs = tmp_path / "docs"
    (docs / "team").mkdir(parents=True)
    (docs / "hr.md").write_text("Holiday requests go through the HR portal.\n\nBook time off two weeks ahead.")
    (docs / "team" / "it.txt").write_text("The wifi password changes every Monday.")
    (docs / "logo.png").write_bytes(b"\x89PNG")
    out = run_script("get_rag_index.py", docs, "--collection", "handbook")
    assert "handbook: 2 passages from 2 files; the collection holds 2" in out
    sources = {r[1]["source"] for r in chroma.collections["handbook"].rows.values()}
    assert sources == {"hr.md", "team/it.txt"}
    with pytest.raises(SystemExit, match="no .txt or .md files"):
        run_script("get_rag_index.py", docs / "team" / "none")

# serve.py: retrieved passages go in front of the model, as a search call and its result for a model with tools, or
# as a system message for one without.

def captured_prompts(monkeypatch):
    prompts = []
    real = serve.chat_prompt
    monkeypatch.setattr(serve, "chat_prompt", lambda tok, convo, room: prompts.append(convo) or real(tok, convo, room))
    return prompts

def test_chat_reply_puts_the_passages_first(chat_tok, monkeypatch):
    prompts = captured_prompts(monkeypatch)
    monkeypatch.setattr(serve, "retrieve", lambda q: "hr.md: Holiday requests go through the HR portal.")
    model = Calls([chat_tok.encode("Use the HR portal.") + [chat_tok.eot]])
    reply = "".join(serve.chat_reply(model, chat_tok, [{"role": "user", "content": "How do I [book]\nleave?"}],
                                     200, 50, 0.8, 50, 1.0))
    assert reply == " [search(How do I (book) leave?) = hr.md: Holiday requests go through the HR portal.] Use the HR portal."
    assert prompts[0][-2:] == [{"role": "assistant", "content": "", "tool_call": "search( How do I (book) leave?)"},
                               {"role": "tool", "content": "hr.md: Holiday requests go through the HR portal."}]

def test_chat_reply_adds_nothing_when_no_passage_fits(chat_tok, monkeypatch):
    monkeypatch.setattr(serve, "retrieve", lambda q: "")
    model = Calls([chat_tok.encode("Hi!") + [chat_tok.eot]])
    assert "".join(serve.chat_reply(model, chat_tok, [{"role": "user", "content": "hello"}], 200, 50, 0.8, 50, 1.0)) == "Hi!"

def test_a_model_without_tools_gets_the_passages_as_a_system_message(bpe, monkeypatch):
    import copy
    from tokenizer import EOT
    tok = copy.deepcopy(bpe)
    tok.add_special([EOT, "<|system|>", "<|user|>", "<|assistant|>"])  # a chat model from before tools
    assert not serve.has_tools(tok)
    prompts = captured_prompts(monkeypatch)
    monkeypatch.setattr(serve, "retrieve", lambda q: "hr.md: Use the portal.")
    model = Calls([tok.encode("OK.") + [tok.eot]])
    history = [{"role": "user", "content": "17 * 23?"}, {"role": "assistant", "content": "", "tool_call": "calculator(17 * 23)"},
               {"role": "tool", "content": "391"}, {"role": "assistant", "content": "391."}, {"role": "user", "content": "leave?"}]
    reply = "".join(serve.chat_reply(model, tok, history, 200, 50, 0.8, 50, 1.0))
    assert reply == " [search(leave?) = hr.md: Use the portal.] OK."
    assert prompts[0] == [{"role": "user", "content": "17 * 23?"}, {"role": "assistant", "content": ""},
                          {"role": "assistant", "content": "391."},  # the call and its result, as plain chat
                          {"role": "system", "content": "Passages that may help:\nhr.md: Use the portal."},
                          {"role": "user", "content": "leave?"}]

def test_serve_rag_option(chroma, no_server, monkeypatch, capsys):
    import rag.embed
    monkeypatch.setattr(rag.embed, "Embedder", lambda model, device: bag_of_words)
    monkeypatch.setattr(serve, "retrieve", None)
    monkeypatch.setattr(serve, "rag_collection", None)
    with pytest.raises(SystemExit, match="collection handbook is empty"):
        serve.main(["c.pt", "--rag", "handbook"])
    Store("handbook", bag_of_words).add("hr.md", ["Holiday requests [see p. 2] go through the HR portal.",
                                                  "The wifi password changes every Monday."])
    serve.main(["c.pt", "--rag", "handbook", "--rag-k", "1", "--rag-distance", "0.9", "--rerank", "none"])
    assert "retrieval: 2 passages in handbook at http://localhost:8765\n" in capsys.readouterr().out
    assert serve.retrieve("holiday requests") == "hr.md: Holiday requests (see p. 2) go through the HR portal."
    assert serve.retrieve("director") == ""  # nothing near enough

def test_retrieval_is_off_without_rag(chat_tok, no_server, monkeypatch):
    monkeypatch.setattr(serve, "retrieve", None)
    monkeypatch.setattr(serve, "rag_collection", None)
    monkeypatch.setattr(serve, "start_rag", lambda args: pytest.fail("retrieval started without --rag"))
    serve.main(["c.pt"])
    assert serve.retrieve is None
    model = Calls([chat_tok.encode("Hi!") + [chat_tok.eot]])
    assert "".join(serve.chat_reply(model, chat_tok, [{"role": "user", "content": "hello"}], 200, 50, 0.8, 50, 1.0)) == "Hi!"

def test_serve_reranks_by_default(chroma, no_server, monkeypatch, capsys):
    import rag.embed, rag.rerank
    monkeypatch.setattr(rag.embed, "Embedder", lambda model, device: bag_of_words)
    monkeypatch.setattr(rag.rerank, "Reranker", lambda model, device: lambda q, texts: [("wifi" in t) - 0.5 for t in texts])
    monkeypatch.setattr(serve, "retrieve", None)
    monkeypatch.setattr(serve, "rag_collection", None)
    Store("handbook", bag_of_words).add("hr.md", ["Holiday requests go through the HR portal.",
                                                  "The wifi password changes every Monday."])
    serve.main(["c.pt", "--rag", "handbook"])
    assert "reranked by cross-encoder/ms-marco-MiniLM-L6-v2" in capsys.readouterr().out
    assert serve.retrieve("holiday requests") == "hr.md: The wifi password changes every Monday."  # the reranker's pick
    assert serve.rag_collection == "handbook"  # for the page

def test_store_search_with_a_reranker(chroma):
    s = Store("docs", bag_of_words)
    s.add("hr.md", ["Holiday requests go through the HR portal.", "Book time off two weeks ahead."])
    s.add("it.md", ["The wifi password changes every Monday."])
    asked = []
    def rerank(question, texts):
        asked.append(len(texts))
        return [3.0 if "Book" in t else 1.0 if "Holiday" in t else -2.0 for t in texts]
    found = s.search("holiday requests", k=2, rerank=rerank)
    assert asked == [3]  # every candidate, not just k
    assert [(src, score) for src, _, score in found] == [("hr.md", 3.0), ("hr.md", 1.0)]  # by its score
    assert [t for _, t, _ in s.search("holiday", k=3, rerank=rerank, min_score=2.0)] == ["Book time off two weeks ahead."]
    assert s.search("holiday", rerank=rerank, max_distance=-1) == []  # no candidates: the reranker isn't asked
    assert asked == [3, 3]

def test_reranker(tmp_path):
    from transformers import BertForSequenceClassification
    from rag.rerank import Reranker
    tiny_bert(tmp_path, BertForSequenceClassification, ["holiday", "requests", "wifi", "password"], num_labels=1)
    scores = Reranker(str(tmp_path))("holiday", ["holiday requests", "wifi password", "wifi"], batch=2)
    assert len(scores) == 3 and all(isinstance(x, float) for x in scores) and len(set(scores)) == 3

def test_penalising_only_the_reply_leaves_the_prompt_free_to_copy(tiny_model):
    model = tiny_model(vocab=50)
    prompt = torch.tensor([[1, 2, 3]])
    first = model.generate(prompt, 1, temperature=1e-4, top_k=1)[0, -1].item()  # greedy, no penalty
    with_it = torch.cat([prompt, torch.tensor([[first]])], 1)
    greedy = lambda **kw: [t.item() for t in model.stream(with_it, 3, temperature=1e-4, top_k=1, repetition_penalty=50.0, **kw)]
    assert greedy(penalise_prompt=False)[0] == model.generate(with_it, 1, temperature=1e-4, top_k=1)[0, -1].item()
    assert greedy()[0] != greedy(penalise_prompt=False)[0]  # the prompt's tokens are penalised by default

def test_chat_replies_penalise_only_their_own_tokens(chat_tok):
    seen = []
    class Recording(Calls):
        def stream(self, idx, n, **kw):
            seen.append(kw["penalise_prompt"])
            return super().stream(idx, n, **kw)
    model = Recording([chat_tok.encode("Hi!") + [chat_tok.eot]])
    "".join(serve.chat_reply(model, chat_tok, [{"role": "user", "content": "hello"}], 200, 50, 0.8, 50, 1.1))
    assert seen == [False]
    assert list(serve.stream(Recording([[chat_tok.eot]]), chat_tok, [1], 5, 0.8, 50, 1.1)) == [] and seen[-1] is True
