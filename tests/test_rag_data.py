import json, random
import pytest
import evaluate
import get_rag_data
from chat import encode_chat
from get_rag_data import NOT_FOUND, reading, retrieved, sentence_at
from rag.prompt import RAG_CHARS, passages, query

# 15. get_rag_data.py and evaluate.py rag/retrieval: SQuAD questions answered from passages, in serve.py's format.

def para(title, i, n=20):
    return {"title": title, "context": f"{title} paragraph {i}. " + "Filler words here. " * n + f"The key fact is {title}-{i}.",
            "question": f"What is the key fact of {title} {i}?",
            "answers": {"text": [f"{title}-{i}"], "answer_start": [0]}}

def rows(n_titles=6, per=4):
    out = []
    for t in range(n_titles):
        for i in range(per):
            row = para(f"T{t}", i)
            row["answers"]["answer_start"] = [row["context"].index(row["answers"]["text"][0])]
            out.append(row)
    return out

def test_query_and_passages_are_formatted_as_serve_gives_them():
    assert query("  How do I\n[book] leave?  ") == "How do I (book) leave?"
    assert query("f(x) = 2") == "f(x) - 2" and len(query("x" * 500)) == 200
    assert passages([("hr.md", "Use the [HR] portal."), ("it.md", "Wifi.")]) == "hr.md: Use the (HR) portal.\n\nit.md: Wifi."
    assert len(passages([("a", "word " * 1000)])) <= RAG_CHARS

def test_sentence_at_finds_the_answers_sentence():
    text = "First one here. The answer is 42 today. Last one."
    assert sentence_at(text, text.index("42")) == "The answer is 42 today."
    assert sentence_at(text, 0) == "First one here."

def test_retrieved_keeps_the_answering_paragraph_whole():
    r, row = random.Random(0), para("A", 0)
    big = [para("B", i, n=40) for i in range(3)]  # three of these overflow RAG_CHARS
    text = retrieved(r, row, big, True)
    assert row["context"] in text and len(text) <= RAG_CHARS
    assert retrieved(r, para("A", 1, n=100), big, True) is None  # too long to fit even alone
    assert get_rag_data.reading_conversation(r, para("A", 1, n=100), big, True) is None
    assert row["context"] not in retrieved(r, row, big, False)

def test_reading_conversations(chat_tok):
    convs = reading(rows(), 20, 0.25, 0)
    assert len(convs) == 20 and len({c[-3]["tool_call"] for c in convs}) == 20  # one question per paragraph
    by_question = {r["question"]: r for r in rows()}
    for c in convs:
        user, call, tool, reply = c[-4:]
        assert call == {"role": "assistant", "content": "", "tool_call": f"search( {query(user['content'])})"}
        row = by_question[user["content"]]
        if reply["content"] in NOT_FOUND:
            assert row["context"] not in tool["content"]
        else:
            assert row["context"] in tool["content"] and reply["content"] == f"The key fact is {row['answers']['text'][0]}."
        encode_chat(chat_tok, c)
    assert 0 < sum(c[-1]["content"] in NOT_FOUND for c in convs) < 20

def test_an_answer_across_sentences_is_left_out():
    row = para("A", 0)
    row["answers"] = {"text": ["here. Filler"], "answer_start": [row["context"].index("here. Filler")]}
    assert get_rag_data.reading_conversation(random.Random(0), row, [para("B", 0), para("C", 0)], True) is None

def test_get_rag_data_adds_reading_to_the_wiki_mix(run_script, tmp_path, monkeypatch):
    monkeypatch.setattr(get_rag_data, "squad", lambda split: rows(8 if split == "train" else 4))
    with pytest.raises(SystemExit, match="get_wiki_data.py"):
        run_script("get_rag_data.py")
    for name in ("train", "val"):
        (tmp_path / "data" / f"wiki_{name}.jsonl").write_text(
            json.dumps({"messages": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "Hello."}]}) + "\n")
    out = run_script("get_rag_data.py", "--train", 10, "--val", 5)
    assert "rag_train.jsonl: 10 reading conversations (passages up to 1,500 characters) and 1 from wiki_train.jsonl" in out
    assert "rag_val.jsonl: 5 reading" in out
    assert len(open(tmp_path / "data" / "rag_train.jsonl").readlines()) == 11

def test_squad_downloads_once(tmp_path, monkeypatch):
    import pyarrow as pa, pyarrow.parquet as pq
    urls = []
    def download(url, path):
        urls.append(url)
        pq.write_table(pa.table({"question": ["Q?"]}), path)
        return path
    monkeypatch.setattr(get_rag_data, "download", download)
    monkeypatch.setattr(get_rag_data, "data_path", lambda name: str(tmp_path / name))
    assert get_rag_data.squad("validation") == [{"question": "Q?"}]
    assert urls == [get_rag_data.URL.format("validation")] and get_rag_data.REVISION in urls[0]

# evaluate.py rag: replies scored for holding an answer, or for declining when the passages don't have one.
def test_rag_eval(monkeypatch):
    monkeypatch.setattr(evaluate, "squad", lambda split: rows())
    questions = evaluate.rag_questions(12, none_share=0.3)
    assert len(questions) == 12 and any(a is None for *_, a in questions) and any(a for *_, a in questions)
    replies = {q: (f"The key fact is {a[0]}." if a else "I couldn't find that in the documents.") for q, _, a in questions}
    first = questions[0][0]
    replies[first] = "No idea."  # one wrong
    monkeypatch.setattr(evaluate, "chat_reply", lambda model, tok, msgs, *a: iter([replies[msgs[-1]["content"]]]))
    model = type("M", (), {"cfg": type("C", (), {"seq_len": 512})})()
    right, declined = evaluate.rag_scores(model, None, questions)
    answerable = sum(a is not None for *_, a in questions)
    assert (right, declined) == ((answerable - 1, len(questions) - answerable) if questions[0][2] else
                                 (answerable, len(questions) - answerable - 1))
    assert evaluate.serve.retrieve is None

def test_rag_eval_from_the_command_line(run_script, tmp_path, tiny_model, chat_tok, monkeypatch):
    from conftest import save_ckpt
    monkeypatch.setattr(evaluate, "squad", lambda split: rows())
    save_ckpt(tiny_model(vocab=chat_tok.vocab_size, seq_len=256), tmp_path / "c.pt", chat_tok, chat=True)
    out = run_script("evaluate.py", "rag", "c.pt", "--squad", 3)
    assert "held-out SQuAD questions" in out and "c.pt" in out
    with pytest.raises(SystemExit):
        run_script("evaluate.py", "rag")  # no models

# evaluate.py retrieval, against a fake store: indexing once, and the counts.
class FakeStore:
    def __init__(self, *a):
        self.added = {}

    def count(self):
        return sum(map(len, self.added.values()))

    def add(self, source, texts):
        self.added[source] = texts

    def search(self, question, k, max_distance, rerank=None, min_score=0.0):
        key = "-".join(question.rstrip("?").split()[-2:])  # "What is the key fact of T0 1?" -> "T0-1"
        hits = [(s, t, 0.1) for s, ts in self.added.items() for t in ts if t.endswith(f" {key}.")]
        return [(s, t, 0.5) for s, ts in self.added.items() for t in ts][:1] if rerank == "wrong" else hits[:k]

def test_retrieval_eval(monkeypatch):
    monkeypatch.setattr(evaluate, "squad", lambda split: rows())
    store = FakeStore()
    questions = evaluate.retrieval_questions(store, 5)
    assert store.count() == 24 and len(questions) == 5
    evaluate.retrieval_questions(store, 5)  # already indexed: not again
    assert evaluate.retrieval_scores(store, questions) == (5, 5, 0)
    assert evaluate.retrieval_scores(store, questions, "wrong")[2] == len(evaluate.CREATIVE)

def test_retrieval_eval_from_the_command_line(run_script, monkeypatch):
    import rag.embed, rag.rerank, rag.store
    monkeypatch.setattr(evaluate, "squad", lambda split: rows())
    monkeypatch.setattr(rag.embed, "Embedder", lambda device: None)
    monkeypatch.setattr(rag.rerank, "Reranker", lambda name, device: "wrong")
    monkeypatch.setattr(rag.store, "Store", lambda name, embed, url: FakeStore())
    out = run_script("evaluate.py", "retrieval", "--squad", 4, "--rerankers", "some/reranker")
    assert "of 4 SQuAD validation questions over 24 paragraphs" in out
    assert "embedding only" in out and "some/reranker" in out
