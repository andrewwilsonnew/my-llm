import json, sys
import pytest
from conftest import save_ckpt
from chat import encode_chat
from get_wiki_data import opening, titles
from test_calc_data import chat_file
from test_wikipedia import PROSE
from tools.wikipedia import build, connect, lookup

# 13. get_wiki_data.py: conversations that look things up in Wikipedia, with calculator and ordinary ones mixed in.

def articles(n):
    return [(f"Topic {i}", f"Topic {i} is a subject. It has a second sentence. {PROSE} {PROSE}") for i in range(n)] + [
        ("List of topics", PROSE), ("Mercury (planet)", PROSE), ("Short lead", "Short lead is a thing.")]

def test_opening_takes_a_sentence_or_two():
    assert opening("Short one. Then another. And a third.") == "Short one. Then another."
    assert opening("a" * 130 + ". Then another.") == "a" * 130 + "."
    assert opening("Born in St. Louis in 1900. Then. More.") == "Born in St. Louis in 1900. Then."
    assert opening("Served in the U.S. Navy (1940). Then. More.") == "Served in the U.S. Navy (1940). Then."

def test_validation_takes_other_articles(tmp_path):
    build(articles(400), tmp_path / "w.db")
    db = connect(tmp_path / "w.db")
    train, val = titles(db, False), titles(db, True)
    assert val and not set(train) & set(val) and len(train) + len(val) == 400  # and no list, bracket or short lead

def test_generates_lookups_whose_results_match_the_tool(run_script, tmp_path, chat_tok):
    build(articles(400), tmp_path / "data" / "wikipedia.db")
    for name in ("train", "val"):
        chat_file(tmp_path / "data" / f"chat_{name}.jsonl", 500)
    out = run_script("get_wiki_data.py", "--train", 100, "--val", 10)
    assert "wiki_train.jsonl: 100 lookup and 50 calculator conversations and 25 from" in out
    db = connect(tmp_path / "data" / "wikipedia.db")
    rows = [json.loads(line)["messages"] for line in open(tmp_path / "data" / "wiki_train.jsonl")]
    lookups = [m for m in rows if any(x.get("tool_call", "").startswith("wikipedia(") for x in m)]
    assert len(rows) == 175 and len(lookups) == 100
    for m in lookups:
        call, result, reply = m[-3:]
        assert call["tool_call"].startswith("wikipedia( ")  # a space, so the title copies token for token
        title = call["tool_call"][len("wikipedia( "):-1]
        assert result == {"role": "tool", "content": lookup(db, call["tool_call"][len("wikipedia("):-1])}
        assert result["content"].startswith(title + ": ")
        assert reply["content"].endswith(f"{title} is a subject. It has a second sentence.")  # copied from the result
        encode_chat(chat_tok, m)

def test_needs_the_index_and_the_chat_data(run_script, tmp_path):
    with pytest.raises(SystemExit, match="get_wiki_index.py"):
        run_script("get_wiki_data.py")
    build(articles(5), tmp_path / "data" / "wikipedia.db")
    with pytest.raises(SystemExit, match="get_chat_data.py"):
        run_script("get_wiki_data.py")

# evaluate.py wiki: questions about held-out articles, and whether the reply looked up the right one and quoted it.
def test_wiki_eval_scores_lookups_and_quotes(tmp_path, monkeypatch):
    import evaluate
    build(articles(400), tmp_path / "w.db")
    db = connect(tmp_path / "w.db")
    questions = evaluate.wiki_questions(db, 3)
    assert all(t in q and e == f"{t} is a subject. It has a second sentence." for q, t, e in questions)
    assert {t for _, t, _ in questions} <= set(titles(db, True))
    title, expected = questions[0][1], questions[0][2]
    replies = iter([f" [wikipedia({title.lower()}) = {lookup(db, title)}] {expected}",  # all three
                    f" [wikipedia(Topic) = {lookup(db, title)}] Not sure.",  # looked up something else, quoted nothing
                    "I think it is a subject."])  # no lookup
    monkeypatch.setattr(evaluate, "chat_reply", lambda *a: iter([next(replies)]))
    monkeypatch.setattr("tools.TOOLS", {})
    assert evaluate.wiki_scores(type("M", (), {"cfg": type("C", (), {"seq_len": 512})})(), None,
                                [(q, title, expected) for q, _, _ in questions], db) == [2, 1, 1]
    assert sys.modules["tools"].TOOLS["wikipedia"]("Topic 1").startswith("Topic 1: ")

def test_wiki_eval_runs_from_the_command_line(run_script, tmp_path, tiny_model, chat_tok, monkeypatch):
    monkeypatch.setattr("tools.TOOLS", {})
    build(articles(400), tmp_path / "data" / "wikipedia.db")
    save_ckpt(tiny_model(vocab=chat_tok.vocab_size, seq_len=256), tmp_path / "c.pt", chat_tok, chat=True)
    out = run_script("evaluate.py", "wiki", "c.pt", "--questions", 2)
    assert "of 2 questions about held-out articles" in out and "c.pt" in out
