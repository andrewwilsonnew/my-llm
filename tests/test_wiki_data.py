import json, sys
import pytest
from conftest import save_ckpt
from chat import encode_chat
from get_wiki_data import asks_a_fact, opening, titles
from test_wikipedia import PROSE
from tools.wikipedia import build, connect, lookup

# 13. get_wiki_data.py: conversations that look things up in Wikipedia, with calculator and ordinary ones mixed in.

def articles(n):
    return [(f"Topic {i}", f"Topic {i} is a subject. It has a second sentence. {PROSE} {PROSE}") for i in range(n)] + [
        ("List of topics", PROSE), ("Mercury (planet)", PROSE), ("Short lead", "Short lead is a thing.")]

# Ordinary chats, the factual ones (which the lookups are for) first, so the mix must pass over them.
def chat_file(path, n):
    rows = ([[{"role": "user", "content": f"Who was person {i}?"}, {"role": "assistant", "content": "Someone."}]
             for i in range(20)]
            + [[{"role": "user", "content": f"Help me plan a trip {i}"}, {"role": "assistant", "content": "Go by train."}]
               for i in range(n)]
            + [[{"role": "user", "content": f"Write a haiku about rain {i}."}, {"role": "assistant", "content": "Rain."}]
               for i in range(3)])
    path.write_text("".join(json.dumps({"messages": m}) + "\n" for m in rows))

def test_asks_a_fact():
    ask = lambda text: asks_a_fact([{"role": "system", "content": "Be kind."}, {"role": "user", "content": text}])
    assert all(map(ask, ["What is a cat?", "who wrote Hamlet", "Tell me about Rome.", "How many legs has a spider?",
                         "Describe Paris.", "Is the sun a star?"]))
    assert not any(map(ask, ["Write a haiku about autumn.", "Rewrite this sentence.", "Hi", "Whatever you like.",
                             "How do I bake bread?", "Help me plan a trip."]))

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
    assert "wiki_train.jsonl: 100 lookup, 50 calculator and 6 short creative conversations and 75 from" in out
    db = connect(tmp_path / "data" / "wikipedia.db")
    rows = [json.loads(line)["messages"] for line in open(tmp_path / "data" / "wiki_train.jsonl")]
    lookups = [m for m in rows if any(x.get("tool_call", "").startswith("wikipedia(") for x in m)]
    assert len(rows) == 231 and len(lookups) == 100
    assert sum(m[0]["content"] == "Write a haiku about rain 0." for m in rows) == 2  # every short creative one, twice
    assert not any(m[0]["content"].startswith("Who was person") for m in rows)  # factual chats: the lookup's job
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
    chat_file(tmp_path / "data" / "chat_val.jsonl", 5)
    out = run_script("evaluate.py", "wiki", "c.pt", "--questions", 2, "--requests", 3)
    assert "of 2 questions about held-out articles" in out and "of 3 ordinary requests" in out and "c.pt" in out

def test_tool_calls_counts_replies_that_call_one(monkeypatch):
    import evaluate
    replies = iter([" [calculator(1 + 1) = 2] 2.", "A poem.", " [wikipedia( Autumn) = Autumn: ...] Autumn."])
    monkeypatch.setattr(evaluate, "chat_reply", lambda *a: iter([next(replies)]))
    model = type("M", (), {"cfg": type("C", (), {"seq_len": 512})})()
    assert evaluate.tool_calls(model, None, ["a", "b", "c"]) == 2
