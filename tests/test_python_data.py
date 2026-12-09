import json, random
from conftest import wiki_mix
import pytest
import evaluate
from chat import encode_chat
from get_python_data import KINDS, as_call, ordinal, output, python_conversation
from tools.python import run_unsandboxed, source
from test_python_tool import docker_up

# 17. get_python_data.py and evaluate.py python: questions answered by running code, and the score for it.

def test_ordinal():
    assert [ordinal(n) for n in (1, 2, 3, 4, 11, 12, 13, 21, 22, 101, 111)] == \
        ["1st", "2nd", "3rd", "4th", "11th", "12th", "13th", "21st", "22nd", "101st", "111th"]

def test_every_kind_runs_and_its_reply_copies_the_output():
    r = random.Random(0)
    for kind in KINDS:
        for _ in range(5):
            question, code, reply = kind(r)
            out = output(code)
            assert out != "(no output)" and "Error" not in out
            assert source(as_call(code)[len("python("):-1]) == code  # the escaped one-line call runs as written
            assert out in reply(out) or out in ("True", "False")

def test_conversations(chat_tok):
    r = random.Random(1)
    plain, forgot = python_conversation(r), python_conversation(r, forgot=True)
    assert [m["role"] for m in plain] == ["user", "assistant", "tool", "assistant"]
    assert plain[1]["tool_call"].startswith("python(") and "\n" not in plain[1]["tool_call"]
    assert [m["role"] for m in forgot] == ["user", "assistant", "tool", "assistant", "tool", "assistant"]
    assert forgot[2]["content"] == "(no output)" and "print(" in forgot[3]["tool_call"] and "print(" not in forgot[1]["tool_call"].rsplit("\\n", 1)[-1]
    assert forgot[4]["content"] in forgot[5]["content"] or forgot[4]["content"] in ("True", "False")
    for c in (plain, forgot):
        encode_chat(chat_tok, c)

def test_get_python_data_adds_to_the_wiki_mix(run_script, tmp_path):
    with pytest.raises(SystemExit, match="get_wiki_data.py"):
        run_script("get_python_data.py")
    wiki_mix(tmp_path / "data")
    out = run_script("get_python_data.py", "--train", 30, "--val", 5, "--forgot", 0.5)
    assert "python_train.jsonl: 30 python conversations and 1 from wiki_train.jsonl" in out
    rows = [json.loads(line)["messages"] for line in open(tmp_path / "data" / "python_train.jsonl")]
    assert len(rows) == 31 and 0 < sum(len(m) == 6 for m in rows) < 30  # some forgot to print

@pytest.mark.skipif(not docker_up, reason="needs a running Docker")
def test_output_is_what_the_sandbox_returns():
    from tools.python import available, run_python
    assert available() == (True, "")  # pulls the image if it isn't here, as serve.py does before offering the tool
    r = random.Random(2)
    for kind in KINDS:
        code = kind(r)[1]
        assert run_python(as_call(code)[len("python("):-1]) == output(code), kind.__name__

def test_run_unsandboxed_matches_the_sandboxs_results():
    assert run_unsandboxed(r"for i in range(3):\n    print(i)") == "0\n1\n2"
    assert run_unsandboxed("x = 1") == "(no output)"
    assert run_unsandboxed("1/0").endswith("ZeroDivisionError: division by zero")
    assert run_unsandboxed("import time\nprint('started', flush=True)\ntime.sleep(5)", timeout=1) == \
        "started\nerror: stopped after 1 seconds or for using too much memory"

def test_python_eval_scores(monkeypatch):
    questions = evaluate.python_questions(1)
    assert len(questions) == len(KINDS) and {k for k, *_ in questions} == {k.__name__ for k in KINDS}
    prime = next(q for q in questions if q[0] == "is_prime")
    assert prime[2] in ("Yes", "No")
    replies = {}
    for i, (_, question, answer) in enumerate(questions):
        replies[question] = (f" [python(print(1)) = {answer}] It is {answer}." if i % 3 == 0 else
                             " [python(1/0) = Traceback ... ZeroDivisionError: division by zero] Sorry." if i % 3 == 1 else
                             "No idea.")
    monkeypatch.setattr(evaluate, "chat_reply", lambda model, tok, msgs, *a: iter([replies[msgs[-1]["content"]]]))
    model = type("M", (), {"cfg": type("C", (), {"seq_len": 512})})()
    scores = evaluate.python_scores(model, None, questions, run=None)
    called, ran, right = (sum(s[i] for s in scores.values()) for i in range(3))
    n = len(questions)
    assert called == len(range(0, n, 3)) + len(range(1, n, 3)) and ran == len(range(0, n, 3))
    assert right >= len(range(0, n, 3))  # "No idea." can still hold a "No" for is_prime

def test_python_eval_from_the_command_line(run_script, tmp_path, tiny_model, chat_tok, monkeypatch):
    from conftest import save_ckpt
    import tools.python
    monkeypatch.setattr(tools.python, "available", lambda: (False, "no Docker"))
    monkeypatch.setattr("tools.TOOLS", {})
    save_ckpt(tiny_model(vocab=chat_tok.vocab_size, seq_len=256), tmp_path / "c.pt", chat_tok, chat=True)
    out = run_script("evaluate.py", "python", "c.pt", "--per-kind", 1)
    assert "unsandboxed: no Docker here" in out and "of 15" in out
