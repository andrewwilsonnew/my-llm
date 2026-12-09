import json
import pytest
from chat import encode_chat
from tools import run_tool

# 10. get_calc_data.py: generated calculator conversations, mixed with ordinary chats that don't ask for arithmetic.

def chat_file(path, n):
    rows = [[{"role": "user", "content": f"Tell me about cats {i}"}, {"role": "assistant", "content": "Cats purr."}]
            for i in range(n)] + [[{"role": "user", "content": "What is 12 * 7?"}, {"role": "assistant", "content": "84"}],
                                  [{"role": "user", "content": "Tell me a story"}, {"role": "assistant", "content": "Once " * 500}]]
    path.write_text("".join(json.dumps({"messages": m}) + "\n" for m in rows[::-1]))  # the arithmetic one first

def test_generates_calls_whose_results_match_the_calculator(run_script, tmp_path, chat_tok):
    for name in ("train", "val"):
        chat_file(tmp_path / "data" / f"chat_{name}.jsonl", 500)
    out = run_script("get_calc_data.py", "--train", 300, "--val", 20)
    assert "calc_train.jsonl: 300 calculator conversations and 75 from" in out
    rows = [json.loads(line)["messages"] for line in open(tmp_path / "data" / "calc_train.jsonl")]
    calc = [m for m in rows if any(x.get("tool_call") for x in m)]
    assert len(rows) == 375 and len(calc) == 300
    assert not any("12 * 7" in x["content"] or "Once" in x["content"] for m in rows for x in m)  # arithmetic, long: left out
    for m in calc:
        for call, result in zip(m[:-1], m[1:], strict=True):
            if call.get("tool_call"):
                assert result["role"] == "tool" and result["content"] == run_tool(call["tool_call"])
                assert not result["content"].startswith("error")
        assert m[-1]["role"] == "assistant" and not m[-1].get("tool_call")
        encode_chat(chat_tok, m)  # every message is in the template's format
    kinds = {m[-1]["content"].split()[0] for m in calc}
    assert len(kinds) > 10  # the templates' replies all occur

def test_needs_the_chat_data_first(run_script):
    with pytest.raises(SystemExit, match="get_chat_data.py"):
        run_script("get_calc_data.py")
