import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from chat import add_chat_tokens
from conftest import save_ckpt
from evaluate import answer_loss, calc_questions, chat_cases, held_out_articles, loss_by_position, score_reply
from tokenizer import EOT
from wikiclean import format_article

# evaluate.py, which reproduces the README's long-context tables, on tiny random models and a tiny shard.

def shard(tmp_path, n=600):
    rows = [{"title": f"Article {i}", "text": f"Article {i} is about the cat {i}. " * 40 if i % 3 else "Short."}
            for i in range(n)]
    pq.write_table(pa.Table.from_pylist(rows), tmp_path / "s.parquet")
    return rows

def test_held_out_articles_are_every_200th_and_long_enough(tmp_path, bpe):
    rows = shard(tmp_path)
    seqs = held_out_articles(str(tmp_path / "s.parquet"), bpe, 64)
    held = [r for i, r in enumerate(rows) if i % 200 == 199 and len(bpe.encode(format_article(r["title"], r["text"]))) > 64]
    assert [bpe.decode(s) for s in seqs] == [bpe.decode(bpe.encode(format_article(r["title"], r["text"]))[:65]) for r in held]
    assert all(len(s) == 65 for s in seqs) and len(seqs) == 2  # articles 199 and 599; 399 is short
    assert len(held_out_articles(str(tmp_path / "s.parquet"), bpe, 64, limit=1)) == 1

def test_format_article_matches_get_wikipedia(tmp_path):
    prose = "The bridge was built in 1932 and carried the main road over the river until it was replaced."
    assert format_article("Bridge", f"{prose}\n\nReferences\n") == f"Bridge\n\n{prose}\n{EOT}\n"

def test_loss_by_position_buckets_up_to_the_models_window(tiny_model, bpe):
    seqs = [list(range(5, 70))] * 3  # 64 positions
    assert len(loss_by_position(tiny_model(vocab=bpe.vocab_size, seq_len=64), seqs, bucket=16)) == 4
    assert len(loss_by_position(tiny_model(vocab=bpe.vocab_size, seq_len=32), seqs, bucket=16)) == 2  # its own window

def test_answer_loss_reports_whether_the_fact_survived_trimming(tiny_model, chat_tok):
    import copy
    tok = copy.deepcopy(chat_tok)
    model = tiny_model(vocab=300, seq_len=128)
    add_chat_tokens(model, tok)
    label, convo, answer, needle = next(c for c in chat_cases() if c[0] == "recall after 12 turns")
    loss, kept = answer_loss(model, tok, convo, answer, reply_tokens=32, needle=needle)
    assert loss > 0 and not kept  # 128 tokens can't hold 12 turns: the first one, with the fact, goes
    model.extend_context(4096)
    assert answer_loss(model, tok, convo, answer, reply_tokens=32, needle=needle)[1]  # a wide window keeps it

def test_evaluate_runs_both_evals_from_the_command_line(run_script, tmp_path, tiny_model, bpe, chat_tok):
    import copy
    shard(tmp_path)
    save_ckpt(tiny_model(vocab=bpe.vocab_size, seq_len=32), tmp_path / "a.pt", bpe)
    save_ckpt(tiny_model(vocab=bpe.vocab_size, seq_len=64, seed=1), tmp_path / "b.pt", bpe)
    out = run_script("evaluate.py", "positions", "a.pt", "b.pt", "--shard", "s.parquet", "--length", 64, "--stretch")
    assert "on 2 held-out articles" in out and "a.pt stretched to 64" in out and "b.pt (64)" in out
    tok = copy.deepcopy(chat_tok)
    m = tiny_model(vocab=300, seq_len=2048)
    add_chat_tokens(m, tok)
    save_ckpt(m, tmp_path / "c.pt", tok, chat=True)
    out = run_script("evaluate.py", "chat", "c.pt")
    assert "recall after 12 turns" in out and "river after 0 turns" in out
    with pytest.raises(SystemExit, match="share a tokenizer"):
        run_script("evaluate.py", "positions", "a.pt", "c.pt", "--shard", "s.parquet")

def test_positions_says_when_no_article_is_long_enough(run_script, tmp_path, tiny_model, bpe):
    shard(tmp_path)
    save_ckpt(tiny_model(vocab=bpe.vocab_size), tmp_path / "a.pt", bpe)
    with pytest.raises(SystemExit, match="no held-out article"):
        run_script("evaluate.py", "positions", "a.pt", "--shard", "s.parquet", "--length", 100000)

# calc: fresh questions of every kind, and scoring that counts only the model's own words, not the calculator's.
def test_calc_questions_cover_each_kind_with_the_calculators_answer():
    qs = calc_questions(3)
    assert len(qs) == 3 * 10 and len({k for k, _, _ in qs}) == 10
    assert qs[0][1] != calc_questions(3, seed=0)[0][1]  # not the training data's seed

def test_score_reply_ignores_the_shown_calculator_result():
    assert score_reply(" [calculator(17 * 23) = 391] 17 * 23 = 391.", "391") == (True, True)
    assert score_reply(" [calculator(17 * 23) = 391] I don't know.", "391") == (False, True)
    assert score_reply("It is 5,771,316,048.", "5771316048") == (True, False)
    assert score_reply("Each pays £12.35.", "12.345") == (True, False)  # money: right to the penny
    assert score_reply("About 12.", "12.345") == (False, False)

def test_calc_eval_runs_from_the_command_line(run_script, tmp_path, tiny_model, chat_tok):
    m = tiny_model(vocab=chat_tok.vocab_size, seq_len=256)
    save_ckpt(m, tmp_path / "c.pt", chat_tok, chat=True)
    out = run_script("evaluate.py", "calc", "c.pt", "--per-kind", 1)
    assert "of 1 questions of each kind" in out and "shopping" in out and "of 10" in out
