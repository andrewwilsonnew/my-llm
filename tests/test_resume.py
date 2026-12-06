import torch
from model import Config, GPT

# 5. Resuming training: from the latest checkpoint, and from one saved before the optimizer gained a no-decay group
# (that schedule held one LR per group, and loading it into two groups crashed the scheduler).

TINY = ["--d-model", 32, "--layers", 1, "--heads", 2, "--seq-len", 32, "--batch", 4, "--dropout", 0]

def test_resume_from_last_checkpoint(run_script, tmp_path, tiny_text):
    (tmp_path / "t.txt").write_text(tiny_text)
    first = run_script("train.py", "t.txt", 20, *TINY, "--out", "t.pt")
    assert "19 train" in first and (tmp_path / "t.last.pt").exists()
    ckpt = torch.load(tmp_path / "t.last.pt")
    assert ckpt["step"] == 19 and ckpt["windows"]["pos"] == 20 * 4
    out = run_script("train.py", "t.txt", 30, "--resume", "t.last.pt", "--out", "t.pt")
    assert "resumed from t.last.pt at step 20" in out and "window 80/" in out and "29 train" in out

def test_resume_from_old_format_checkpoint(run_script, tmp_path, tiny_text):
    (tmp_path / "t.txt").write_text(tiny_text)
    run_script("train.py", "t.txt", 5, *TINY, "--out", "t.pt")
    new = torch.load(tmp_path / "t.last.pt")
    # Rebuild it the old way: one AdamW parameter group, its one-LR schedule, no window position or best_val.
    model = GPT(Config(**new["cfg"]))
    model.load_state_dict(new["model"])
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 1.0)
    old = {k: new[k] for k in ("model", "cfg", "tokenizer", "step", "val")} | {"opt": opt.state_dict(), "sched": sched.state_dict()}
    torch.save(old, tmp_path / "old.pt")
    out = run_script("train.py", "t.txt", 10, "--resume", "old.pt", "--out", "r.pt")
    assert "optimizer state not restored (old checkpoint format)" in out and "9 train" in out

def test_resume_reuses_a_bpe_chars_cache(run_script, tmp_path, tiny_text):
    # A --bpe-chars cache records how its tokenizer was trained; a resume (whose tokenizer comes from the checkpoint)
    # must still match it rather than re-tokenize the corpus (review finding 1).
    (tmp_path / "t.txt").write_text(tiny_text)
    bpe = ["--bpe", 300, "--bpe-chars", 5000]
    assert "tokenizing" in run_script("train.py", "t.txt", *bpe, "--tokenize-only")
    assert "tokens from" in run_script("train.py", "t.txt", 5, *bpe, *TINY, "--out", "t.pt")
    for flags in (bpe, ["--bpe", 300]):  # with the same flags, or without --bpe-chars
        out = run_script("train.py", "t.txt", 8, *flags, "--resume", "t.last.pt", "--out", "t.pt")
        assert "tokens from" in out and "tokenizing" not in out

def test_progress_line_every_100_steps_between_evals(run_script, tmp_path, tiny_text):
    (tmp_path / "t.txt").write_text(tiny_text)
    out = run_script("train.py", "t.txt", 102, *TINY, "--out", "t.pt")
    lines = out.splitlines()
    assert any(l.startswith("100 train ") and " val " not in l for l in lines)  # evals are at 0, 250, ... and the end
    assert any(l.startswith("101 train ") and " val " in l for l in lines)
