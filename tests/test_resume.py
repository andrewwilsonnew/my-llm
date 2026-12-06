import re
import pytest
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

# Review fixes: seeded runs, lean best checkpoints, and clear errors for texts too small to train on.

def losses(out):  # (step, train loss, val loss) from each eval line
    return [tuple(line.split()[i] for i in (0, 2, 4)) for line in out.splitlines() if re.match(r"\d+ train .* val ", line)]

def test_the_same_command_gives_the_same_run(run_script, tmp_path, tiny_text):
    (tmp_path / "t.txt").write_text(tiny_text)
    runs = [losses(run_script("train.py", "t.txt", 12, *TINY, "--dropout", 0.1, "--out", f"{n}.pt")) for n in "ab"]
    assert runs[0] == runs[1] and len(runs[0]) == 2  # evals at steps 0 and 11: identical weights, dropout and data
    other = losses(run_script("train.py", "t.txt", 12, *TINY, "--dropout", 0.1, "--seed", 1, "--out", "c.pt"))
    assert other != runs[0]

def test_best_checkpoint_has_no_optimizer_state_and_cannot_be_resumed(run_script, tmp_path, tiny_text):
    (tmp_path / "t.txt").write_text(tiny_text)
    run_script("train.py", "t.txt", 5, *TINY, "--out", "t.pt")
    best, last = torch.load(tmp_path / "t.pt"), torch.load(tmp_path / "t.last.pt")
    assert "opt" not in best and "sched" not in best and {"opt", "sched"} <= last.keys()
    assert (tmp_path / "t.pt").stat().st_size < (tmp_path / "t.last.pt").stat().st_size / 2
    with pytest.raises(SystemExit, match="resume from the <out>.last.pt"):
        run_script("train.py", "t.txt", 10, "--resume", "t.pt")

def test_short_val_text_is_a_clear_error(run_script, tmp_path, tiny_text):
    (tmp_path / "t.txt").write_text(tiny_text)
    with pytest.raises(SystemExit, match="val text too short"):
        run_script("train.py", "t.txt", 5, *TINY[:-6], "--seq-len", 2000, "--batch", 1, "--val-frac", 0.05)

def test_no_val_documents_is_a_clear_error(run_script, tmp_path):
    from tokenizer import EOT
    (tmp_path / "d.txt").write_text("".join(f"Document {i} about cats.\n{EOT}\n" for i in range(5)))
    with pytest.raises(SystemExit, match="no validation tokens"):  # every 10th document is val; there are only 5
        run_script("train.py", "d.txt", "--tokenize-only")

def test_short_train_text_is_a_clear_error(run_script, tmp_path, tiny_text):
    (tmp_path / "t.txt").write_text(tiny_text)
    with pytest.raises(SystemExit, match="train text too short for --batch 100000"):
        run_script("train.py", "t.txt", 5, *TINY[:-4], "--batch", 100000)

def test_resumed_run_matches_an_uninterrupted_one(run_script, tmp_path, tiny_text, monkeypatch):
    # Keep a copy of .last.pt from the step-0 eval, then resume from it: with dropout on, the resumed run only matches
    # if it restores the random state (dropout masks), as well as the weights, optimizer, schedule and data position.
    import shutil
    import common, train
    def save_and_keep(obj, path):
        common.atomic_save(obj, path)
        if path.endswith(".last.pt") and obj["step"] == 0:
            shutil.copy(path, tmp_path / "step0.last.pt")
    monkeypatch.setattr(train, "atomic_save", save_and_keep)
    (tmp_path / "t.txt").write_text(tiny_text)
    flags = ["t.txt", 12, *TINY[:-2], "--dropout", 0.2]
    whole = losses(run_script("train.py", *flags, "--out", "a.pt"))
    resumed = losses(run_script("train.py", *flags, "--resume", "step0.last.pt", "--out", "b.pt"))
    assert resumed == whole[1:] and len(whole) == 2  # the step-11 eval: identical train and val loss

def test_checkpoints_default_to_the_data_folder(run_script, tmp_path, tiny_text):
    (tmp_path / "t.txt").write_text(tiny_text)  # a text anywhere; its token cache goes beside it
    run_script("train.py", "t.txt", 3, *TINY)
    # The best model as .safetensors (weights and metadata), the resumable state as a torch .last.pt.
    assert sorted(p.name for p in (tmp_path / "data").iterdir()) == ["ckpt.last.pt", "ckpt.safetensors"]
    from common import load_checkpoint
    _, _, ckpt = load_checkpoint(str(tmp_path / "data" / "ckpt.safetensors"))
    assert ckpt["step"] == 2 and "opt" not in ckpt
    assert (tmp_path / "t.char.tokens.bin").exists()

# --init-from: a new run from a model's weights, here stretching its 32-token context to 64.

def test_init_from_starts_a_new_run_from_a_models_weights_at_a_longer_context(run_script, tmp_path, tiny_text):
    from common import load_checkpoint
    (tmp_path / "t.txt").write_text(tiny_text)
    run_script("train.py", "t.txt", 5, *TINY, "--out", "base.safetensors")
    base, base_tok, _ = load_checkpoint(str(tmp_path / "base.safetensors"))
    out = run_script("train.py", "t.txt", 3, "--init-from", "base.safetensors", "--seq-len", 64, "--batch", 2,
                     "--lr", 0, "--out", "long.safetensors")  # lr 0: the weights stay the base model's
    assert "initialised from base.safetensors: context 32 -> 64" in out and "\n0 train " in out  # a new run, step 0
    long, long_tok, ckpt = load_checkpoint(str(tmp_path / "long.safetensors"))
    assert ckpt["cfg"]["seq_len"] == 64 and ckpt["cfg"]["rope_base"] > 10000 and long_tok.state() == base_tok.state()
    assert ckpt["init_from"] == "base.safetensors"  # where the run started, kept in the file
    assert all(torch.equal(v, base.state_dict()[k]) for k, v in long.state_dict().items())
    assert long.cos.shape[0] == 64  # rebuilt from the saved config: the stretched RoPE base, not the default

def test_init_from_and_resume_are_exclusive(run_script, tmp_path, tiny_text):
    (tmp_path / "t.txt").write_text(tiny_text)
    with pytest.raises(SystemExit, match="pick one"):
        run_script("train.py", "t.txt", "--init-from", "a.pt", "--resume", "b.last.pt")
