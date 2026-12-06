import pytest
import torch
from chat import ROLES, add_chat_tokens, encode_chat, fit_chat, fit_chats
from tokenizer import CharTokenizer

# 3. The chat template, loss mask, truncation and vocab growth.

CONVO = [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "What is 2+2?"},
         {"role": "assistant", "content": "4."}, {"role": "user", "content": "And 3+3?"},
         {"role": "assistant", "content": "6."}]

def decode(tok, ids):
    return tok.tok.decode(ids, skip_special_tokens=False)

def test_template_and_mask(chat_tok):
    ids, mask = encode_chat(chat_tok, CONVO)
    assert decode(chat_tok, ids) == ("<|system|>\nBe brief.\n<|user|>\nWhat is 2+2?\n<|assistant|>\n4.<|endoftext|>"
                                     "<|user|>\nAnd 3+3?\n<|assistant|>\n6.<|endoftext|>")
    # Only the assistant's words and its closing EOT are trained on; never the user, system or role markers.
    assert decode(chat_tok, [i for i, k in zip(ids, mask, strict=True) if k]) == "4.<|endoftext|>6.<|endoftext|>"

def test_generation_prompt_ends_with_assistant_cue(chat_tok):
    ids, mask = encode_chat(chat_tok, CONVO[:4], generation_prompt=True)
    assert decode(chat_tok, ids).endswith("And 3+3?\n<|assistant|>\n")
    assert not any(mask[-2:])

def test_fit_chat_cuts_at_a_reply_boundary(chat_tok):
    full = encode_chat(chat_tok, CONVO)[0]
    first_reply = encode_chat(chat_tok, CONVO[:3])[0]
    assert fit_chat(chat_tok, CONVO, len(full))[0] == full
    assert fit_chat(chat_tok, CONVO, len(full) - 1)[0] == first_reply  # second reply doesn't fit: keep the first whole
    assert fit_chat(chat_tok, CONVO, len(first_reply) - 1) is None     # not even the first reply fits

def test_add_chat_tokens_grows_vocab_and_keeps_weights(tiny_model, bpe):
    import copy
    tok, m = copy.deepcopy(bpe), tiny_model(vocab=bpe.vocab_size)
    old = m.embed.weight.detach().clone()
    add_chat_tokens(m, tok)
    assert tok.vocab_size == bpe.vocab_size + len(ROLES)  # EOT was already there
    assert m.cfg.vocab_size == tok.vocab_size == m.embed.weight.shape[0]
    assert torch.equal(m.embed.weight[:old.shape[0]], old)
    assert m.head.weight is m.embed.weight  # still tied
    assert m(torch.tensor([[tok.vocab_size - 1]]))[0].shape[-1] == tok.vocab_size

def test_char_model_cannot_be_chat_tuned(tiny_model):
    with pytest.raises(SystemExit):
        add_chat_tokens(tiny_model(vocab=5), CharTokenizer(list("abcde")))

def test_batched_fit_matches_one_at_a_time(chat_tok):
    # fit_chats encodes a whole batch in one tokenizer call; it must give exactly what fit_chat gives per conversation.
    convos = [CONVO, CONVO[1:3], [{"role": "user", "content": "line one\nline two\n\nline four"},
                                  {"role": "assistant", "content": "  spaced  \n reply \n"}],
              [{"role": "assistant", "content": ""}], CONVO[1:2]]
    for max_len in (5, 12, 20, 30, 1000):
        assert fit_chats(chat_tok, convos, max_len) == [fit_chat(chat_tok, c, max_len) for c in convos]

def test_finetune_runs_end_to_end(run_script, tmp_path, tiny_model, bpe):
    import json
    from dataclasses import asdict
    m = tiny_model(vocab=bpe.vocab_size, seq_len=64)
    torch.save({"model": m.state_dict(), "cfg": asdict(m.cfg), "tokenizer": bpe.state(), "step": 0, "val": 5.0},
               tmp_path / "base.pt")
    rows = [{"messages": [{"role": "user", "content": f"the cat {i}"}, {"role": "assistant", "content": "a dog ran"}]}
            for i in range(40)] + [{"messages": [{"role": "user", "content": "x"}, {"role": "assistant", "content": "far " * 200}]}]
    (tmp_path / "d.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    out = run_script("finetune.py", "base.pt", "--data", "d.jsonl", "--val", "d.jsonl", "--batch", 8, "--eval-every", 2,
                     "--out", "chat.pt")
    assert "d.jsonl: 40 conversations (1 dropped" in out and "steps (1 epochs of" in out
    ckpt = torch.load(tmp_path / "chat.pt")
    assert ckpt["chat"] and ckpt["cfg"]["vocab_size"] == bpe.vocab_size + len(ROLES)


def test_finetune_writes_a_result_even_if_val_never_improves(run_script, tmp_path, tiny_model, bpe):
    # lr 0 leaves the weights as they were, so val only ties the base model's and no eval saves; the run must still
    # write its output. 55 steps with no eval in between also prints the every-50-steps progress line.
    import json
    from dataclasses import asdict
    m = tiny_model(vocab=bpe.vocab_size, seq_len=64)
    torch.save({"model": m.state_dict(), "cfg": asdict(m.cfg), "tokenizer": bpe.state(), "step": 0, "val": 5.0},
               tmp_path / "base.pt")
    rows = [{"messages": [{"role": "user", "content": f"the cat {i}"}, {"role": "assistant", "content": "a dog ran"}]}
            for i in range(40)]
    (tmp_path / "d.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    out = run_script("finetune.py", "base.pt", "--data", "d.jsonl", "--val", "d.jsonl", "--batch", 8, "--epochs", 11,
                     "--eval-every", 1000, "--lr", 0, "--out", "chat.pt")
    assert "\n50 train " in out and "-> saved" not in out
    ckpt = torch.load(tmp_path / "chat.pt")
    assert ckpt["chat"] and ckpt["step"] == 54

# finetune.py's batching, called directly now that the script is importable.

def test_batches_cover_every_example_once_with_similar_lengths_together():
    import random
    from finetune import batches
    random.seed(0)
    examples = [(torch.zeros(n), None) for n in [random.randint(5, 500) for _ in range(1000)]]
    out = batches(examples, 8)
    assert sorted(i for b in out for i in b) == list(range(1000))
    spread = lambda b: max(len(examples[i][0]) for i in b) - min(len(examples[i][0]) for i in b)
    assert sum(map(spread, out)) / len(out) < 30  # vs ~400 for random batches of lengths 5-500
    assert batches(examples, 8, shuffle=False) == batches(examples, 8, shuffle=False)  # val batches are stable

def test_collate_pads_inputs_and_masks_targets():
    from finetune import collate
    ids = torch.tensor([5, 6, 7, 8], dtype=torch.int32)
    examples = [(ids, torch.tensor([-100, -100, 7, 8])), (ids[:2], torch.tensor([-100, 6]))]
    x, y = collate(examples, [0, 1], pad=99, seq_len=256)
    assert x.shape == y.shape == (2, 64)  # rounded up to a multiple of 64
    assert x[0, :3].tolist() == [5, 6, 7] and x[1, :1].tolist() == [5] and (x[1, 1:] == 99).all()
    assert y[0, :3].tolist() == [-100, 7, 8] and y[1, :1].tolist() == [6] and (y[1, 1:] == -100).all()
    assert collate(examples, [0], pad=99, seq_len=32)[0].shape == (1, 32)  # never past the context window

def test_finetune_with_the_same_seed_gives_the_same_model(run_script, tmp_path, tiny_model, bpe):
    import json
    from dataclasses import asdict
    m = tiny_model(vocab=bpe.vocab_size, seq_len=64)
    torch.save({"model": m.state_dict(), "cfg": asdict(m.cfg), "tokenizer": bpe.state(), "step": 0, "val": 5.0},
               tmp_path / "base.pt")
    rows = [{"messages": [{"role": "user", "content": f"the cat {i}"}, {"role": "assistant", "content": "a dog ran"}]}
            for i in range(24)]
    (tmp_path / "d.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    for out in ("a.pt", "b.pt"):
        run_script("finetune.py", "base.pt", "--data", "d.jsonl", "--val", "d.jsonl", "--batch", 8, "--out", out)
    a, b = (torch.load(tmp_path / f)["model"] for f in ("a.pt", "b.pt"))
    # Same new role-token rows, batch order and updates. Exact on CPU; Apple GPU kernels vary by ~1e-8 between runs,
    # while an unseeded run differs by far more.
    assert all(torch.allclose(a[k], b[k], rtol=0, atol=1e-6) for k in a)
