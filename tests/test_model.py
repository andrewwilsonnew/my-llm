from dataclasses import asdict
import pytest
import torch
from model import Config, GPT

# 1. KV cache: cached generation must match recomputing everything. Greedy (top_k=1) makes it deterministic.

def test_cached_generation_matches_uncached(tiny_model):
    m = tiny_model(n_kv_heads=2)
    idx = torch.randint(300, (2, 5))
    n = m.cfg.seq_len - idx.shape[1]  # exactly fill the window, before any cache rebuild
    assert torch.equal(m.generate(idx, n, top_k=1, use_cache=False), m.generate(idx, n, top_k=1))

def test_cache_rebuild_matches_windowed_reference(tiny_model):
    # Past a full window the cache is rebuilt from the last 3/4 of it, so a token's context is what the cache holds,
    # not the uncached path's full window. Reference: uncached greedy over exactly that context.
    m, T = tiny_model(), 32
    idx = torch.randint(300, (1, 5))
    out = m.generate(idx, 100, top_k=1)
    ref, start, cache_len, keep = idx.clone(), 0, 0, T
    for _ in range(100):
        if cache_len in (0, T):
            start = max(0, ref.shape[1] - keep)
            cache_len, keep = ref.shape[1] - start, T - T // 4
        else:
            cache_len += 1
        logits, _ = m(ref[:, start:])
        ref = torch.cat([ref, logits[:, -1].argmax(-1, keepdim=True)], 1)
    assert torch.equal(out, ref)

# 2. sparse_targets (fine-tuning) must compute the same loss as the full output layer.

def test_sparse_targets_loss_equals_dense(tiny_model):
    m = tiny_model()
    x = torch.randint(300, (3, 32))
    y = x.clone()
    y[:, :20] = -100   # prompt positions
    y[2, 25:] = -100   # padding
    dense, sparse = m(x, y)[1], m(x, y, sparse_targets=True)[1]
    assert torch.allclose(dense, sparse, atol=1e-6)

# 8. Grouped-query attention, and checkpoints saved before n_kv_heads existed.

def test_gqa_trains_and_shrinks_qkv(tiny_model):
    full, gqa = tiny_model(), tiny_model(n_kv_heads=1)
    x = torch.randint(300, (2, 16))
    loss = gqa.train()(x, x)[1]
    loss.backward()
    assert torch.isfinite(loss) and gqa.embed.weight.grad is not None
    assert sum(p.numel() for p in gqa.parameters()) < sum(p.numel() for p in full.parameters())

def test_checkpoint_without_kv_heads_still_loads(tiny_model):
    old = tiny_model()
    cfg = asdict(old.cfg)
    del cfg["n_kv_heads"]  # as stored by checkpoints from before GQA
    new = GPT(Config(**cfg))
    new.load_state_dict(old.state_dict())  # raises on any missing key or shape mismatch
    assert new.blocks[0].attn.qkv.weight.shape == (3 * cfg["d_model"], cfg["d_model"])

# 9. Repetition penalty.

class FixedLogits(GPT):  # always predicts the same scores, so the penalty's effect on the choice is easy to read
    def forward(self, idx, targets=None, cache=None, sparse_targets=False):
        return torch.tensor([2.0, -2.0, 1.0, 0.5]).expand(idx.shape[0], idx.shape[1], 4), None

def test_repetition_penalty():
    m = FixedLogits(Config(vocab_size=4, seq_len=16, d_model=8, n_layers=1, n_heads=2))
    idx = torch.tensor([[0, 1]])  # tokens 0 (logit 2) and 1 (logit -2) are recent
    pick = lambda pen: next(m.stream(idx, 1, top_k=1, use_cache=False, repetition_penalty=pen)).item()
    assert pick(1.0) == 0   # off: the top logit wins
    assert pick(1.5) == 0   # 2 / 1.5 = 1.33 still beats token 2's 1.0
    assert pick(3.0) == 2   # 2 / 3 = 0.67 loses to 1.0; token 1 goes -2 * 3 = -6, further down, never up

def test_repetition_penalty_off_is_unchanged(tiny_model):
    m = tiny_model()
    idx = torch.randint(300, (1, 4))
    assert torch.equal(m.generate(idx, 20, top_k=1), m.generate(idx, 20, top_k=1, repetition_penalty=1.0))

def test_repetition_penalty_spares_exempt_ids():
    # EOT and role markers fill a chat prompt; penalising them would stop replies from ending (review finding 3).
    m = FixedLogits(Config(vocab_size=4, seq_len=16, d_model=8, n_layers=1, n_heads=2))
    idx = torch.tensor([[0, 1]])
    pick = lambda **kw: next(m.stream(idx, 1, top_k=1, use_cache=False, repetition_penalty=3.0, **kw)).item()
    assert pick() == 2                    # token 0 penalised below token 2
    assert pick(no_penalty_ids={0}) == 0  # exempt: keeps its full score

# Extending the context window (NTK-aware RoPE scaling) for generation past the trained length.

def test_extend_context_raises_rope_base_and_tables(tiny_model):
    m = tiny_model(seq_len=32)  # head_dim 12
    m.extend_context(64)
    assert m.cfg.seq_len == 64 and m.cos.shape == m.sin.shape == (64, 6)
    assert m.cfg.rope_base == pytest.approx(10000 * 2 ** (12 / 10))
    rebuilt = GPT(m.cfg)  # a model built from the extended config has the same tables
    assert torch.equal(rebuilt.cos, m.cos) and torch.equal(rebuilt.sin, m.sin)
    m.extend_context(48)  # never shrinks
    assert m.cfg.seq_len == 64

def test_extended_model_generates_past_its_trained_window_with_the_cache(tiny_model):
    m = tiny_model(seq_len=32)
    m.extend_context(96)
    idx = torch.randint(0, 300, (1, 5))
    out = m.generate(idx, 80, top_k=1)  # to position 85, past the trained 32, before any cache rebuild
    assert out.shape == (1, 85) and torch.equal(out, m.generate(idx, 80, top_k=1, use_cache=False))

def test_config_without_rope_base_still_loads(tiny_model):
    from dataclasses import asdict
    m = tiny_model()
    cfg = {k: v for k, v in asdict(m.cfg).items() if k != "rope_base"}  # saved before rope_base existed
    old = GPT(Config(**cfg))
    old.load_state_dict(m.state_dict())
    assert old.cfg.rope_base == 10000.0 and torch.equal(old.cos, m.cos)
