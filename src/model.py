import math
from dataclasses import dataclass
import torch
import torch.nn as nn
import torch.nn.functional as F

@dataclass
class Config:
    # Defaults are GPT-2 small size (~124M params). frontier comparisons use Llama 3.1 405B.
    vocab_size: int = 50304   # GPT-2's 50257 BPE tokens padded to a multiple of 64 for faster matmuls; frontier ~128K-200K
    seq_len: int = 1024       # context window in tokens; Claude takes 200K+, Llama 3.1 128K
    d_model: int = 768        # width of each token's vector (the residual stream); 405B uses 16384
    n_layers: int = 12        # stacked transformer blocks, i.e. depth; 405B has 126
    n_heads: int = 12         # attention heads, each 768/12 = 64 dims; 405B has 128 query heads sharing 8 K/V heads (GQA)
    n_kv_heads: int | None = None  # key/value heads, shared by groups of query heads (GQA); None = n_heads, plain multi-head
    ffn_mult: float = 8 / 3   # SwiGLU hidden = 8/3 * d_model so its 3 matrices cost the same as a classic 4x MLP's 2; 405B uses 3.25
    dropout: float = 0.0      # fraction of activations zeroed during training to stop memorisation; big pretraining runs use 0

# Rescales each token's vector to unit RMS, then applies a learned per-dimension gain.
# Keeps activations at a steady size through deep stacks; cheaper than LayerNorm (no mean subtraction or bias).
class RMSNorm(nn.Module):
    def __init__(self, d, eps=1e-6):
        super().__init__()
        self.eps = eps  # stops division by zero for an all-zero vector
        self.weight = nn.Parameter(torch.ones(d))

    def forward(self, x):  # in fp32 even under bf16 autocast: a mean of squares in bf16 loses too much precision
        x32 = x.float()
        return (x32 * torch.rsqrt(x32.pow(2).mean(-1, keepdim=True) + self.eps)).type_as(x) * self.weight

# Precomputes the rotation angle for every (position, dim pair) used by RoPE.
# Pair i rotates at frequency base^(-2i/head_dim): early pairs spin fast (fine position), late pairs slowly (coarse).
def rope_tables(head_dim, seq_len, base=10000.0):
    inv_freq = 1.0 / base ** (torch.arange(0, head_dim, 2).float() / head_dim)
    angles = torch.outer(torch.arange(seq_len).float(), inv_freq)  # (T, head_dim/2)
    return angles.cos(), angles.sin()

# Rotary position embedding: rotates queries and keys by their position's angles, so the q.k dot product
# depends on how far apart two tokens are rather than where they sit. No learned position weights needed.
def apply_rope(x, cos, sin):  # x: (B, heads, T, head_dim)
    T = x.shape[-2]
    cos, sin = cos[:T], sin[:T]
    x1, x2 = x[..., ::2], x[..., 1::2]  # rotate each pair of dims by a position-dependent angle
    return torch.stack((x1 * cos - x2 * sin, x1 * sin + x2 * cos), dim=-1).flatten(-2)

# Causal multi-head self-attention: each token gathers information from itself and earlier tokens.
# Each head has its own query projection, so heads can track different relationships. With grouped-query attention
# (n_kv_heads < n_heads) each group of n_heads / n_kv_heads query heads shares one key and value head: fewer K/V
# weights, and a proportionally smaller KV cache at inference, for little loss in quality.
class Attention(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.n_heads, self.head_dim = cfg.n_heads, cfg.d_model // cfg.n_heads
        self.n_kv_heads = cfg.n_kv_heads or cfg.n_heads
        assert cfg.n_heads % self.n_kv_heads == 0, "n_heads must be a multiple of n_kv_heads"
        self.kv_dim = self.n_kv_heads * self.head_dim
        self.qkv = nn.Linear(cfg.d_model, cfg.d_model + 2 * self.kv_dim, bias=False)  # W_Q, W_K, W_V in one matmul
        self.out = nn.Linear(cfg.d_model, cfg.d_model, bias=False)                    # W_O
        self.dropout = cfg.dropout

    # Split into heads, rotate q/k for position, score every query against every earlier key,
    # take the softmax-weighted mix of values, then merge the heads back into one d_model vector.
    def forward(self, x, cos, sin):
        B, T, C = x.shape
        q, k, v = self.qkv(x).split([C, self.kv_dim, self.kv_dim], dim=-1)
        q = q.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k, v = (t.view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2) for t in (k, v))
        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
        p = self.dropout if self.training else 0.0  # randomly drop attention weights while training only
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True, dropout_p=p,  # softmax(QK^T/sqrt(d) + mask) V
                                           enable_gqa=self.n_kv_heads != self.n_heads)
        return self.out(y.transpose(1, 2).reshape(B, T, C))

# Per-token MLP, where most of the parameters (and most stored "knowledge") live.
# SwiGLU: one projection, passed through SiLU, gates another elementwise, then project back down.
class FeedForward(nn.Module):  # SwiGLU
    def __init__(self, cfg):
        super().__init__()
        hidden = int(cfg.ffn_mult * cfg.d_model)
        self.w1 = nn.Linear(cfg.d_model, hidden, bias=False)  # gate
        self.w3 = nn.Linear(cfg.d_model, hidden, bias=False)  # value
        self.w2 = nn.Linear(hidden, cfg.d_model, bias=False)  # back down

    def forward(self, x):
        return self.w2(F.silu(self.w1(x)) * self.w3(x))

# One transformer layer: attention (tokens talk to each other) then feed-forward (each token thinks alone).
# Each sub-layer reads a normalised copy and adds its result back to the residual stream x.
class Block(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.norm1, self.attn = RMSNorm(cfg.d_model), Attention(cfg)
        self.norm2, self.ffn = RMSNorm(cfg.d_model), FeedForward(cfg)
        self.drop = nn.Dropout(cfg.dropout)  # nn.Dropout is a no-op in eval() mode

    def forward(self, x, cos, sin):
        x = x + self.drop(self.attn(self.norm1(x), cos, sin))  # residual + pre-norm
        return x + self.drop(self.ffn(self.norm2(x)))

# Decoder-only language model: token ids -> embeddings -> n_layers blocks -> logits over the vocabulary.
class GPT(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.embed = nn.Embedding(cfg.vocab_size, cfg.d_model)
        nn.init.normal_(self.embed.weight, std=0.02)  # default N(0,1) + tied head gives step-0 logits ~d_model, loss ~350
        self.drop = nn.Dropout(cfg.dropout)
        self.blocks = nn.ModuleList(Block(cfg) for _ in range(cfg.n_layers))
        self.norm = RMSNorm(cfg.d_model)
        self.head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        self.head.weight = self.embed.weight  # weight tying
        # Each block adds its attention and feed-forward outputs to the residual stream, so its variance grows with
        # depth; GPT-2 shrinks the init of the two layers that write to it by 1/sqrt(2 * n_layers) to compensate.
        for b in self.blocks:
            for w in (b.attn.out.weight, b.ffn.w2.weight):
                nn.init.normal_(w, std=0.02 / math.sqrt(2 * cfg.n_layers))
        cos, sin = rope_tables(cfg.d_model // cfg.n_heads, cfg.seq_len)
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)

    # idx: (B, T) token ids. Returns logits (B, T, vocab), a score for every possible next token at every
    # position, and, if targets are given, the mean cross-entropy loss: -ln(probability of the true next token).
    def forward(self, idx, targets=None):
        x = self.drop(self.embed(idx))
        for block in self.blocks:
            x = block(x, self.cos, self.sin)
        logits = self.head(self.norm(x))
        loss = None if targets is None else F.cross_entropy(logits.flatten(0, 1), targets.flatten())
        return logits, loss

    # Autoregressive sampling: predict the next token, append it, repeat max_new times.
    # temperature < 1 sharpens the distribution (safer, more repetitive); top_k bans all but the k likeliest tokens.
    @torch.no_grad()
    def generate(self, idx, max_new, temperature=0.8, top_k=50):
        for _ in range(max_new):
            logits, _ = self(idx[:, -self.cfg.seq_len:])  # crop to the context window
            logits = logits[:, -1] / temperature  # only the last position predicts the new token
            kth = torch.topk(logits, min(top_k, logits.size(-1))).values[:, [-1]]
            logits[logits < kth] = -float("inf")
            idx = torch.cat([idx, torch.multinomial(F.softmax(logits, -1), 1)], dim=1)
        return idx
