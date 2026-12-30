"""Mini-Project 02: Mini-Llama Decoder-Only Transformer.

Read mini_projects/02_transformer_block/SPEC.md for full specs, then run:
    python mini_projects/02_transformer_block/model.py
"""

from dataclasses import dataclass
import torch
import torch.nn as nn
import torch.nn.functional as F


def precompute_rope_freqs(
    head_dim: int, max_seq_len: int, base: float = 10000.0
) -> tuple[torch.Tensor, torch.Tensor]:
    """Precompute (cos, sin) tables of shape (max_seq_len, head_dim // 2)."""
    if head_dim % 2 != 0:
        raise ValueError("head_dim must be even for RoPE")
    # TODO: build inv_freq, positions t, outer product freqs, return (cos, sin)
    pairs = torch.arange(0, head_dim, 2, dtype=torch.float32)
    inv_freq = 1.0 / (base ** (pairs / head_dim))

    positions = torch.arange(max_seq_len, dtype=torch.float32)
    freqs = torch.outer(positions, inv_freq)

    cos = freqs.cos()
    sin = freqs.sin()
    return cos, sin


def apply_rope(
    x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> torch.Tensor:
    """Apply split-half RoPE rotation to x of shape (B, n_heads, T, head_dim)."""
    # TODO: split x into x1, x2 along dim=-1; broadcast cos, sin to (1, 1, T, head_dim // 2)
    # return cat([x1*cos - x2*sin, x1*sin + x2*cos], dim=-1)
    d = x.size(-1)
    x1 = x[..., :d//2]
    x2 = x[..., d//2:]
    cos = cos.unsqueeze(0).unsqueeze(0)
    sin = sin.unsqueeze(0).unsqueeze(0)
    return torch.cat([x1*cos - x2*sin, x1*sin + x2*cos], dim=-1)

def repeat_kv(x: torch.Tensor, n_rep: int) -> torch.Tensor:
    """Expand KV heads from (B, n_kv_heads, T, head_dim) -> (B, n_kv_heads * n_rep, T, head_dim)."""
    if n_rep == 1:
        return x
    # TODO: repeat each KV head n_rep times along dim=1 (e.g., repeat_interleave or expand+reshape)
    batch, n_kv_heads, seq_len, head_dim = x.shape
    x = x.unsqueeze(2)
    x = x.expand(batch, n_kv_heads, n_rep, seq_len, head_dim)
    return x.reshape(batch, n_rep * n_kv_heads, seq_len, head_dim)

class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        # TODO: initialize learnable self.weight of shape (dim,) to ones
        self.weight = torch.ones(dim,)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply RMS normalization along the last dimension."""
        # TODO: compute mean square in float32, rsqrt(mean_sq + eps), multiply by x and self.weight
        mean_sq = torch.mean(x**2, dim=-1, keepdim=True, dtype=torch.float32)
        
        x = (x * torch.rsqrt(mean_sq + self.eps)) * self.weight
        return x


class SwiGLU(nn.Module):
    def __init__(self, dim: int, hidden_dim: int) -> None:
        super().__init__()
        # TODO: initialize w_gate, w_up (dim -> hidden_dim) and w_down (hidden_dim -> dim), bias=False
        self.w_gate = nn.Linear(dim, hidden_dim, bias=False)
        self.w_up = nn.Linear(dim, hidden_dim, bias=False)
        self.w_down = nn.Linear(hidden_dim, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Compute w_down(silu(w_gate(x)) * w_up(x))."""
        # TODO: implement SwiGLU forward pass
        return self.w_down(F.silu(self.w_gate(x)) * self.w_up(x))

@dataclass
class ModelConfig:
    vocab_size: int = 1024
    dim: int = 128
    n_layers: int = 4
    n_heads: int = 4
    n_kv_heads: int = 2
    hidden_dim: int = 384
    max_seq_len: int = 128
    norm_eps: float = 1e-6


# TODO: Import or copy your verified helpers from concepts/02_transformer_block/
# - RMSNorm
# - SwiGLU
# - precompute_rope_freqs
# - apply_rope
# - repeat_kv


class GroupedQueryAttention(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        assert config.dim % config.n_heads == 0, "dim must be divisible by n_heads"
        assert config.n_heads % config.n_kv_heads == 0, "n_heads must be divisible by n_kv_heads"
        # TODO: define w_q, w_k, w_v, w_o (bias=False) and store head counts / head_dim
        self.head_dim = config.dim // config.n_heads
        self.n_kv_heads = config.n_kv_heads
        self.n_heads = config.n_heads
        self.w_q = nn.Linear(config.dim, config.n_heads * self.head_dim, bias=False)
        self.w_k = nn.Linear(config.dim, config.n_kv_heads * self.head_dim, bias=False)
        self.w_v = nn.Linear(config.dim, config.n_kv_heads * self.head_dim, bias=False)
        self.w_o = nn.Linear(config.n_heads * self.head_dim, config.dim, bias=False)

    def forward(
        self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
    ) -> torch.Tensor:
        # TODO: project -> reshape/transpose -> apply RoPE -> repeat KV -> causal attention -> merge -> w_o
        B, T, dim = x.shape
        q = self.w_q(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.w_k(x).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.w_v(x).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)

        q = apply_rope(q, cos[:T], sin[:T])
        k = apply_rope(k, cos[:T], sin[:T])

        if self.n_kv_heads < self.n_heads:
            n_rep = self.n_heads // self.n_kv_heads
            k = repeat_kv(k, n_rep)
            v = repeat_kv(v, n_rep)

        attn_out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        attn_out = attn_out.transpose(1, 2).contiguous().view(B, T, dim)
        return self.w_o(attn_out)



class TransformerBlock(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        # TODO: attn_norm, attn, ffn_norm, ffn
        self.attn_norm = RMSNorm(config.dim, eps=config.norm_eps)
        self.attn = GroupedQueryAttention(config)
        self.ffn_norm = RMSNorm(config.dim, eps=config.norm_eps)
        self.ffn = SwiGLU(config.dim, config.hidden_dim)


    def forward(
        self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
    ) -> torch.Tensor:
        # TODO: pre-norm residual connections for attention and SwiGLU FFN
        x = x + self.attn(self.attn_norm(x), cos, sin)
        x = x + self.ffn(self.ffn_norm(x))
        return x


class MiniLlama(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.config = config
        # TODO: tok_emb, layers (ModuleList), norm, lm_head (tied to tok_emb.weight), RoPE buffers
        self.tok_emb = nn.Embedding(config.vocab_size, config.dim)
        self.layers = nn.ModuleList([
            TransformerBlock(config) for _ in range(config.n_layers)
        ])
        self.norm = RMSNorm(config.dim, eps=config.norm_eps)
        self.lm_head = nn.Linear(config.dim, config.vocab_size, bias=False)
        self.lm_head.weight = self.tok_emb.weight

        head_dim = config.dim // config.n_heads
        cos, sin = precompute_rope_freqs(head_dim, config.max_seq_len)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)


    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        # TODO: check T <= max_seq_len -> embed -> blocks -> final norm -> lm_head
        B, T = idx.shape
        if T > self.config.max_seq_len:
            raise ValueError(f"Sequence length {T} exceeds max_seq_len {self.config.max_seq_len}")
        
        x = self.tok_emb(idx)
        for layer in self.layers:
            x = layer(x, self.rope_cos, self.rope_sin)
        x = self.norm(x)
        return self.lm_head(x)

if __name__ == "__main__":
    torch.manual_seed(42)
    cfg = ModelConfig(
        vocab_size=256,
        dim=64,
        n_layers=2,
        n_heads=4,
        n_kv_heads=2,
        hidden_dim=172,
        max_seq_len=64,
    )
    model = MiniLlama(cfg)
    model.eval()

    # 1. Shape check
    B, T = 2, 32
    idx = torch.randint(0, cfg.vocab_size, (B, T))
    logits = model(idx)
    assert logits.shape == (B, T, cfg.vocab_size), f"Expected {(B, T, cfg.vocab_size)}, got {logits.shape}"

    # 2. Weight tying check
    assert model.lm_head.weight is model.tok_emb.weight, "lm_head.weight must be tied to tok_emb.weight"

    # 3. Causal invariance check (changing future token must not affect past logits)
    idx_mod = idx.clone()
    idx_mod[:, -1] = (idx_mod[:, -1] + 1) % cfg.vocab_size
    with torch.no_grad():
        logits_orig = model(idx)
        logits_mod = model(idx_mod)
    assert torch.allclose(
        logits_orig[:, :-1, :], logits_mod[:, :-1, :], atol=1e-5
    ), "Future leakage detected! Causal masking is broken."

    # 4. Gradient flow check
    model.train()
    logits = model(idx)
    loss = F.cross_entropy(logits[:, :-1, :].reshape(-1, cfg.vocab_size), idx[:, 1:].reshape(-1))
    loss.backward()
    assert model.tok_emb.weight.grad is not None and torch.isfinite(model.tok_emb.weight.grad).all()
    assert model.layers[0].attn.w_q.weight.grad is not None and model.layers[0].attn.w_q.weight.grad.abs().sum() > 0

    # 5. Context limit check
    try:
        model(torch.randint(0, cfg.vocab_size, (1, cfg.max_seq_len + 1)))
        raise AssertionError("Expected ValueError when T > max_seq_len")
    except ValueError:
        pass

    n_params = sum(p.numel() for p in model.parameters())
    print(f"All Mini-Project 02 acceptance tests passed! Total trainable params: {n_params:,}")
