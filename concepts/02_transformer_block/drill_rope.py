"""Stage 2 Concept Drill 2: Rotary Positional Embeddings (RoPE).

Read concepts/02_transformer_block/README.md for exact math & specs, then run:
    python concepts/02_transformer_block/drill_rope.py
"""

import torch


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


if __name__ == "__main__":
    torch.manual_seed(0)
    B, H, T, D = 2, 4, 16, 32
    max_seq_len = 64

    # 1. Precompute shape checks
    cos, sin = precompute_rope_freqs(D, max_seq_len)
    assert cos.shape == (max_seq_len, D // 2), f"Expected {(max_seq_len, D // 2)}, got {cos.shape}"
    assert sin.shape == (max_seq_len, D // 2), f"Expected {(max_seq_len, D // 2)}, got {sin.shape}"
    # Position 0 must have angle 0 -> cos=1, sin=0
    assert torch.allclose(cos[0], torch.ones(D // 2), atol=1e-6), "cos at pos 0 must be 1"
    assert torch.allclose(sin[0], torch.zeros(D // 2), atol=1e-6), "sin at pos 0 must be 0"

    # 2. Rotation invariants
    x = torch.randn(B, H, T, D)
    x_rot = apply_rope(x, cos[:T], sin[:T])
    assert x_rot.shape == x.shape, f"Expected {x.shape}, got {x_rot.shape}"

    # Position 0 should be unchanged
    assert torch.allclose(x_rot[:, :, 0, :], x[:, :, 0, :], atol=1e-5), "Position 0 should not rotate"

    # Rotation must preserve vector norms
    assert torch.allclose(x_rot.norm(dim=-1), x.norm(dim=-1), atol=1e-5), "RoPE must preserve norms"

    # Relative position property: dot(RoPE(q, m), RoPE(k, n)) depends only on (m - n)
    q = torch.randn(1, 1, 1, D)
    k = torch.randn(1, 1, 1, D)
    dot_1 = (apply_rope(q, cos[2:3], sin[2:3]) * apply_rope(k, cos[5:6], sin[5:6])).sum()
    dot_2 = (apply_rope(q, cos[10:11], sin[10:11]) * apply_rope(k, cos[13:14], sin[13:14])).sum()
    assert torch.allclose(dot_1, dot_2, atol=1e-4), "RoPE dot product must depend only on relative distance"

    print("All Drill 2 (RoPE) tests passed!")
