"""Stage 2 Concept Drill 3: Causal Masking & Grouped-Query Attention (GQA).

Read concepts/02_transformer_block/README.md for exact math & specs, then run:
    python concepts/02_transformer_block/drill_gqa_attention.py
"""

import math
import torch
import torch.nn.functional as F


def make_causal_mask(seq_len: int, device: torch.device) -> torch.Tensor:
    """Return float mask of shape (1, 1, seq_len, seq_len): 0.0 on/below diag, -inf above."""
    # TODO: build upper-triangular -inf mask
    mask = torch.triu(torch.ones(seq_len, seq_len), diagonal=1)
    final_mask = torch.where(mask == 1.0, float("-inf"), mask)
    final_mask = final_mask.unsqueeze(0).unsqueeze(0)
    return final_mask.to(device=device)


def repeat_kv(x: torch.Tensor, n_rep: int) -> torch.Tensor:
    """Expand KV heads from (B, n_kv_heads, T, head_dim) -> (B, n_kv_heads * n_rep, T, head_dim)."""
    if n_rep == 1:
        return x
    # TODO: repeat each KV head n_rep times along dim=1 (e.g., repeat_interleave or expand+reshape)
    batch, n_kv_heads, seq_len, head_dim = x.shape
    x = x.unsqueeze(2)
    x = x.expand(batch, n_kv_heads, n_rep, seq_len, head_dim)
    return x.reshape(batch, n_rep * n_kv_heads, seq_len, head_dim)


def manual_causal_gqa(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute causal GQA manually.

    Args:
        q: (B, n_heads, T, head_dim)
        k: (B, n_kv_heads, T, head_dim)
        v: (B, n_kv_heads, T, head_dim)

    Returns:
        out: (B, n_heads, T, head_dim)
        attn_weights: (B, n_heads, T, T)
    """
    # TODO: repeat k,v -> scaled dot product -> add causal mask -> softmax -> multiply by v
    batch, n_heads, seq_len, head_dim = q.shape
    n_kv_heads = k.shape[1]
    n_rep = n_heads // n_kv_heads
    k = repeat_kv(k, n_rep)
    v = repeat_kv(v, n_rep)
    

    raw_attention_score = (q @ k.transpose(-2, -1)) / math.sqrt(head_dim)
    raw_attention_score = raw_attention_score +  make_causal_mask(seq_len, q.device)
    attention_weights = F.softmax(raw_attention_score, dim=-1)
    final_attention = attention_weights @ v
    return (final_attention, attention_weights)

if __name__ == "__main__":
    torch.manual_seed(0)
    B, n_heads, n_kv_heads, T, head_dim = 2, 8, 2, 12, 16

    # 1. Causal mask check
    mask = make_causal_mask(T, torch.device("cpu"))
    assert mask.shape == (1, 1, T, T), f"Expected {(1, 1, T, T)}, got {mask.shape}"
    assert (torch.tril(mask) == 0.0).all(), "Lower triangle and diagonal must be 0.0"
    assert torch.isinf(mask[0, 0, 0, 1]) and mask[0, 0, 0, 1] < 0, "Upper triangle must be -inf"

    # 2. repeat_kv check
    k = torch.randn(B, n_kv_heads, T, head_dim)
    k_rep = repeat_kv(k, n_heads // n_kv_heads)
    assert k_rep.shape == (B, n_heads, T, head_dim)
    assert torch.equal(k_rep[:, 0], k_rep[:, 3]), "Repeated heads in same group must match"
    assert not torch.equal(k_rep[:, 0], k_rep[:, 4]), "Different KV groups should differ"

    # 3. Manual GQA vs PyTorch reference SDPA
    q = torch.randn(B, n_heads, T, head_dim)
    v = torch.randn(B, n_kv_heads, T, head_dim)
    out, weights = manual_causal_gqa(q, k, v)
    assert out.shape == (B, n_heads, T, head_dim)
    assert weights.shape == (B, n_heads, T, T)
    # Every query row must sum to 1 and have zero weight on future positions
    assert torch.allclose(weights.sum(dim=-1), torch.ones(B, n_heads, T), atol=1e-5)
    assert (torch.triu(weights, diagonal=1) == 0.0).all(), "Future attention weights must be 0"

    # Verify against F.scaled_dot_product_attention
    k_exp = repeat_kv(k, n_heads // n_kv_heads)
    v_exp = repeat_kv(v, n_heads // n_kv_heads)
    out_ref = F.scaled_dot_product_attention(q, k_exp, v_exp, is_causal=True)
    assert torch.allclose(out, out_ref, atol=1e-5), "Mismatch with F.scaled_dot_product_attention"

    print("All Drill 3 (Causal Mask & GQA) tests passed!")
