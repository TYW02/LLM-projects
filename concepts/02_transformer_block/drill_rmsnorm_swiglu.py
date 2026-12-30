"""Stage 2 Concept Drill 1: RMSNorm & SwiGLU.

Read concepts/02_transformer_block/README.md for exact math & specs, then run:
    python concepts/02_transformer_block/drill_rmsnorm_swiglu.py
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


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



if __name__ == "__main__":
    torch.manual_seed(0)
    B, T, D, H = 2, 16, 64, 172
    x = torch.randn(B, T, D)

    # 1. RMSNorm checks
    norm = RMSNorm(D, eps=1e-6)
    y = norm(x)
    assert y.shape == (B, T, D), f"Expected {(B, T, D)}, got {y.shape}"
    assert norm.weight.shape == (D,), "weight must have shape (dim,)"
    # With weight=1, RMS of each vector along dim=-1 must be ~1.0
    rms = torch.sqrt(torch.mean(y.pow(2), dim=-1))
    assert torch.allclose(rms, torch.ones_like(rms), atol=1e-5), "Output RMS should be ~1.0"
    # Verify exact match against PyTorch's built-in RMSNorm if available
    if hasattr(F, "rms_norm"):
        y_ref = F.rms_norm(x, (D,), norm.weight, eps=1e-6)
        assert torch.allclose(y, y_ref, atol=1e-5), "Mismatch with F.rms_norm"
    # Zero input stability check (no NaN)
    assert not torch.isnan(norm(torch.zeros(1, 1, D))).any(), "RMSNorm produced NaN on zeros"

    # 2. SwiGLU checks
    ffn = SwiGLU(D, H)
    out = ffn(x)
    assert out.shape == (B, T, D), f"Expected {(B, T, D)}, got {out.shape}"
    expected_params = 3 * D * H
    actual_params = sum(p.numel() for p in ffn.parameters())
    assert actual_params == expected_params, f"Expected {expected_params} params (bias=False), got {actual_params}"

    print("All Drill 1 (RMSNorm & SwiGLU) tests passed!")
