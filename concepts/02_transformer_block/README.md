# Concept 02: Modern Transformer Block (Llama-Style)

This stage breaks down every building block inside a modern decoder-only Transformer **one mechanism at a time** before you wire them together in `mini_projects/02_transformer_block/`.

## Recommended Order
1. **`drill_rmsnorm_swiglu.py`** — Normalization and gated feed-forward layers (no sequence mixing yet).
2. **`drill_rope.py`** — Rotary Positional Embeddings (how the model knows token order without additive position tables).
3. **`drill_gqa_attention.py`** — Causal masking + Grouped-Query Attention (where tokens attend to past tokens).

## Vetted Sources of Truth
- **PyTorch Docs:**
  - `torch.nn.Module`, `nn.Parameter`, `nn.Linear`, `nn.Embedding` — https://pytorch.org/docs/stable/nn.html
  - `torch.nn.functional.scaled_dot_product_attention` — https://pytorch.org/docs/stable/generated/torch.nn.functional.scaled_dot_product_attention.html
  - `torch.nn.functional.silu` — https://pytorch.org/docs/stable/generated/torch.nn.functional.silu.html
- **Papers:**
  - *Root Mean Square Layer Normalization* (Zhang & Sennrich, 2019) — https://arxiv.org/abs/1910.07467
  - *GLU Variants Improve Transformer* (Shazeer, 2020) — https://arxiv.org/abs/2002.05202
  - *RoFormer: Enhanced Transformer with Rotary Position Embedding* (Su et al., 2021) — https://arxiv.org/abs/2104.09864
  - *GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoint* (Ainslie et al., 2023) — https://arxiv.org/abs/2305.13245
- **Reference Code & Books:**
  - Andrej Karpathy's `nanoGPT` (`model.py`) — https://github.com/karpathy/nanoGPT
  - Sebastian Raschka, *Build a Large Language Model (From Scratch)*, Chapters 3 & 4

---

## Detailed Drill Specs (NO Solutions)

### Drill 1: `drill_rmsnorm_swiglu.py`
**What you are implementing:**
1. **`RMSNorm(dim, eps=1e-6)`**
   - Learnable parameter: `self.weight` of shape `(dim,)`, initialized to all ones (`torch.ones(dim)`).
   - **Exact math** for input `x` of shape `(..., dim)`:
     1. Compute mean of squares across the **last dimension** (`dim=-1, keepdim=True`).
     2. Add `self.eps` inside the square root (or use `torch.rsqrt(mean_sq + self.eps)`).
     3. Multiply `x` by that reciprocal RMS, then multiply by `self.weight`.
   - **Expected output:** Same shape `(..., dim)` as input.
   - **Key check:** Compute in `float32` if your input might be `float16`/`bfloat16`, then cast back `.type_as(x)`.

2. **`SwiGLU(dim, hidden_dim)`**
   - Three `nn.Linear(..., bias=False)` layers:
     - `self.w_gate`: `dim -> hidden_dim`
     - `self.w_up`: `dim -> hidden_dim`
     - `self.w_down`: `hidden_dim -> dim`
   - **Exact math** for input `x` of shape `(B, T, dim)`:
     - Pass `x` through `w_gate` and apply `F.silu(...)`.
     - Pass `x` through `w_up`.
     - Multiply those two tensors element-wise (`*`), then pass the result through `w_down`.
   - **Expected output:** Shape `(B, T, dim)`.

**Common Pitfalls:**
- Forgetting `keepdim=True` when taking `.mean(dim=-1)` — breaks broadcasting.
- Putting `self.eps` *outside* the square root instead of *inside*.
- Accidentally using matrix multiplication (`@`) instead of element-wise multiplication (`*`) between the gate and up projections.

---

### Drill 2: `drill_rope.py`
**What you are implementing:**
1. **`precompute_rope_freqs(head_dim, max_seq_len, base=10000.0)`**
   - Requires `head_dim % 2 == 0` (raise `ValueError` otherwise).
   - Steps:
     1. Build inverse frequencies of shape `(head_dim // 2,)`:
        `inv_freq = 1.0 / (base ** (arange(0, head_dim, 2) / head_dim))`
     2. Build positions `t = arange(max_seq_len)` of shape `(max_seq_len,)`.
     3. Outer product (`torch.outer(t, inv_freq)`) -> `freqs` of shape `(max_seq_len, head_dim // 2)`.
     4. Return `(cos, sin)` where both have shape `(max_seq_len, head_dim // 2)`.

2. **`apply_rope(x, cos, sin)`**
   - **Inputs:**
     - `x`: shape `(B, n_heads, T, head_dim)`
     - `cos`, `sin`: shape `(T, head_dim // 2)` (already sliced to `[:T]`)
   - **Exact rotation behavior (pair-wise adjacent or split-half — this drill uses split-half):**
     - Split `x` along the last dimension into two halves: `x1 = x[..., :d//2]` and `x2 = x[..., d//2:]`, each of shape `(B, n_heads, T, head_dim // 2)`.
     - Reshape/broadcast `cos` and `sin` to `(1, 1, T, head_dim // 2)`.
     - Rotate:
       - `out1 = x1 * cos - x2 * sin`
       - `out2 = x1 * sin + x2 * cos`
     - Concatenate `out1` and `out2` along `dim=-1`.
   - **Expected output:** Same shape `(B, n_heads, T, head_dim)` as `x`, and **vector norm preserved** (`||apply_rope(x)|| == ||x||`).

**Common Pitfalls:**
- Wrong broadcast dimensions for `cos` and `sin` (forgetting the `1, 1` for batch and head dims).
- Sign error in the 2D rotation matrix (`-` goes in the first half, `+` in the second half).

---

### Drill 3: `drill_gqa_attention.py`
**What you are implementing:**
1. **`make_causal_mask(seq_len, device)`**
   - Return a float tensor of shape `(1, 1, seq_len, seq_len)` where:
     - Entries **on or below** the main diagonal (`j <= i`, past & present) are `0.0`.
     - Entries **strictly above** the main diagonal (`j > i`, future tokens) are `-inf` (`float("-inf")`).

2. **`repeat_kv(x, n_rep)`**
   - Building directly on your `expand_kv_heads` shape drill:
   - Input `x` shape: `(B, n_kv_heads, T, head_dim)`.
   - If `n_rep == 1`, return `x` unchanged.
   - Otherwise, repeat each KV head `n_rep` times along the head dimension so output shape is `(B, n_kv_heads * n_rep, T, head_dim)`.

3. **`manual_causal_gqa(q, k, v)`**
   - **Inputs:**
     - `q`: `(B, n_heads, T, head_dim)`
     - `k`, `v`: `(B, n_kv_heads, T, head_dim)` where `n_heads % n_kv_heads == 0`
   - **Steps:**
     1. Compute `n_rep = n_heads // n_kv_heads` and expand `k`, `v` using `repeat_kv`.
     2. Compute raw attention scores: `(q @ k.transpose(-2, -1)) / sqrt(head_dim)` -> shape `(B, n_heads, T, T)`.
     3. Add `make_causal_mask(T, q.device)` to the scores.
     4. Apply `F.softmax(..., dim=-1)` to get attention weights (every row sums to `1.0`, upper triangle is `0.0`).
     5. Multiply weights by `v` (`weights @ v`) -> shape `(B, n_heads, T, head_dim)`.

**Common Pitfalls:**
- Dividing by `head_dim` instead of `math.sqrt(head_dim)`.
- Using `dim=-2` instead of `dim=-1` in softmax (each *query row* must sum to 1).
- Forgetting to ensure the mask is on the same `device` as `q`.
