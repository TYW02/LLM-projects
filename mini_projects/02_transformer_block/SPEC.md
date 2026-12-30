# Mini-Project 02: Mini-Llama Decoder-Only Transformer

## Goal
Assemble your verified Stage 2 building blocks (`RMSNorm`, `SwiGLU`, `RoPE`, and `GroupedQueryAttention`) into a complete, runnable decoder-only Transformer (`MiniLlama`) with tied token embedding / LM head weights.

## Configuration (`ModelConfig` dataclass)
Already defined in `model.py`:
- `vocab_size`: integer (default `1024`)
- `dim`: model hidden size (default `128`)
- `n_layers`: number of Transformer blocks (default `4`)
- `n_heads`: number of query heads (default `4`)
- `n_kv_heads`: number of key/value heads (default `2`, must divide `n_heads`)
- `hidden_dim`: SwiGLU inner dimension (default `384`)
- `max_seq_len`: maximum context length (default `128`)
- `norm_eps`: RMSNorm epsilon (default `1e-6`)

## Required Architecture & Data Flow
1. **`GroupedQueryAttention(config)`**
   - Projections (`bias=False`):
     - `w_q`: `dim -> n_heads * head_dim`
     - `w_k`: `dim -> n_kv_heads * head_dim`
     - `w_v`: `dim -> n_kv_heads * head_dim`
     - `w_o`: `n_heads * head_dim -> dim`
     *(where `head_dim = config.dim // config.n_heads`)*
   - Forward `(x, cos, sin)` where `x` has shape `(B, T, dim)`:
     1. Project `q`, `k`, `v` and reshape + transpose to `(B, heads, T, head_dim)`.
     2. Apply `apply_rope` to `q` and `k` using `cos[:T]`, `sin[:T]`.
     3. Repeat `k` and `v` heads if `n_kv_heads < n_heads`.
     4. Compute causal scaled dot-product attention (manual or `F.scaled_dot_product_attention(..., is_causal=True)`).
     5. Transpose back, merge heads to `(B, T, dim)`, and apply `w_o`.

2. **`TransformerBlock(config)`** (Pre-Norm Residual Stream)
   - Sub-layers: `attn_norm` (`RMSNorm`), `attn` (`GroupedQueryAttention`), `ffn_norm` (`RMSNorm`), `ffn` (`SwiGLU`).
   - Forward `(x, cos, sin)`:
     - `x = x + self.attn(self.attn_norm(x), cos, sin)`
     - `x = x + self.ffn(self.ffn_norm(x))`
     - Return `x` of shape `(B, T, dim)`.

3. **`MiniLlama(config)`**
   - `self.tok_emb = nn.Embedding(config.vocab_size, config.dim)`
   - `self.layers = nn.ModuleList([TransformerBlock(config) for _ in range(config.n_layers)])`
   - `self.norm = RMSNorm(config.dim, eps=config.norm_eps)`
   - `self.lm_head = nn.Linear(config.dim, config.vocab_size, bias=False)`
   - **Weight tying:** Set `self.lm_head.weight = self.tok_emb.weight`.
   - **RoPE buffers:** Register precomputed `cos` and `sin` with `self.register_buffer("rope_cos", cos, persistent=False)` and `self.register_buffer("rope_sin", sin, persistent=False)` so they automatically move to GPU with `.to(device)` without being counted as trainable parameters.
   - Forward `(idx)` where `idx` has shape `(B, T)` of integer token IDs:
     1. Raise `ValueError` if `T > config.max_seq_len`.
     2. Embed `idx` -> pass through each `TransformerBlock` -> apply final `self.norm` -> apply `self.lm_head`.
     3. Return logits of shape `(B, T, vocab_size)`.

## Constraints
- **No `nn.Transformer`, `nn.MultiheadAttention`, or Hugging Face model classes.**
- All `nn.Linear` layers use `bias=False` (standard Llama convention).
- You may import/copy your own `RMSNorm`, `SwiGLU`, `precompute_rope_freqs`, `apply_rope`, and `repeat_kv` from `concepts/02_transformer_block/`.

## Acceptance Tests (run `python mini_projects/02_transformer_block/model.py`)
- [ ] Logit shape check: `(B=2, T=32)` token IDs produce logits of shape `(2, 32, vocab_size)`.
- [ ] Weight tying check: `model.lm_head.weight is model.tok_emb.weight` and `id` matches.
- [ ] **Causal invariance check (critical!):** If you change token `idx[:, -1]` at the last position, logits at positions `0..T-2` must remain **strictly identical** (no future leakage).
- [ ] **Gradient flow check:** Running `.backward()` on a dummy cross-entropy loss populates finite, non-zero gradients on `tok_emb.weight`, first block weights, and last block weights.
- [ ] Context-limit check: Passing `T > max_seq_len` raises `ValueError`.
