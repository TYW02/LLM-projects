# mini-llm

A layered, from-scratch implementation of a tiny Llama-style decoder-only Transformer trained on free cloud GPUs (Colab / Kaggle T4).

## Structure

- `concepts/`: Isolated concept drills with runnable assertions and vetted sources of truth.
- `mini_projects/`: Working components assembled from the concept drills, driven by specs and acceptance tests.

## Progress

- [x] **Stage 1: Tokenization** (`concepts/01_tokenization` -> `mini_projects/01_bpe_tokenizer`)
- [ ] **Stage 2: Modern Transformer Block** (`concepts/02_transformer_block` -> `mini_projects/02_transformer_block`)
- [ ] **Stage 3: Pre-training & Inference** (`concepts/03_training_inference` -> `mini_projects/03_train_and_sample`)
