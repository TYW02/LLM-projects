# Concept 01: Byte-Pair Encoding (BPE) Tokenization

## What I Need to Understand
- **UTF-8 bytes as base vocabulary:** Why modern LLM tokenizers start with 256 byte values (`0-255`) so they never produce `<UNK>` tokens on unseen unicode or emojis.
- **Iterative pair merging:** How BPE counts adjacent token pairs `(id_a, id_b)`, picks the most frequent pair, assigns it a new token ID (`256 + i`), and replaces all occurrences in the sequence.
- **Encoding vs. Decoding order:** Why `encode()` must replay merges in the exact **order they were learned** (lowest merge ID first), not necessarily the most frequent pair in the new input text.
- **Special tokens:** How control tokens like `<|endoftext|>` are handled separately so they are never split or merged with surrounding text.

## Vetted Sources of Truth
- **Code:** Andrej Karpathy's `minbpe` (`base.py` and `basic.py`) — https://github.com/karpathy/minbpe
- **Course:** Hugging Face NLP Course, Chapter 6 (Byte-Pair Encoding tokenization) — https://huggingface.co/learn/nlp-course/chapter6/5
- **Docs:** Python `str.encode("utf-8")` and `bytes.decode("utf-8", errors="replace")`

## Drill Checklist
Open `drill_tokenization.py` and complete each function until all assertions pass:
- [ ] `text_to_bytes(text)`: Convert a UTF-8 string to a list of integers (`0-255`).
- [ ] `bytes_to_text(ids)`: Convert a list of byte integers back to a UTF-8 string (use `errors="replace"`).
- [ ] `get_pair_counts(ids)`: Return a dictionary mapping each adjacent `(id_a, id_b)` tuple to its frequency.
- [ ] `merge_pair(ids, pair, new_id)`: Return a new list where every non-overlapping occurrence of `pair` is replaced with `new_id`.

## Common Pitfalls / Edge Cases
- **Overlapping pairs:** In `[1, 1, 1]` with `pair=(1, 1)`, only the first two merge into `[new_id, 1]`—advance the index by `2` on a match and `1` otherwise.
- **Invalid UTF-8 decoding:** A single token ID might represent only half of a multi-byte emoji; decoding with `errors="replace"` prevents crashes during inspection.
- **Empty strings or length-1 lists:** `get_pair_counts([])` and `get_pair_counts([42])` should return `{}` without raising an `IndexError`.
