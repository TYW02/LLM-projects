# Mini-Project 01: Pure-Python BPE Tokenizer

## Goal
Build a standalone, pure-Python Byte-Pair Encoding (BPE) tokenizer that can train on a text corpus, encode/decode arbitrary strings (including unicode and emojis), and save/load its learned merges.

## Required Interface (`tokenizer.py`)
```python
class BPETokenizer:
    def __init__(self) -> None:
        self.merges: dict[tuple[int, int], int] = {}
        self.vocab: dict[int, bytes] = {i: bytes([i]) for i in range(256)}

    def train(self, text: str, vocab_size: int) -> None:
        """Learn (vocab_size - 256) merges from text."""

    def encode(self, text: str) -> list[int]:
        """Encode text into token IDs using learned merges in creation order."""

    def decode(self, ids: list[int]) -> str:
        """Decode token IDs back into a UTF-8 string."""

    def save(self, path: str) -> None:
        """Persist learned merges to disk (e.g., JSON or text file)."""

    def load(self, path: str) -> None:
        """Load learned merges from disk and rebuild self.vocab."""
```

## Constraints
- **Pure Python standard library only** (no `tiktoken`, `transformers`, or `tokenizers`).
- `vocab_size` must be `>= 256` (raise `ValueError` otherwise).
- `encode()` must apply merges in order of **lowest assigned token ID** (the order learned during `train()`).

## Acceptance Tests
- [ ] Round-trip invariant: `tok.decode(tok.encode(s)) == s` passes on ASCII, punctuation, newlines, unicode (`café`, `日本語`), and emojis (`🚀`).
- [ ] Compression check: On the training string `"aaabdaaabac" * 20` with `vocab_size=260`, `len(tok.encode(text)) < len(text.encode("utf-8"))`.
- [ ] Persistence check: A fresh `BPETokenizer` that calls `load()` produces identical `encode()` and `decode()` outputs as the original trained instance.
- [ ] Edge case: `encode("") == []` and `decode([]) == ""`.
