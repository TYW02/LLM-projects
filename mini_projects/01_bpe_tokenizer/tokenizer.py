"""Mini-Project 01: Pure-Python BPE Tokenizer.

Implement BPETokenizer according to SPEC.md, then run:
    python mini_projects/01_bpe_tokenizer/tokenizer.py
"""

import json

def get_pair_counts(ids):
    i = 0
    pair_counts = {}
    while i < len(ids) - 1:
        pair_counts[(ids[i], ids[i + 1])] = pair_counts.get((ids[i], ids[i + 1]), 0) + 1
        i += 1
    return pair_counts

def merge_pair(ids, merge_key, new_id):
    i = 0
    while i < len(ids) - 1:
        if (ids[i], ids[i + 1]) == merge_key:
            ids[i] = new_id
            ids.pop(i + 1)
            i += 2
        else:
            i += 1
    return ids

class BPETokenizer:
    def __init__(self) -> None:
        self.merges: dict[tuple[int, int], int] = {}
        self.vocab: dict[int, bytes] = {i: bytes([i]) for i in range(256)}

    def train(self, text: str, vocab_size: int) -> None:
        """Learn (vocab_size - 256) merges from text."""
        if vocab_size < 256:
            raise ValueError("vocab_size must be >= 256")
        # TODO: implement BPE training loop using your Stage 1 drill helpers
        ids = list(text.encode("utf-8"))
        num_merges = vocab_size - 256

        for step in range(num_merges):
            pair_freq = get_pair_counts(ids)
            if not pair_freq:
                break

            merge_key = max(pair_freq, key=pair_freq.get)
            new_id = vocab_size + step

            ids = merge_pair(ids, merge_key, new_id)
            self.merges[merge_key] = new_id
            self.vocab[new_id] = self.vocab[merge_key[0]] + self.vocab[merge_key[1]]
        
    def encode(self, text: str) -> list[int]:
        """Encode text into token IDs using learned merges in creation order."""
        # TODO: start from UTF-8 bytes, repeatedly merge the lowest-ID learned pair
        ids = list(text.encode("utf-8"))
        while len(ids) >= 2:
            stats = get_pair_counts(ids)

            pair = min(stats, key=lambda p: self.merges.get(p, float("inf")))
            if pair not in self.merges:
                break
            idx = self.merges[pair]
            ids = merge_pair(ids, pair, idx)
        return ids

    def decode(self, ids: list[int]) -> str:
        """Decode token IDs back into a UTF-8 string."""
        # TODO: concatenate self.vocab[idx] bytes and decode("utf-8", errors="replace")
        raw_bytes = b"".join(self.vocab[idx] for idx in ids)
        return raw_bytes.decode("utf-8", errors="replace")
                


    def save(self, path: str) -> None:
        """Save merges to disk."""
        # TODO: serialize self.merges (hint: convert tuple keys to "a,b" strings for JSON)
        key_scores = {f"{a},{b}": v for (a, b), v in self.merges.items()}
        with open(f"{path}", "w", encoding="utf-8") as f:
            json.dump(key_scores, f)


    def load(self, path: str) -> None:
        """Load merges from disk and rebuild self.vocab."""
        # TODO: deserialize self.merges and rebuild self.vocab
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)

        self.merges = {
            tuple(map(int, k.split(","))): v
            for k, v in data.items()
        }

        self.vocab = {i: bytes([i]) for i in range(256)}
        for (a, b), idx in sorted(self.merges.items(), key=lambda item: item[1]):
            self.vocab[idx] = self.vocab[a] + self.vocab[b]


if __name__ == "__main__":
    train_text = "aaabdaaabac " * 20
    tok = BPETokenizer()
    tok.train(train_text, vocab_size=260)

    # 1. Edge cases
    assert tok.encode("") == []
    assert tok.decode([]) == ""

    # 2. Compression check
    encoded = tok.encode(train_text)
    assert len(encoded) < len(train_text.encode("utf-8")), "Tokenizer should compress repeated text"

    # 3. Round-trip invariant across ASCII, unicode, and emojis
    for s in [train_text, "hello world!", "café résumé", "emojis 🚀👋"]:
        assert tok.decode(tok.encode(s)) == s, f"Round-trip failed for: {s!r}"

    # 4. Save / Load check
    tmp_path = "test_merges.json"
    tok.save(tmp_path)
    tok2 = BPETokenizer()
    tok2.load(tmp_path)
    assert tok2.encode(train_text) == encoded, "Loaded tokenizer produced different IDs"
    assert tok2.decode(encoded) == train_text, "Loaded tokenizer decoded differently"

    print("All Mini-Project 01 acceptance tests passed!")
