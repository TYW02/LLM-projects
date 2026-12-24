"""Stage 1 Concept Drills: BPE Tokenization Fundamentals.

Complete each function marked with TODO, then run:
    python concepts/01_tokenization/drill_tokenization.py
"""


def text_to_bytes(text: str) -> list[int]:
    """Convert a string into a list of UTF-8 byte integers (0-255)."""
    # TODO: encode as UTF-8 and convert to list[int]
    return [char for char in text.encode("utf-8")]


def bytes_to_text(ids: list[int]) -> str:
    """Convert a list of byte integers back into a UTF-8 string."""
    # TODO: convert list[int] -> bytes -> decode("utf-8", errors="replace")
    bytes = bytearray(ids)
    return bytes.decode("utf-8", errors="replace")


def get_pair_counts(ids: list[int]) -> dict[tuple[int, int], int]:
    """Count occurrences of every adjacent (id_a, id_b) pair in ids."""
    # TODO: count consecutive pairs without IndexError on len < 2
    pair_counts = {}
    i = 1
    while i < len(ids):
        pair_counts[(ids[i-1], ids[i])] = pair_counts.get((ids[i-1], ids[i]), 0) + 1
        i += 1
    return pair_counts

def merge_pair(ids: list[int], pair: tuple[int, int], new_id: int) -> list[int]:
    """Replace all non-overlapping occurrences of pair in ids with new_id."""
    # TODO: iterate with an index i; jump by 2 on match, 1 otherwise
    i = 0
    while i < len(ids) - 1:
        if (ids[i], ids[i + 1]) == pair:
            # replace with new_id
            ids[i] = new_id
            ids.pop(i + 1)
            i += 2
        else:
            i += 1
    return ids


if __name__ == "__main__":
    # 1. Round-trip UTF-8 bytes
    sample = "hello 👋 café"
    b = text_to_bytes(sample)
    assert all(0 <= x <= 255 for x in b), "All byte IDs must be in [0, 255]"
    assert bytes_to_text(b) == sample, "Round-trip UTF-8 decode failed"
    assert bytes_to_text([255]) == "�", "Use errors='replace' for invalid UTF-8"

    # 2. Pair counts
    assert get_pair_counts([]) == {}, "Empty input should return {}"
    assert get_pair_counts([42]) == {}, "Single-element input should return {}"
    assert get_pair_counts([1, 2, 1, 2, 3]) == {(1, 2): 2, (2, 1): 1, (2, 3): 1}

    # 3. Non-overlapping merge
    assert merge_pair([5, 6, 6, 7, 9, 1], (6, 7), 99) == [5, 6, 99, 9, 1]
    assert merge_pair([1, 1, 1], (1, 1), 99) == [99, 1], "Handle overlapping pairs correctly"
    assert merge_pair([1, 2], (3, 4), 99) == [1, 2]

    print("All Stage 1 tokenization drills passed!")
