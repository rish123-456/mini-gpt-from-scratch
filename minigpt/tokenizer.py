"""
Two tokenizers, both written from scratch:

  * CharTokenizer - one token per character. Simple, tiny vocab, long sequences.
  * BPETokenizer  - byte-level Byte Pair Encoding (the GPT-2 idea). Starts from the
                    256 byte values and repeatedly merges the most frequent adjacent
                    pair into a new token until the vocabulary reaches the target size.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from typing import Dict, List, Tuple

# Split text into word-like chunks before BPE so merges never cross word boundaries
# (a simplified version of the GPT-2 pre-tokenisation regex).
SPLIT_PATTERN = re.compile(
    r"'s|'t|'re|'ve|'m|'ll|'d| ?[A-Za-z]+| ?[0-9]+| ?[^\sA-Za-z0-9]+|\s+(?!\S)|\s+"
)


class CharTokenizer:
    kind = "char"

    def __init__(self, chars: List[str] | None = None):
        self.chars = chars or []
        self.stoi = {c: i for i, c in enumerate(self.chars)}

    def train(self, text: str) -> "CharTokenizer":
        self.chars = sorted(set(text))
        self.stoi = {c: i for i, c in enumerate(self.chars)}
        return self

    @property
    def vocab_size(self) -> int:
        return len(self.chars)

    def encode(self, text: str) -> List[int]:
        return [self.stoi[c] for c in text]

    def decode(self, ids: List[int]) -> str:
        return "".join(self.chars[i] for i in ids)

    def save(self, path: str) -> None:
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"kind": self.kind, "chars": self.chars}, f)


class BPETokenizer:
    kind = "bpe"

    def __init__(self):
        self.merges: Dict[Tuple[int, int], int] = {}     # (a, b) -> new token id
        self.vocab: Dict[int, bytes] = {i: bytes([i]) for i in range(256)}

    @property
    def vocab_size(self) -> int:
        return len(self.vocab)

    # ------------------------------------------------------------------ #
    # Training
    # ------------------------------------------------------------------ #

    def train(self, text: str, vocab_size: int, verbose: bool = False) -> "BPETokenizer":
        assert vocab_size >= 256
        # Work on unique chunks with their counts: much faster than the raw stream.
        chunk_counts = Counter(SPLIT_PATTERN.findall(text))
        words: List[List[int]] = [list(c.encode("utf-8")) for c in chunk_counts]
        freqs: List[int] = list(chunk_counts.values())

        for new_id in range(256, vocab_size):
            pair_counts: Counter = Counter()
            for w, f in zip(words, freqs):
                for pair in zip(w, w[1:]):
                    pair_counts[pair] += f
            if not pair_counts:
                break
            best = max(pair_counts, key=pair_counts.get)
            self.merges[best] = new_id
            self.vocab[new_id] = self.vocab[best[0]] + self.vocab[best[1]]
            words = [self._merge(w, best, new_id) for w in words]
            if verbose and (new_id - 255) % 50 == 0:
                print(f"merge {new_id - 255}: {best} -> {self.vocab[new_id]!r} (count {pair_counts[best]})")
        return self

    @staticmethod
    def _merge(ids: List[int], pair: Tuple[int, int], new_id: int) -> List[int]:
        out, i = [], 0
        while i < len(ids):
            if i < len(ids) - 1 and ids[i] == pair[0] and ids[i + 1] == pair[1]:
                out.append(new_id)
                i += 2
            else:
                out.append(ids[i])
                i += 1
        return out

    # ------------------------------------------------------------------ #
    # Encode / decode
    # ------------------------------------------------------------------ #

    def _encode_chunk(self, chunk: str) -> List[int]:
        ids = list(chunk.encode("utf-8"))
        while len(ids) >= 2:
            # apply the merge that was learned earliest (lowest new id) first
            pairs = set(zip(ids, ids[1:]))
            best = min(pairs, key=lambda p: self.merges.get(p, float("inf")))
            if best not in self.merges:
                break
            ids = self._merge(ids, best, self.merges[best])
        return ids

    def encode(self, text: str) -> List[int]:
        cache: Dict[str, List[int]] = {}
        out: List[int] = []
        for chunk in SPLIT_PATTERN.findall(text):
            if chunk not in cache:
                cache[chunk] = self._encode_chunk(chunk)
            out.extend(cache[chunk])
        return out

    def decode(self, ids: List[int]) -> str:
        return b"".join(self.vocab[i] for i in ids).decode("utf-8", errors="replace")

    def save(self, path: str) -> None:
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"kind": self.kind, "merges": [[a, b, n] for (a, b), n in self.merges.items()]}, f)


def load_tokenizer(path: str):
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    if data["kind"] == "char":
        return CharTokenizer(data["chars"])
    tok = BPETokenizer()
    for a, b, n in data["merges"]:
        tok.merges[(a, b)] = n
        tok.vocab[n] = tok.vocab[a] + tok.vocab[b]
    return tok
