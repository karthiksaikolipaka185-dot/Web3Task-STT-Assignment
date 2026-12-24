"""Character-level tokenizer for CTC-based Speech-to-Text."""

import re
from typing import Dict, List, Sequence


class CharTokenizer:
    """Custom character-level tokenizer with CTC blank token at index 0.

    Vocabulary (size 29):
        - Index 0: <blank> (CTC blank token)
        - Indices 1..26: 'a'..'z'
        - Index 27: ' ' (space)
        - Index 28: "'" (apostrophe)
    """

    BLANK_TOKEN = "<blank>"
    BLANK_IDX = 0

    def __init__(self) -> None:
        chars = [chr(i) for i in range(ord("a"), ord("z") + 1)] + [" ", "'"]
        self.vocab: List[str] = [self.BLANK_TOKEN] + chars
        self.char_to_idx: Dict[str, int] = {ch: idx for idx, ch in enumerate(self.vocab)}
        self.idx_to_char: Dict[int, str] = {idx: ch for idx, ch in enumerate(self.vocab)}

    @property
    def vocab_size(self) -> int:
        return len(self.vocab)

    @staticmethod
    def normalize_text(text: str) -> str:
        """Lowercase text and retain only a-z, spaces, and apostrophes."""
        text = text.lower()
        text = re.sub(r"[^a-z ']", " ", text)
        text = re.sub(r"\s+", " ", text).strip()
        return text

    def encode(self, text: str) -> List[int]:
        """Normalize text and encode into token indices (never includes blank token 0)."""
        normalized = self.normalize_text(text)
        indices = [self.char_to_idx[ch] for ch in normalized if ch in self.char_to_idx]
        assert self.BLANK_IDX not in indices, "Blank token must never appear in training targets."
        return indices

    def decode(self, indices: Sequence[int]) -> str:
        """Convert token indices back to string, skipping blank tokens."""
        return "".join(
            self.idx_to_char[int(idx)]
            for idx in indices
            if int(idx) != self.BLANK_IDX and int(idx) in self.idx_to_char
        )
