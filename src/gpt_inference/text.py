"""Text to tokens and back, with the tokenizer file that belongs to a checkpoint."""
from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import torch


class Text:
    def __init__(self, path: str | Path):
        try:
            from tokenizers import Tokenizer
        except ImportError as exc:
            raise ImportError('text needs the "checkpoint" extra: pip install -e ".[checkpoint]"') from exc
        self._tokenizer = Tokenizer.from_file(str(path))
        self._tokenizer.no_padding()  # the file may bring settings that cut or fill a text
        self._tokenizer.no_truncation()

    @property
    def vocab_size(self) -> int:
        return self._tokenizer.get_vocab_size()

    def encode(self, *texts: str) -> torch.Tensor:
        """(texts, tokens). There is no padding, so all texts of a batch need the same number of tokens."""
        if not texts:
            raise ValueError("encode needs at least one text")
        rows = [self._tokenizer.encode(t).ids for t in texts]
        lengths = sorted({len(r) for r in rows})
        if len(lengths) != 1:
            raise ValueError(f"the texts of a batch must have the same number of tokens, found {', '.join(map(str, lengths))} tokens")
        if lengths == [0]:
            raise ValueError("this text has no tokens")
        return torch.tensor(rows)

    def decode(self, tokens: torch.Tensor | Sequence[int]) -> str:
        return self._tokenizer.decode(tokens.tolist() if isinstance(tokens, torch.Tensor) else list(tokens), skip_special_tokens=False)
