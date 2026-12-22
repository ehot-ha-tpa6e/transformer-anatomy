"""Посимвольный токенизатор для HW2 (question -> code)."""
from __future__ import annotations

import json
from pathlib import Path


class CharTokenizer:
    PAD = "<pad>"
    BOS = "<bos>"
    EOS = "<eos>"
    UNK = "<unk>"

    def __init__(self, vocab: list[str] | None = None):
        if vocab is None:
            vocab = []
        self.special = [self.PAD, self.BOS, self.EOS, self.UNK]
        # Гарантируем, что спецтокены в начале
        all_tokens = self.special + [t for t in vocab if t not in self.special]
        self.vocab = all_tokens
        self.token2id = {t: i for i, t in enumerate(self.vocab)}
        self.id2token = {i: t for t, i in self.token2id.items()}
        self.pad_id = self.token2id[self.PAD]
        self.bos_id = self.token2id[self.BOS]
        self.eos_id = self.token2id[self.EOS]
        self.unk_id = self.token2id[self.UNK]

    @property
    def vocab_size(self) -> int:
        return len(self.vocab)

    @classmethod
    def build_from_texts(cls, texts: list[str], min_freq: int = 1):
        from collections import Counter
        counter = Counter()
        for t in texts:
            counter.update(t)
        chars = [ch for ch, cnt in counter.items() if cnt >= min_freq]
        # стабильный порядок
        chars.sort()
        return cls(chars)

    def encode(
        self,
        text: str,
        add_bos: bool = False,
        add_eos: bool = False,
        max_len: int | None = None,
    ) -> list[int]:
        ids = [self.token2id.get(ch, self.unk_id) for ch in text]
        if add_bos:
            ids = [self.bos_id] + ids
        if add_eos:
            ids = ids + [self.eos_id]
        if max_len is not None and len(ids) > max_len:
            ids = ids[:max_len]
            if add_eos and ids[-1] != self.eos_id:
                ids[-1] = self.eos_id
        return ids

    def decode(self, ids: list[int], skip_special: bool = True) -> str:
        out = []
        for i in ids:
            tok = self.id2token.get(int(i), self.UNK)
            if skip_special and tok in self.special:
                continue
            out.append(tok)
        return "".join(out)

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.vocab, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "CharTokenizer":
        vocab = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(vocab)