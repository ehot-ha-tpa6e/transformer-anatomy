"""PyTorch Dataset и collator для HW2 (question -> code)."""
from __future__ import annotations

import torch
from torch.utils.data import Dataset

from hw2_code_gen.src.tokenizer import CharTokenizer


class CodeGenDataset(Dataset):
    def __init__(
        self,
        rows: list[dict],
        tokenizer: CharTokenizer,
        max_src_len: int = 400,
        max_tgt_len: int = 512,
    ):
        self.rows = rows
        self.tok = tokenizer
        self.max_src_len = max_src_len
        self.max_tgt_len = max_tgt_len

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int):
        row = self.rows[idx]
        q = row["question"]
        c = row["code"] or ""
        src_ids = self.tok.encode(q, add_bos=False, add_eos=False, max_len=self.max_src_len)
        tgt_ids = self.tok.encode(
            c, add_bos=True, add_eos=True, max_len=self.max_tgt_len
        )
        return {
            "src_ids": torch.tensor(src_ids, dtype=torch.long),
            "tgt_ids": torch.tensor(tgt_ids, dtype=torch.long),
        }


class PadCollator:
    """Паддинг батча до максимальной длины в батче."""
    def __init__(self, pad_id: int):
        self.pad_id = pad_id

    def __call__(self, batch: list[dict]) -> dict:
        src_seqs = [b["src_ids"] for b in batch]
        tgt_seqs = [b["tgt_ids"] for b in batch]

        max_src = max(len(s) for s in src_seqs)
        max_tgt = max(len(t) for t in tgt_seqs)

        batch_size = len(batch)
        src_padded = torch.full((batch_size, max_src), self.pad_id, dtype=torch.long)
        tgt_padded = torch.full((batch_size, max_tgt), self.pad_id, dtype=torch.long)

        for i, s in enumerate(src_seqs):
            src_padded[i, :len(s)] = s
        for i, t in enumerate(tgt_seqs):
            tgt_padded[i, :len(t)] = t

        return {"src_ids": src_padded, "tgt_ids": tgt_padded}