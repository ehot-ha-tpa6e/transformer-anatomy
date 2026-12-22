"""Загрузка датасета tinysms_qa_12m."""
from __future__ import annotations

from datasets import load_dataset

DATASET_NAME = "SlavaYus/tinysms_qa_12m"
SHARD_0_URL = (
    "hf://datasets/SlavaYus/tinysms_qa_12m/data/train/part-00000.parquet"
)


def load_train_shard(n_rows: int | None = None):
    """Загружает первый shard train (≈197k строк)."""
    ds = load_dataset(
        "parquet",
        data_files={"train": SHARD_0_URL},
        split="train",
    )
    if n_rows is not None:
        ds = ds.select(range(min(n_rows, len(ds))))
    return ds


def load_train_streaming(n_rows: int = 10_000):
    """Streaming-загрузка первых n_rows из train."""
    ds = load_dataset(DATASET_NAME, split="train", streaming=True)
    rows = []
    for i, row in enumerate(ds):
        if i >= n_rows:
            break
        rows.append(row)
    return rows


def load_test():
    """Загружает test (1 919 вопросов)."""
    return load_dataset(DATASET_NAME, split="test")