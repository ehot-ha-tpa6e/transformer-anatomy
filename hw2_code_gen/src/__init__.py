"""Загрузка датасета tinysms_qa_12m.

Использует streaming или один parquet-шард — чтобы не качать все 1.6 GB
на этапе EDA.
"""
from __future__ import annotations

from datasets import load_dataset

DATASET_NAME = "SlavaYus/tinysms_qa_12m"
SHARD_0_URL = (
    "hf://datasets/SlavaYus/tinysms_qa_12m/data/train/part-00000.parquet"
)


def load_train_shard(n_rows: int | None = None):
    """Загружает первый shard train (≈197k строк).

    Если n_rows задан — возвращает только первые n_rows (через select).
    """
    ds = load_dataset(
        "parquet",
        data_files={"train": SHARD_0_URL},
        split="train",
    )
    if n_rows is not None:
        ds = ds.select(range(min(n_rows, len(ds))))
    return ds


def load_train_streaming(n_rows: int = 10_000):
    """Streaming-загрузка первых n_rows из всего train (без скачивания файлов)."""
    ds = load_dataset(DATASET_NAME, split="train", streaming=True)
    rows = []
    for i, row in enumerate(ds):
        if i >= n_rows:
            break
        rows.append(row)
    return rows


def load_test():
    """Загружает test (1 919 вопросов, только question)."""
    return load_dataset(DATASET_NAME, split="test")