import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
from src.mha import MultiHeadAttention


def test_mha_shape():
    batch, seq, d_model, n_heads = 2, 5, 16, 4
    x = torch.randn(batch, seq, d_model)
    mha = MultiHeadAttention(d_model, n_heads)
    out = mha(x)
    assert out.shape == (batch, seq, d_model)


def test_mha_1_head():
    batch, seq, d_model = 1, 3, 8
    x = torch.randn(batch, seq, d_model)
    mha = MultiHeadAttention(d_model, n_heads=1)
    out = mha(x)
    assert out.shape == (batch, seq, d_model)


if __name__ == "__main__":
    test_mha_shape()
    test_mha_1_head()
    print("Все тесты MHA пройдены!")