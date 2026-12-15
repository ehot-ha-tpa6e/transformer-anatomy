import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
from src.ffn import PositionwiseFeedForward


def test_ffn_shape():
    batch, seq, d_model, d_ff = 2, 5, 16, 64
    x = torch.randn(batch, seq, d_model)
    ffn = PositionwiseFeedForward(d_model, d_ff)
    out = ffn(x)
    assert out.shape == (batch, seq, d_model)


def test_ffn_parameter_count():
    d_model, d_ff = 16, 64
    ffn = PositionwiseFeedForward(d_model, d_ff, dropout=0.0)
    actual = sum(p.numel() for p in ffn.parameters())
    expected = 2 * d_model * d_ff + d_ff + d_model
    assert actual == expected


if __name__ == "__main__":
    test_ffn_shape()
    test_ffn_parameter_count()
    print("Все тесты FFN пройдены!")