import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
from src.block import EncoderBlock


def test_block_shape():
    batch, seq, d_model, n_heads, d_ff = 2, 5, 16, 4, 64
    x = torch.randn(batch, seq, d_model)
    block = EncoderBlock(d_model, n_heads, d_ff)
    out = block(x)
    assert out.shape == (batch, seq, d_model)


def test_block_pre_norm():
    batch, seq, d_model, n_heads, d_ff = 2, 5, 16, 4, 64
    x = torch.randn(batch, seq, d_model)
    block = EncoderBlock(d_model, n_heads, d_ff, pre_norm=True)
    out = block(x)
    assert out.shape == (batch, seq, d_model)


def test_layernorm_properties():
    d_model = 16
    x = torch.randn(2, 5, d_model)
    ln = torch.nn.LayerNorm(d_model)
    y = ln(x)
    # После LayerNorm среднее по последней оси ~0, дисперсия ~1
    assert torch.allclose(y.mean(dim=-1), torch.zeros(2, 5), atol=1e-5)
    assert torch.allclose(y.var(dim=-1, unbiased=False), torch.ones(2, 5), atol=1e-2)


if __name__ == "__main__":
    test_block_shape()
    test_block_pre_norm()
    test_layernorm_properties()
    print("Все тесты блока пройдены!")