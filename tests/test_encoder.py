import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
from src.encoder import TransformerEncoder


def test_encoder_shape():
    batch, seq = 2, 5
    vocab, d_model, n_heads, d_ff, num_layers = 100, 16, 4, 64, 2
    x_ids = torch.randint(0, vocab, (batch, seq))
    encoder = TransformerEncoder(vocab, d_model, n_heads, d_ff, num_layers)
    out = encoder(x_ids)
    assert out.shape == (batch, seq, d_model)


def test_encoder_order_sensitive():
    vocab, d_model, n_heads, d_ff, num_layers = 100, 16, 4, 64, 1
    encoder = TransformerEncoder(vocab, d_model, n_heads, d_ff, num_layers)
    encoder.eval()
    x1 = torch.tensor([[5, 10, 15, 20]])
    x2 = torch.tensor([[10, 5, 15, 20]])
    with torch.no_grad():
        o1 = encoder(x1)
        o2 = encoder(x2)
    assert not torch.allclose(o1, o2), "Порядок токенов должен влиять на выход"


def test_gradients():
    vocab, d_model, n_heads, d_ff, num_layers = 100, 16, 4, 64, 2
    x_ids = torch.randint(0, vocab, (2, 5))
    encoder = TransformerEncoder(vocab, d_model, n_heads, d_ff, num_layers)
    out = encoder(x_ids)
    out.sum().backward()
    assert encoder.layers[0].mha.W_Q.weight.grad is not None
    assert encoder.layers[-1].ffn.linear_1.weight.grad is not None


if __name__ == "__main__":
    test_encoder_shape()
    test_encoder_order_sensitive()
    test_gradients()
    print("Все тесты энкодера пройдены!")