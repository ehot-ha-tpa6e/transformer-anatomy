import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
from src.decoder import TransformerDecoder, causal_mask


def test_decoder_shape():
    batch, seq_dec, seq_enc = 2, 5, 7
    vocab, d_model, n_heads, d_ff, num_layers = 100, 16, 4, 64, 2

    dec_ids = torch.randint(0, vocab, (batch, seq_dec))
    memory = torch.randn(batch, seq_enc, d_model)
    dec = TransformerDecoder(vocab, d_model, n_heads, d_ff, num_layers)
    out = dec(dec_ids, memory)
    assert out.shape == (batch, seq_dec, d_model)


def test_causal_mask_invariance():
    vocab, d_model, n_heads, d_ff, num_layers = 100, 16, 4, 64, 1
    dec = TransformerDecoder(vocab, d_model, n_heads, d_ff, num_layers)
    dec.eval()

    memory = torch.randn(1, 6, d_model)
    x1 = torch.tensor([[5, 10, 15, 20, 25]])
    x2 = torch.tensor([[5, 10, 15, 20, 30]])

    with torch.no_grad():
        o1 = dec(x1, memory)
        o2 = dec(x2, memory)

    # Первые 4 позиции не должны зависеть от последнего токена
    assert torch.allclose(o1[0, :4], o2[0, :4], atol=1e-5)


def test_cross_attention_depends_on_memory():
    vocab, d_model, n_heads, d_ff, num_layers = 100, 16, 4, 64, 1
    dec = TransformerDecoder(vocab, d_model, n_heads, d_ff, num_layers)
    dec.eval()

    x = torch.tensor([[5, 10, 15, 20, 25]])
    mem1 = torch.randn(1, 6, d_model)
    mem2 = torch.randn(1, 6, d_model)

    with torch.no_grad():
        o1 = dec(x, mem1)
        o2 = dec(x, mem2)

    assert not torch.allclose(o1, o2)


if __name__ == "__main__":
    test_decoder_shape()
    test_causal_mask_invariance()
    test_cross_attention_depends_on_memory()
    print("Все тесты декодера пройдены!")