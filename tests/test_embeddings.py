import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
from src.embeddings import TokenEmbedding, PositionalEncoding


def test_token_embedding_shape():
    vocab, d_model = 100, 16
    batch, seq = 2, 5
    x = torch.randint(0, vocab, (batch, seq))
    emb = TokenEmbedding(vocab, d_model)
    out = emb(x)
    assert out.shape == (batch, seq, d_model)


def test_pos_encoding_shape():
    d_model = 16
    batch, seq = 2, 5
    x = torch.randn(batch, seq, d_model)
    pos = PositionalEncoding(d_model)
    out = pos(x)
    assert out.shape == (batch, seq, d_model)


def test_pos_encoding_differs_by_position():
    d_model = 16
    pos = PositionalEncoding(d_model)
    pe = pos.pe[0]
    assert not torch.allclose(pe[0], pe[1]), "Позиции 0 и 1 должны различаться"


if __name__ == "__main__":
    test_token_embedding_shape()
    test_pos_encoding_shape()
    test_pos_encoding_differs_by_position()
    print("Все тесты пройдены!")