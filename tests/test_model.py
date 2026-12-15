import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
from src.model import Seq2SeqTransformer


def test_seq2seq_shape():
    batch, seq_src, seq_tgt, vocab = 2, 5, 6, 20
    src = torch.randint(0, vocab, (batch, seq_src))
    tgt = torch.randint(0, vocab, (batch, seq_tgt))
    model = Seq2SeqTransformer(vocab_size=vocab)
    logits = model(src, tgt)
    assert logits.shape == (batch, seq_tgt, vocab)


if __name__ == "__main__":
    test_seq2seq_shape()
    print("Все тесты модели пройдены!")