"""Seq2SeqTransformer: энкодер + декодер + выходная проекция."""
import torch
from torch import nn

from src.encoder import TransformerEncoder
from src.decoder import TransformerDecoder


class Seq2SeqTransformer(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        d_model: int = 32,
        n_heads: int = 4,
        d_ff: int = 64,
        num_encoder_layers: int = 2,
        num_decoder_layers: int = 2,
        max_len: int = 64,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.encoder = TransformerEncoder(
            vocab_size, d_model, n_heads, d_ff, num_encoder_layers,
            max_len=max_len, dropout=dropout,
        )
        self.decoder = TransformerDecoder(
            vocab_size, d_model, n_heads, d_ff, num_decoder_layers,
            max_len=max_len, dropout=dropout,
        )
        self.output_proj = nn.Linear(d_model, vocab_size)

    def forward(self, src_ids: torch.Tensor, tgt_ids: torch.Tensor) -> torch.Tensor:
        """
        src_ids: (batch, seq_src)
        tgt_ids: (batch, seq_tgt)
        returns: logits (batch, seq_tgt, vocab_size)
        """
        memory = self.encoder(src_ids)
        dec_out = self.decoder(tgt_ids, memory)
        return self.output_proj(dec_out)


if __name__ == "__main__":
    batch, seq_src, seq_tgt, vocab = 2, 5, 6, 20
    src = torch.randint(0, vocab, (batch, seq_src))
    tgt = torch.randint(0, vocab, (batch, seq_tgt))

    model = Seq2SeqTransformer(vocab_size=vocab)
    logits = model(src, tgt)

    print("src:", src.shape)
    print("tgt:", tgt.shape)
    print("logits:", logits.shape)
    assert logits.shape == (batch, seq_tgt, vocab)
    print("Формы ок!")
    print("Параметров:", sum(p.numel() for p in model.parameters()))