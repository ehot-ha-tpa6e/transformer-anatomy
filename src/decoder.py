"""Декодер трансформера: masked self-attention + cross-attention."""
import torch
from torch import nn

from src.embeddings import TokenEmbedding, PositionalEncoding
from src.mha import MultiHeadAttention
from src.ffn import PositionwiseFeedForward


def causal_mask(seq_len: int, device: torch.device | None = None) -> torch.Tensor:
    """Маска для causal self-attention: True = маскировать (j > i)."""
    return torch.triu(
        torch.ones(seq_len, seq_len, dtype=torch.bool, device=device),
        diagonal=1,
    )


class DecoderBlock(nn.Module):
    def __init__(
        self,
        d_model: int,
        n_heads: int,
        d_ff: int,
        dropout: float = 0.1,
        pre_norm: bool = False,
    ):
        super().__init__()
        self.pre_norm = pre_norm

        self.self_attn = MultiHeadAttention(d_model, n_heads)
        self.cross_attn = MultiHeadAttention(d_model, n_heads)
        self.ffn = PositionwiseFeedForward(d_model, d_ff, dropout)

        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        memory: torch.Tensor,
        mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if self.pre_norm:
            x = x + self.dropout(self.self_attn(self.norm1(x), mask))
            x = x + self.dropout(self.cross_attn(self.norm2(x), None, memory))
            x = x + self.dropout(self.ffn(self.norm3(x)))
        else:
            x = self.norm1(x + self.dropout(self.self_attn(x, mask)))
            x = self.norm2(x + self.dropout(self.cross_attn(x, None, memory)))
            x = self.norm3(x + self.dropout(self.ffn(x)))
        return x


class TransformerDecoder(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        d_model: int,
        n_heads: int,
        d_ff: int,
        num_layers: int,
        max_len: int = 5000,
        dropout: float = 0.1,
        pre_norm: bool = False,
    ):
        super().__init__()
        self.d_model = d_model

        self.token_emb = TokenEmbedding(vocab_size, d_model)
        self.pos_enc = PositionalEncoding(d_model, max_len=max_len)
        self.dropout = nn.Dropout(dropout)

        self.layers = nn.ModuleList([
            DecoderBlock(d_model, n_heads, d_ff, dropout, pre_norm)
            for _ in range(num_layers)
        ])
        self.final_norm = nn.LayerNorm(d_model)

    def forward(
        self,
        x_ids: torch.Tensor,
        memory: torch.Tensor,
        mask: torch.Tensor | None = None,
        return_attn: bool = False,
    ) -> torch.Tensor:
        x = self.token_emb(x_ids)
        x = self.pos_enc(x)
        x = self.dropout(x)

        if mask is None:
            mask = causal_mask(x.size(1), device=x.device)

        for layer in self.layers:
            x = layer(x, memory, mask)

        return self.final_norm(x)


if __name__ == "__main__":
    batch, seq_dec, seq_enc = 2, 5, 7
    vocab, d_model, n_heads, d_ff, num_layers = 100, 16, 4, 64, 2

    dec_ids = torch.randint(0, vocab, (batch, seq_dec))
    memory = torch.randn(batch, seq_enc, d_model)

    dec = TransformerDecoder(vocab, d_model, n_heads, d_ff, num_layers)
    out = dec(dec_ids, memory)

    print("Вход декодера:", dec_ids.shape)
    print("Память энкодера:", memory.shape)
    print("Выход декодера:", out.shape)
    assert out.shape == (batch, seq_dec, d_model)
    print("Форма сохранена!")