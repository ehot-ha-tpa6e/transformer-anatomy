"""Полный энкодер трансформера: эмбеддинги + позиции + N × EncoderBlock."""
import torch
from torch import nn

from src.embeddings import TokenEmbedding, PositionalEncoding
from src.block import EncoderBlock


class TransformerEncoder(nn.Module):
    """Стек из N блоков энкодера с эмбеддингами и позиционным кодированием."""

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
        self.num_layers = num_layers

        self.token_emb = TokenEmbedding(vocab_size, d_model)
        self.pos_enc = PositionalEncoding(d_model, max_len=max_len)
        self.dropout = nn.Dropout(dropout)

        # N блоков энкодера. nn.ModuleList — чтобы PyTorch зарегистрировал
        # параметры всех блоков (обычный list этого не делает!).
        self.layers = nn.ModuleList([
            EncoderBlock(
                d_model=d_model,
                n_heads=n_heads,
                d_ff=d_ff,
                dropout=dropout,
                pre_norm=pre_norm,
            )
            for _ in range(num_layers)
        ])

        # Финальный LayerNorm (нужен для pre-norm варианта)
        self.final_norm = nn.LayerNorm(d_model)

    def forward(self, x_ids: torch.Tensor, mask: torch.Tensor | None = None, return_attn: bool = False) -> torch.Tensor:
        """
        Args:
            x_ids: (batch, seq) — индексы токенов
            mask:  (batch, seq, seq) или None — маска attention

        Returns:
            (batch, seq, d_model) — обогащённые представления токенов
        """
        # 1. Эмбеддинги + позиции
        x = self.token_emb(x_ids)         # (batch, seq, d_model)
        x = self.pos_enc(x)               # + позиции
        x = self.dropout(x)

        # 2. N блоков
        for layer in self.layers:
            x = layer(x, mask)

        # 3. Финальная нормализация
        x = self.final_norm(x)
        return x


if __name__ == "__main__":
    batch, seq = 2, 5
    vocab, d_model, n_heads, d_ff, num_layers = 100, 16, 4, 64, 2

    x_ids = torch.randint(0, vocab, (batch, seq))
    encoder = TransformerEncoder(vocab, d_model, n_heads, d_ff, num_layers)
    out = encoder(x_ids)

    print("Вход (индексы):", x_ids.shape)
    print("Выход:         ", out.shape)
    assert out.shape == (batch, seq, d_model)
    print("Форма сохранена!")

    # Разбивка параметров
    emb_p = sum(p.numel() for p in encoder.token_emb.parameters())
    blocks_p = sum(p.numel() for p in encoder.layers.parameters())
    norm_p = sum(p.numel() for p in encoder.final_norm.parameters())
    total_p = sum(p.numel() for p in encoder.parameters())
    print(f"Параметров: эмбеддинги={emb_p}, блоки={blocks_p}, norm={norm_p}, всего={total_p}")