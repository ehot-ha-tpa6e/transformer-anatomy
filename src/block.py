"""EncoderBlock: MHA + FFN + residual + LayerNorm."""
import torch
from torch import nn

from src.mha import MultiHeadAttention
from src.ffn import PositionwiseFeedForward


class EncoderBlock(nn.Module):
    """Один блок энкодера трансформера.

    Post-norm вариант (как в оригинальной статье):
        x = LN(x + MHA(x))
        x = LN(x + FFN(x))

    Pre-norm вариант (как в GPT/LLaMA):
        x = x + MHA(LN(x))
        x = x + FFN(LN(x))
    """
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
        self.mha = MultiHeadAttention(d_model, n_heads)
        self.ffn = PositionwiseFeedForward(d_model, d_ff, dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        if self.pre_norm:
            # Pre-norm: нормализуем ВХОД перед sublayer
            x = x + self.dropout(self.mha(self.norm1(x), mask))
            x = x + self.dropout(self.ffn(self.norm2(x)))
        else:
            # Post-norm: нормализуем ВЫХОД после sublayer
            x = self.norm1(x + self.dropout(self.mha(x, mask)))
            x = self.norm2(x + self.dropout(self.ffn(x)))
        return x


if __name__ == "__main__":
    batch, seq, d_model, n_heads, d_ff = 2, 5, 16, 4, 64
    x = torch.randn(batch, seq, d_model)

    block_post = EncoderBlock(d_model, n_heads, d_ff, pre_norm=False)
    block_pre = EncoderBlock(d_model, n_heads, d_ff, pre_norm=True)

    out_post = block_post(x)
    out_pre = block_pre(x)

    print("Вход: ", x.shape)
    print("Post-norm выход:", out_post.shape)
    print("Pre-norm выход: ", out_pre.shape)
    assert out_post.shape == x.shape
    assert out_pre.shape == x.shape
    print("Формы сохранены!")