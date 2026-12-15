"""Multi-Head Attention с поддержкой cross-attention и возвратом весов."""
import torch
from torch import nn

from src.attention import scaled_dot_product_attention


class MultiHeadAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int):
        super().__init__()
        assert d_model % n_heads == 0, "d_model должно делиться на n_heads"

        self.d_model = d_model
        self.n_heads = n_heads
        self.d_k = d_model // n_heads

        self.W_Q = nn.Linear(d_model, d_model, bias=False)
        self.W_K = nn.Linear(d_model, d_model, bias=False)
        self.W_V = nn.Linear(d_model, d_model, bias=False)
        self.W_O = nn.Linear(d_model, d_model, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        mask: torch.Tensor | None = None,
        memory: torch.Tensor | None = None,
        return_attn: bool = False,
    ):
        """
        Если memory is None  — self-attention: Q, K, V из x.
        Если memory задан  — cross-attention: Q из x, K, V из memory.
        return_attn=True   — возвращает (out, weights).
        """
        batch, seq_q, _ = x.shape

        Q = self.W_Q(x)

        if memory is None:
            K = self.W_K(x)
            V = self.W_V(x)
            seq_k = seq_q
        else:
            assert x.size(0) == memory.size(0), (
                f"batch size x ({x.size(0)}) != batch size memory ({memory.size(0)})"
            )
            K = self.W_K(memory)
            V = self.W_V(memory)
            seq_k = memory.size(1)

        # reshape вместо view — безопасно для неконтигуальных тензоров
        Q = Q.reshape(batch, seq_q, self.n_heads, self.d_k).transpose(1, 2)
        K = K.reshape(batch, seq_k, self.n_heads, self.d_k).transpose(1, 2)
        V = V.reshape(batch, seq_k, self.n_heads, self.d_k).transpose(1, 2)

        out, weights = scaled_dot_product_attention(Q, K, V, mask)

        out = out.transpose(1, 2).contiguous().reshape(batch, seq_q, self.d_model)
        out = self.W_O(out)

        if return_attn:
            return out, weights
        return out