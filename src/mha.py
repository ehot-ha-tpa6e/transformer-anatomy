"""Multi-Head Attention."""
import torch
from torch import nn
from src.attention import scaled_dot_product_attention


class MultiHeadAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int):
        super().__init__()
        assert d_model % n_heads == 0, "d_model должно делиться на n_heads"
        
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_k = d_model // n_heads  # размерность одной головы

        # Одна общая матрица для всех голов (потом разрежем)
        self.W_Q = nn.Linear(d_model, d_model, bias=False)
        self.W_K = nn.Linear(d_model, d_model, bias=False)
        self.W_V = nn.Linear(d_model, d_model, bias=False)
        
        # Финальная проекция после конкатенации голов
        self.W_O = nn.Linear(d_model, d_model, bias=False)

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None):
        batch, seq, _ = x.shape

        # 1. Проекции: (batch, seq, d_model)
        Q = self.W_Q(x)
        K = self.W_K(x)
        V = self.W_V(x)

        # 2. Разрезаем на головы:
        # (batch, seq, d_model) -> (batch, seq, n_heads, d_k) -> (batch, n_heads, seq, d_k)
        Q = Q.view(batch, seq, self.n_heads, self.d_k).transpose(1, 2)
        K = K.view(batch, seq, self.n_heads, self.d_k).transpose(1, 2)
        V = V.view(batch, seq, self.n_heads, self.d_k).transpose(1, 2)

        # 3. Считаем attention для всех голов сразу (4D тензоры)
        # out: (batch, n_heads, seq, d_k)
        out, _ = scaled_dot_product_attention(Q, K, V, mask)

        # 4. Склеиваем головы обратно:
        # (batch, n_heads, seq, d_k) -> (batch, seq, n_heads, d_k) -> (batch, seq, d_model)
        out = out.transpose(1, 2).contiguous().view(batch, seq, self.d_model)

        # 5. Финальная проекция
        out = self.W_O(out)
        return out