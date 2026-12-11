"""Scaled dot-product attention — базовая операция трансформера."""
import math
import torch
from torch import nn
import torch.nn.functional as F


def scaled_dot_product_attention(
    Q: torch.Tensor,   # (batch, seq_q, d_k)
    K: torch.Tensor,   # (batch, seq_k, d_k)
    V: torch.Tensor,   # (batch, seq_k, d_v)
    mask: torch.Tensor | None = None,  # (batch, seq_q, seq_k), True = маскировать
) -> tuple[torch.Tensor, torch.Tensor]:
    """Считает attention.

    Возвращает:
        out:     (batch, seq_q, d_v) — взвешенные суммы V
        weights: (batch, seq_q, seq_k) — веса attention (после softmax)
    """
    d_k = Q.size(-1)

    # 1. Скоры: (batch, seq_q, d_k) @ (batch, d_k, seq_k) -> (batch, seq_q, seq_k)
    scores = Q @ K.transpose(-1, -2) / math.sqrt(d_k)

    # 2. Маска: если True — ставим -inf, чтобы после softmax стал 0
    if mask is not None:
        scores = scores.masked_fill(mask, float("-inf"))

    # 3. Softmax по последней оси (по ключам)
    weights = F.softmax(scores, dim=-1)

    # 4. Взвешенная сумма V
    # (batch, seq_q, seq_k) @ (batch, seq_k, d_v) -> (batch, seq_q, d_v)
    out = weights @ V
    return out, weights


if __name__ == "__main__":
    # Проверка форм
    batch, seq_q, seq_k, d_k, d_v = 2, 3, 4, 5, 5
    Q = torch.randn(batch, seq_q, d_k)
    K = torch.randn(batch, seq_k, d_k)
    V = torch.randn(batch, seq_k, d_v)

    out, weights = scaled_dot_product_attention(Q, K, V)

    print("Q:      ", Q.shape)
    print("K:      ", K.shape)
    print("V:      ", V.shape)
    print("scores: ", weights.shape)  # (2, 3, 4)
    print("out:    ", out.shape)      # (2, 3, 5)

    # Проверка: сумма весов по последней оси = 1
    sums = weights.sum(dim=-1)
    assert torch.allclose(sums, torch.ones_like(sums), atol=1e-6), "Сумма весов должна быть 1"
    print("Все проверки пройдены!")