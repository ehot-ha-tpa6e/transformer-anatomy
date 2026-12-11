import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
import torch.nn.functional as F
from src.attention import scaled_dot_product_attention


def test_shapes():
    batch, seq_q, seq_k, d_k = 2, 3, 4, 5
    Q = torch.randn(batch, seq_q, d_k)
    K = torch.randn(batch, seq_k, d_k)
    V = torch.randn(batch, seq_k, d_k)
    out, weights = scaled_dot_product_attention(Q, K, V)
    assert out.shape == (batch, seq_q, d_k)
    assert weights.shape == (batch, seq_q, seq_k)


def test_weights_sum_to_one():
    batch, seq, d_k = 2, 4, 8
    Q = torch.randn(batch, seq, d_k)
    K = torch.randn(batch, seq, d_k)
    V = torch.randn(batch, seq, d_k)
    _, weights = scaled_dot_product_attention(Q, K, V)
    sums = weights.sum(dim=-1)
    assert torch.allclose(sums, torch.ones_like(sums), atol=1e-6)


def test_matches_pytorch():
    batch, seq, d_k = 2, 3, 4
    Q = torch.randn(batch, seq, d_k)
    K = torch.randn(batch, seq, d_k)
    V = torch.randn(batch, seq, d_k)
    out_ours, _ = scaled_dot_product_attention(Q, K, V)
    out_torch = F.scaled_dot_product_attention(Q, K, V)
    assert torch.allclose(out_ours, out_torch, atol=1e-5)


if __name__ == "__main__":
    test_shapes()
    test_weights_sum_to_one()
    test_matches_pytorch()
    print("Все тесты attention пройдены!")