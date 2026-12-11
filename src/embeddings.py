"""Эмбеддинги и позиционное кодирование."""
import math
import torch
from torch import nn


class TokenEmbedding(nn.Module):
    """Превращает индексы токенов в векторы.

    nn.Embedding(V, d_model) — это просто обучаемая матрица формы (V, d_model).
    Когда мы подаём на вход индексы формы (batch, seq), PyTorch
    "выбирает" соответствующие строки из этой матрицы и возвращает
    тензор формы (batch, seq, d_model).
    """
    def __init__(self, vocab_size: int, d_model: int):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, d_model)
        self.d_model = d_model

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, seq) — индексы токенов
        # out: (batch, seq, d_model)
        return self.embedding(x) * math.sqrt(self.d_model)


class PositionalEncoding(nn.Module):
    """Синусоидальное позиционное кодирование (Vaswani et al., 2017).

    Создаёт матрицу (max_len, d_model), где каждая строка — позиция токена.
    Прибавляется к эмбеддингам.
    """
    def __init__(self, d_model: int, max_len: int = 5000):
        super().__init__()
        # Создаём матрицу (max_len, d_model)
        pe = torch.zeros(max_len, d_model)
        # position: (max_len, 1)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        # div_term: (d_model/2,)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))

        # PE[pos, 2i]   = sin(pos / 10000^(2i/d_model))
        # PE[pos, 2i+1] = cos(pos / 10000^(2i/d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)

        # Добавляем batch-ось: (1, max_len, d_model)
        pe = pe.unsqueeze(0)
        # register_buffer — тензор не является параметром (не обучается),
        # но сохраняется вместе с моделью и переносится на устройство
        self.register_buffer("pe", pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, seq, d_model)
        # Возвращаем x + pe[:, :seq, :]
        # Размерность pe: (1, seq, d_model) — broadcasting по batch
        return x + self.pe[:, :x.size(1), :]


if __name__ == "__main__":
    # Проверка форм
    batch, seq, vocab, d_model = 2, 5, 100, 8
    x_ids = torch.randint(0, vocab, (batch, seq))

    token_emb = TokenEmbedding(vocab, d_model)
    pos_enc = PositionalEncoding(d_model)

    x = token_emb(x_ids)
    assert x.shape == (batch, seq, d_model), f"Ожидали {(batch, seq, d_model)}, получили {x.shape}"

    x_pos = pos_enc(x)
    assert x_pos.shape == (batch, seq, d_model), f"Ожидали {(batch, seq, d_model)}, получили {x_pos.shape}"

    print("Индексы:        ", x_ids.shape)
    print("Эмбеддинги:     ", x.shape)
    print("С позициями:    ", x_pos.shape)
    print("Все проверки пройдены!")