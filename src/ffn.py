"""Feed-Forward Network (FFN)."""
import torch
from torch import nn


class PositionwiseFeedForward(nn.Module):
    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        # Слой расширения + активация + слой сужения
        self.linear_1 = nn.Linear(d_model, d_ff)
        self.linear_2 = nn.Linear(d_ff, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, seq, d_model)
        
        # 1. Расширяем: (batch, seq, d_model) -> (batch, seq, d_ff)
        x = self.linear_1(x)
        
        # 2. Нелинейность (ReLU или GELU)
        x = torch.relu(x)
        
        # 3. Dropout (для регуляризации, чтобы не переобучаться)
        x = self.dropout(x)
        
        # 4. Сужаем: (batch, seq, d_ff) -> (batch, seq, d_model)
        x = self.linear_2(x)
        
        return x


if __name__ == "__main__":
    batch, seq, d_model, d_ff = 2, 5, 8, 32
    x = torch.randn(batch, seq, d_model)
    
    ffn = PositionwiseFeedForward(d_model, d_ff, dropout=0.0)
    out = ffn(x)
    
    print("Вход: ", x.shape)
    print("Выход:", out.shape)
    assert out.shape == x.shape, "Форма выхода FFN должна совпадать со входом"
    print("Форма сохранена!")
    
    # Считаем параметры
    params = sum(p.numel() for p in ffn.parameters())
    print(f"Параметров в FFN: {params}")