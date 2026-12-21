# Transformer Anatomy

Реализация трансформера с нуля на PyTorch: энкодер, декодер, attention, обучение на reverse sequence, визуализация голов, сверка с HuggingFace BERT.

## Модули

- [x] 0. Тензоры и формы
- [x] 1. Эмбеддинги и позиции
- [x] 2. Scaled dot-product attention (сверено с `F.scaled_dot_product_attention`)
- [x] 3. Multi-head attention
- [x] 4. Feed-forward network (FFN в 2 раза тяжелее MHA по параметрам)
- [x] 5. Residual + LayerNorm (pre/post-norm)
- [x] 6. Полный энкодер
- [x] 7. Декодер: causal mask + cross-attention
- [x] 8. Обучение Seq2SeqTransformer на reverse sequence (accuracy > 0.95)
- [x] 9. Визуализация attention heads (4 головы выучили разные паттерны: предыдущий токен, self, глобальный якорь)
- [x] 10. Сравнение с HuggingFace BERT: 107.3M vs 108.3M, разница 1.02M = pooler + pos_emb + segment_emb + MHA biases

## Ключевые выводы

1. **Attention** = `softmax(QK^T / sqrt(d_k)) @ V`, где `Q, K, V` — линейные проекции входа.
2. **Multi-head** = разрезаем `d_model` на `h` голов через `reshape`/`transpose`, считаем attention параллельно, склеиваем обратно + `W_O`.
3. **FFN** = `Linear(d_model, 4*d_model) → ReLU → Linear(4*d_model, d_model)`, содержит ~2× параметров от MHA.
4. **Энкодер** = эмбеддинги + позиции + `N × (MHA + FFN + residual + LayerNorm)`.
5. **Декодер** отличается двумя вещами: **causal mask** (не смотреть в будущее) и **cross-attention** (`Q` из декодера, `K,V` из энкодера).
6. **Наша реализация эквивалентна `bert-base-cased`** — совпадают гиперпараметры, число параметров (с учётом pooler/pos_emb/biases), формы входа и выхода.