# Transformer Anatomy: трансформер с нуля + генерация кода

Реализация трансформера с нуля на PyTorch: scaled dot-product attention, multi-head attention, FFN, residual + LayerNorm, энкодер, декодер с causal mask и cross-attention. Проект разбит на модули с проверкой форм тензоров на каждом шаге, визуализацией attention-голов, сверкой с HuggingFace BERT и обучением Seq2Seq на генерацию Python-кода по условию (TinyGSM).

## Модули

| # | Тема | Результат |
|---|---|---|
| 0 | Тензоры и формы | `(batch, seq, d_model)`, проверка размерностей |
| 1 | Эмбеддинги + позиционное кодирование | `nn.Embedding(V, d_model)`, синусоидальные позиции |
| 2 | Scaled dot-product attention | ручная реализация, сверено с `F.scaled_dot_product_attention` (совпадение до 1e-6) |
| 3 | Multi-head attention | reshape/transpose по головам, `W_Q, W_K, W_V, W_O` |
| 4 | Feed-Forward Network | `d_ff = 4 * d_model`, показано: FFN ≈ 2× тяжелее MHA по параметрам |
| 5 | Residual + LayerNorm | pre-norm / post-norm, свойства LayerNorm (mean≈0, var≈1) |
| 6 | Полный энкодер | `TokenEmbedding + PositionalEncoding + N × EncoderBlock` |
| 7 | Декодер | causal mask + cross-attention (`Q` из декодера, `K,V` из энкодера) |
| 8 | Обучение Seq2Seq | reverse sequence, accuracy > 0.95 |
| 9 | Визуализация attention heads | разные головы выучили разные паттерны: предыдущий токен, self, глобальный якорь |
| 10 | Сравнение с HF BERT | наша реализация 107.3M vs HF 108.3M, разница 1.02M = pooler + pos_emb + segment_emb + MHA biases; формы входа/выхода совпадают |

## Сверка с HuggingFace BERT

- Гиперпараметры совпадают: `vocab_size=28996`, `hidden_size=768`, `num_hidden_layers=12`, `num_attention_heads=12`.
- Разница в 1.02M параметров объясняется тем, что в HF BERT есть pooler (`590,592`), обучаемые position embeddings (`393,216`), segment embeddings (`1,536`) и biases в MHA (`36,864`). У нас позиции фиксированные, MHA без bias и без pooler.
- Формы входа `(batch, seq)` и выхода `(batch, seq, 768)` полностью совпадают.

## Генерация кода (TinyGSM)

### Данные

- `SlavaYus/tinysms_qa_12m`: 11.8M train (60 parquet-шардов), 1 919 test (только `question`, `code=None`).
- Формат ответа: `def solve() -> int:` + тело + `return result`.
- 86 уникальных символов в `code`, не-ASCII символов нет.
- Длины: `question` mean 178.7 символов, `code` mean 237.6; 95-й квантиль `code` ≈ 454 символа.

### Реализация

- Токенизатор: посимвольный (`CharTokenizer`, vocab ~90).
- Модель: собственный `Seq2SeqTransformer` (d_model=256, n_heads=4, d_ff=1024, 4+4 слоёв, ~18M параметров).
- Обучение: Colab T4, 50k train / 5k val, batch=128, 5 эпох, ~7.6 мин/эпоха.
- Чекпоинты сохраняются на Google Drive после каждой эпохи.

### Результаты обучения

| Эпоха | train_loss | val_loss | Время (T4) |
|---|---|---|---|
| 1 | 1.6650 | 1.0996 | 447.7 с |
| 2 | 0.9204 | 0.6459 | 457.8 с |
| 3 | 0.6492 | 0.5472 | 457.4 с |
| 4 | 0.5663 | 0.5133 | 457.1 с |
| 5 | 0.5366 | 0.5010 | 457.3 с |

### Прокси-метрики (50 val-примеров, greedy decoding)

| Метрика | Значение |
|---|---|
| `valid_python` (ast.parse без ошибок) | 0.760 |
| `has_def_solve` | 1.000 |
| `has_return` | 0.540 |
| `exact_match` | 0.000 |

## Ограничения и что улучшить

- Greedy decoding без штрафов склонен к зацикливанию (`balls = balls - balls` × N). Решается `repetition_penalty` и `no_repeat_ngram_size` — в планах.
- Посимвольная генерация длинная (~250 шагов); BPE-токенизатор сократит длину в 3–4 раза и ускорит обучение.
- 50k примеров из 11.8M — малая часть. Для семантики (вычислений по условию) нужны сотни тысяч примеров и больше эпох.
- `exact_match` = 0 при таком бюджете ожидаем; в дальнейшем — сравнение исполнения `solve()` с эталоном.

## Структура

```text
transformer-anatomy/
├── src/
│   ├── attention.py
│   ├── mha.py
│   ├── ffn.py
│   ├── block.py
│   ├── encoder.py
│   ├── decoder.py
│   └── model.py
├── notebooks/
│   ├── 00_shapes.ipynb
│   ├── 01_embeddings.ipynb
│   ├── 02_attention.ipynb
│   ├── 03_mha.ipynb
│   ├── 04_ffn.ipynb
│   ├── 05_block.ipynb
│   ├── 06_encoder.ipynb
│   ├── 07_decoder.ipynb
│   ├── 08_train_reverse.ipynb
│   ├── 09_attention_viz.ipynb
│   └── 10_compare_hf.ipynb
├── tests/
├── hw2_code_gen/
│   ├── src/
│   │   ├── tokenizer.py
│   │   ├── dataset.py
│   │   └── data.py
│   ├── notebooks/
│   │   ├── 01_eda.ipynb
│   │   ├── 02_baseline.ipynb
│   │   └── 03_train_long.ipynb
│   └── tests/
└── models/

## Быстрый запуск

git clone https://github.com/ehot-ha-tpa6e/transformer-anatomy.git
cd transformer-anatomy

python -m venv venv
# Windows:
.\venv\Scripts\Activate.ps1
# Linux/macOS:
source venv/bin/activate

pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt

# Юнит-тесты модулей
python tests/test_attention.py
python tests/test_encoder.py

# HW2 (TinyGSM) — рекомендуется на GPU (Colab T4)
python hw2_code_gen/tests/test_dataset.py
Источники
Vaswani et al., «Attention Is All You Need», 2017

Devlin et al., BERT, 2019

Lan et al., ALBERT, 2019

TinyGSM: https://huggingface.co/datasets/SlavaYus/tinysms_qa_12m