import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import torch
from hw2_code_gen.src.tokenizer import CharTokenizer
from hw2_code_gen.src.dataset import CodeGenDataset, PadCollator


def test_tokenizer_roundtrip():
    tok = CharTokenizer.build_from_texts(["abc", "def solve():\n    return 1"])
    ids = tok.encode("abc", add_bos=True, add_eos=True)
    assert ids[0] == tok.bos_id
    assert ids[-1] == tok.eos_id
    assert tok.decode(ids) == "abc"
    print(f"Vocab size: {tok.vocab_size}")
    print("Roundtrip OK")


def test_dataset_and_collator():
    tok = CharTokenizer.build_from_texts(["abcdef"])
    rows = [
        {"question": "ab", "code": "cd"},
        {"question": "abc", "code": "defg"},
    ]
    ds = CodeGenDataset(rows, tok, max_src_len=10, max_tgt_len=10)
    item = ds[0]
    assert item["src_ids"].ndim == 1
    assert item["tgt_ids"][0].item() == tok.bos_id
    assert item["tgt_ids"][-1].item() == tok.eos_id

    coll = PadCollator(tok.pad_id)
    batch = coll([ds[0], ds[1]])
    print("Batch shapes:", batch["src_ids"].shape, batch["tgt_ids"].shape)
    assert batch["src_ids"].shape == (2, 3)
    print("Dataset + collator OK")


if __name__ == "__main__":
    test_tokenizer_roundtrip()
    test_dataset_and_collator()
    print("Все тесты токенизатора/датасета пройдены!")