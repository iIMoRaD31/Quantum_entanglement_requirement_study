"""Data tests (CLAUDE.md Section 8): dedupe, balanced and disjoint splits. Text fixes: test_cleaning.py."""
import numpy as np
import pandas as pd
import pytest

from qnlp_c1.data import (InsufficientDataError, add_class_rank, dedupe, max_balanced_size,
                          pool_content_hash, take_split)

SIZES = {"train": 5, "val": 2, "test": 3}


def test_dedupe_counts():
    df = pd.DataFrame({"text": ["a  b", "a b", "c", "c ", "d", "e"], "label": [0, 0, 0, 1, 1, 1]})
    out, counts = dedupe(df)
    # "a  b"/"a b" are one text (duplicate); "c"/"c " conflict and are both removed.
    assert sorted(out["text"]) == ["a b", "d", "e"]
    assert counts["duplicate_rows_removed"] == 1
    assert counts["conflicting_texts"] == 1 and counts["conflicting_rows_removed"] == 2


def _pool(n0, n1, seed=0):
    df = pd.DataFrame({"text": [f"t{i}" for i in range(n0 + n1)], "label": [0] * n0 + [1] * n1})
    return add_class_rank(df, seed)


def test_splits_are_balanced_and_disjoint():
    pool = _pool(12, 15)
    parts = {s: take_split(pool, SIZES, s) for s in SIZES}
    for split, part in parts.items():
        assert (part["label"].value_counts() == SIZES[split]).all()
    texts = [set(p["text"]) for p in parts.values()]
    assert not (texts[0] & texts[1]) and not (texts[0] & texts[2]) and not (texts[1] & texts[2])


def test_same_seed_same_order_and_nested_train():
    a, b = _pool(12, 15, seed=0), _pool(12, 15, seed=0)
    pd.testing.assert_frame_equal(a, b)
    small = set(take_split(a, {"train": 3, "val": 2, "test": 3}, "train")["text"])
    large = set(take_split(a, {"train": 5, "val": 2, "test": 3}, "train")["text"])
    assert small < large


def test_short_class_raises_clear_error():
    pool = _pool(9, 15)  # class 0 has 9 < 5 + 2 + 3
    with pytest.raises(InsufficientDataError, match="class 0: 9 examples available, 10 requested"):
        take_split(pool, SIZES, "train", task="toy")


def test_max_balanced_size():
    assert max_balanced_size(_pool(9, 15)) == 9
    assert max_balanced_size(pd.DataFrame({"label": np.ones(4, dtype=int)})) == 0


def test_pool_hash_detects_changes():
    a = _pool(4, 4)
    b = a.copy()
    b.loc[0, "text"] = "changed"
    assert pool_content_hash(a) == pool_content_hash(_pool(4, 4))
    assert pool_content_hash(a) != pool_content_hash(b)
