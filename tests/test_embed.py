"""Step 2 caching logic with a fake encoder (no model download): row order, resume, growth, staleness."""
import copy
import json

import numpy as np
import pandas as pd
import pytest

from qnlp_c1.config import load_config
from qnlp_c1.data import add_class_rank, pool_content_hash, pool_meta_path, pool_path
from qnlp_c1.data import InsufficientDataError
from qnlp_c1.embed import embed_task, load_embeddings, load_split, output_paths, plan_parts, select_rows

TASK = "sst2"   # any configured task name; its pool lives in tmp_path here


def fake_vec(text: str) -> np.ndarray:
    v = np.array([len(text), sum(map(ord, text)) % 97, 1.0], dtype=np.float32)
    return v / np.linalg.norm(v)


class CountingEncoder:
    def __init__(self):
        self.n_texts = 0

    def __call__(self, texts):
        self.n_texts += len(texts)
        return np.stack([fake_vec(t) for t in texts])


@pytest.fixture
def cfg(tmp_path):
    c = copy.deepcopy(load_config())
    c["paths"]["processed"] = str(tmp_path / "processed")
    c["paths"]["embeddings"] = str(tmp_path / "embeddings")
    c["embedder"]["chunk_size"] = 2
    return c


def write_pool(cfg, n0=6, n1=7, tag=""):
    df = pd.DataFrame({"text": [f"text {tag}{i}" for i in range(n0 + n1)], "label": [0] * n0 + [1] * n1})
    pool = add_class_rank(df, 0)
    path = pool_path(cfg, TASK)
    path.parent.mkdir(parents=True, exist_ok=True)
    pool.to_parquet(path, index=False)
    pool_meta_path(cfg, TASK).write_text(json.dumps({"content_sha256": pool_content_hash(pool),
                                                     "max_balanced_size": min(n0, n1)}))
    return pool


def run(cfg, n, enc=None, **kw):
    enc = enc or CountingEncoder()
    return embed_task(cfg, TASK, n, enc, recheck_rows=0, log=lambda m: None, **kw), enc


def test_select_rows_order_and_shortage():
    pool = add_class_rank(pd.DataFrame({"text": list("abcdefg"), "label": [0, 0, 0, 1, 1, 1, 1]}), 0)
    rows = select_rows(pool, 2)
    assert rows["label"].tolist() == [0, 0, 1, 1] and rows["class_rank"].tolist() == [0, 1, 0, 1]
    with pytest.raises(ValueError, match="class 0"):
        select_rows(pool, 4)


def test_plan_parts():
    assert plan_parts(5, 2) == [(0, 0, 2), (0, 2, 4), (0, 4, 5), (1, 0, 2), (1, 2, 4), (1, 4, 5)]


def test_rows_align_with_pool_and_vectors(cfg):
    write_pool(cfg)
    summary, enc = run(cfg, 5)
    assert summary["shape"] == [10, 3] and enc.n_texts == 10
    X, rows = load_embeddings(cfg, TASK)
    for i, text in enumerate(rows["text"]):
        np.testing.assert_allclose(X[i], fake_vec(text), rtol=0, atol=1e-7)
    assert rows["label"].tolist() == [0] * 5 + [1] * 5


def test_resume_skips_cached_parts(cfg):
    write_pool(cfg)
    run(cfg, 5)
    _, enc = run(cfg, 5)
    assert enc.n_texts == 0


def test_growth_embeds_only_missing_rows(cfg):
    write_pool(cfg)
    run(cfg, 3)                      # parts per class: ranks [0,2) and [2,3)
    summary, enc = run(cfg, 5)       # part [2,4) is too short -> redone; [4,5) is new
    assert enc.n_texts == 2 * (2 + 1)
    assert summary["shape"] == [10, 3]
    load_embeddings(cfg, TASK)


def test_changed_pool_invalidates_cache(cfg):
    write_pool(cfg)
    run(cfg, 5)
    write_pool(cfg, tag="new ")
    with pytest.raises(ValueError, match="pool changed"):
        load_embeddings(cfg, TASK)
    _, enc = run(cfg, 5)
    assert enc.n_texts == 10
    load_embeddings(cfg, TASK)


def test_pool_not_matching_meta_raises(cfg):
    pool = write_pool(cfg)
    pool.assign(text=pool["text"] + "!").to_parquet(pool_path(cfg, TASK), index=False)
    with pytest.raises(ValueError, match="does not match its .meta.json"):
        run(cfg, 5)


def test_load_split_slices_by_class_rank(cfg):
    write_pool(cfg)
    run(cfg, 5)
    sizes = {"train": 2, "val": 1, "test": 2}
    _, rows = load_embeddings(cfg, TASK)
    seen = []
    for split, (lo, hi) in {"train": (0, 2), "val": (2, 3), "test": (3, 5)}.items():
        X, y = load_split(cfg, TASK, split, sizes)
        expected = rows[(rows["class_rank"] >= lo) & (rows["class_rank"] < hi)]
        assert X.shape == (2 * sizes[split], 3) and np.bincount(y).tolist() == [sizes[split]] * 2
        for vec in X:
            assert any(np.allclose(vec, fake_vec(t), atol=1e-7) for t in expected["text"])
        seen += [tuple(v) for v in X]
    assert len(set(seen)) == len(seen)   # disjoint splits
    with pytest.raises(InsufficientDataError):
        load_split(cfg, TASK, "train", {"train": 4, "val": 1, "test": 1})   # 6 > 5 embedded per class


def test_tampered_rows_detected(cfg):
    write_pool(cfg)
    run(cfg, 5)
    rows_path = output_paths(cfg, TASK)["rows"]
    rows = pd.read_parquet(rows_path)
    rows.loc[0, "text_sha1"] = "0" * 40
    rows.to_parquet(rows_path, index=False)
    with pytest.raises(ValueError, match="do not match"):
        load_embeddings(cfg, TASK)
