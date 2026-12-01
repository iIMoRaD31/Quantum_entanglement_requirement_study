"""Training loop, early stopping, leak-free compression, equivalence check and the lock guard."""
import copy

import numpy as np
import pandas as pd
import pytest

from qnlp_c1.config import load_config
from qnlp_c1.predict import PredictionLockError
from qnlp_c1.train import (EarlyStopping, append_run, check_equivalence, compress_splits, read_runs, start_guard,
                           train_one)


@pytest.fixture
def cfg(tmp_path):
    c = copy.deepcopy(load_config())
    c["paths"]["predictions"] = str(tmp_path / "predictions")
    c["paths"]["results"] = str(tmp_path / "results")
    return c


def toy_data(n=2, rows=96, seed=0):
    rng = np.random.default_rng(seed)
    out = {}
    for split, m in (("train", rows), ("val", rows // 2), ("test", rows // 2)):
        Z = rng.uniform(0, np.pi, size=(m, n))
        out[split] = (Z, (Z[:, 0] > np.pi / 2).astype(float))
    return out


def run(data, seed=0, max_epochs=4, patience=2, topology="linear"):
    return train_one(data, n=2, layers=1, topology=topology, seed=seed, lr=0.05, batch_size=32,
                     max_epochs=max_epochs, patience=patience, init_std=0.1)


def test_early_stopping_logic():
    es = EarlyStopping(patience=2)
    assert es.step(1.0) == (True, False)
    assert es.step(0.9) == (True, False)
    assert es.step(0.95) == (False, False)
    assert es.step(0.9) == (False, True)     # not strictly better: second epoch without improvement
    with pytest.raises(FloatingPointError):
        EarlyStopping(1).step(float("nan"))


def test_train_one_end_to_end():
    metrics, history, model = run(toy_data())
    assert 1 <= metrics["best_epoch"] <= metrics["epochs_run"] == len(history) <= 4
    best = min(h["val_loss"] for h in history)
    assert metrics["val_loss"] == pytest.approx(best, abs=1e-9)   # best weights restored
    assert history[metrics["best_epoch"] - 1]["val_loss"] == pytest.approx(best)
    assert metrics["n_params"] == 2 * 2 * 1 + 2 + 1
    assert 0.0 <= metrics["test_acc"] <= 1.0 and metrics["mean_grad_norm"] > 0


def test_early_stop_triggers_with_tiny_patience():
    # lr far too high so the validation loss rises: with patience 1 training must stop early.
    data = toy_data(rows=64)
    m, h, _ = train_one(data, n=2, layers=1, topology="full", seed=1, lr=5.0, batch_size=8,
                        max_epochs=30, patience=1, init_std=0.1)
    assert m["stopped_early"] and m["epochs_run"] < 30 and m["epochs_run"] == m["best_epoch"] + 1


def test_same_seed_same_result():
    a, ha, _ = run(toy_data(), seed=3)
    b, hb, _ = run(toy_data(), seed=3)
    assert [x["val_loss"] for x in ha] == [x["val_loss"] for x in hb]
    assert a["test_acc"] == b["test_acc"]


def test_compression_is_fitted_on_train_only(cfg):
    rng = np.random.default_rng(0)
    X_train, X_val = rng.normal(size=(200, 10)), rng.normal(loc=5.0, size=(50, 10))
    Z_train, others, pipe = compress_splits(cfg, 3, X_train, {"val": X_val})
    np.testing.assert_allclose(pipe.named_steps["scale"].mean_, X_train.mean(axis=0))
    np.testing.assert_allclose(Z_train.min(axis=0), 0.0, atol=1e-12)
    np.testing.assert_allclose(Z_train.max(axis=0), np.pi, atol=1e-12)
    assert others["val"].min() >= 0.0 and others["val"].max() <= np.pi   # clipped, not refitted


def test_equivalence_check_small():
    diffs = check_equivalence(3, 2, ["none", "linear", "circular", "full"], samples=3, seed=0)
    assert max(diffs.values()) < 1e-6


def test_training_refuses_without_lock(cfg):
    with pytest.raises(PredictionLockError, match="no locked prediction"):
        start_guard(cfg)


def test_append_run_replaces_same_job(tmp_path):
    path = tmp_path / "runs.csv"
    append_run(path, {"task": "a", "topology": "none", "seed": 0, "test_acc": 0.5})
    append_run(path, {"task": "a", "topology": "full", "seed": 0, "test_acc": 0.6})
    df = append_run(path, {"task": "a", "topology": "none", "seed": 0, "test_acc": 0.7})
    assert len(df) == 2 and len(read_runs(path)) == 2
    assert float(df.loc[df.topology == "none", "test_acc"].iloc[0]) == 0.7
