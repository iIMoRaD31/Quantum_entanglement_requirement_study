"""Step 3 headroom: nested CV on synthetic data, fold-only fitting, gate rule (small and fast)."""
import copy

import numpy as np
import pandas as pd
import pytest
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

import qnlp_c1.headroom as headroom
from qnlp_c1.compress import VARIANTS, compression_pipeline, variance_retained, variant_steps
from qnlp_c1.config import load_config


@pytest.fixture
def cfg():
    c = copy.deepcopy(load_config())
    c["headroom"]["cv_folds"] = 3
    c["nonlinearity"]["lr_C"] = [0.1, 1.0]
    c["nonlinearity"]["svm_C"] = [1.0, 10.0]
    c["nonlinearity"]["svm_gamma"] = [0.3, 1.0]
    return c


def linear_data(n=200, d=6, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, d))
    y = (X[:, 0] + 0.5 * X[:, 1] > 0).astype(int)
    return X, y


def xor_data(n=300, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.uniform(-1, 1, size=(n, 2))
    y = ((X[:, 0] > 0) ^ (X[:, 1] > 0)).astype(int)
    return X, y


def test_linear_data_both_models_high(cfg):
    X, y = linear_data()
    for model in headroom.MODELS:
        r = headroom.nested_cv_accuracy(X, y, cfg, model, k=6)
        assert r["cv_mean"] > 0.8, (model, r)
        assert len(r["fold_accs"]) == 3 and len(r["best_params"]) == 3


def test_xor_needs_the_kernel(cfg):
    X, y = xor_data()
    lr = headroom.nested_cv_accuracy(X, y, cfg, "logreg", k=2)
    svm = headroom.nested_cv_accuracy(X, y, cfg, "rbf_svm", k=2)
    assert lr["cv_mean"] < 0.7 and svm["cv_mean"] > 0.85, (lr["cv_mean"], svm["cv_mean"])


class SpyScaler(StandardScaler):
    fit_sizes: list = []

    def fit(self, X, y=None, sample_weight=None):
        SpyScaler.fit_sizes.append(len(X))
        return super().fit(X, y, sample_weight)


def test_compression_is_fitted_inside_folds_only(cfg, monkeypatch):
    """No scaler fit (hence no PCA fit after it) ever sees all rows: only fold training parts."""
    real_steps = headroom.variant_steps

    def spy_steps(cfg, k, variant):
        steps = real_steps(cfg, k, variant)
        return [("scale", SpyScaler())] + steps[1:]

    monkeypatch.setattr(headroom, "variant_steps", spy_steps)
    X, y = linear_data(n=90)
    for variant in VARIANTS:
        SpyScaler.fit_sizes = []
        headroom.nested_cv_accuracy(X, y, cfg, "logreg", k=3, variant=variant)
        assert SpyScaler.fit_sizes, "the spy scaler was never fitted"
        assert max(SpyScaler.fit_sizes) <= 60, SpyScaler.fit_sizes   # outer training part = 2/3 of 90


def test_pipeline_order(cfg):
    search = headroom.make_search(cfg, "rbf_svm", 4, seed=0)
    assert [name for name, _ in search.estimator.steps] == ["scale", "pca", "clf"]
    assert set(search.param_grid) == {"clf__C", "clf__gamma"}
    search = headroom.make_search(cfg, "logreg", 4, seed=0, variant="pca_angle")
    assert [name for name, _ in search.estimator.steps] == ["scale", "pca", "angle", "clf"]
    with pytest.raises(ValueError, match="feature variant"):
        headroom.make_search(cfg, "logreg", 4, seed=0, variant="nca")


def test_angle_variant_range_and_clipping(cfg):
    """pca_angle maps the fitted data onto exactly [0, pi] per feature and clips new data to it."""
    X, _ = linear_data(n=120, d=10)
    pipe = Pipeline(variant_steps(cfg, 4, "pca_angle")).fit(X[:80])
    train = pipe.transform(X[:80])
    np.testing.assert_allclose(train.min(axis=0), 0.0, atol=1e-12)
    np.testing.assert_allclose(train.max(axis=0), np.pi, atol=1e-12)
    held_out = pipe.transform(np.vstack([X[80:], 100 * X[80:]]))   # far outside the fitted range
    assert held_out.min() >= 0.0 and held_out.max() <= np.pi
    assert (held_out == 0.0).any() and (held_out == np.pi).any()   # some values were clipped
    plain = Pipeline(variant_steps(cfg, 4, "pca")).fit(X[:80]).transform(X[:80])
    assert plain.min() < 0.0   # the pca variant is not rescaled


def test_xor_needs_the_kernel_with_angles(cfg):
    X, y = xor_data()
    lr = headroom.nested_cv_accuracy(X, y, cfg, "logreg", k=2, variant="pca_angle")
    svm = headroom.nested_cv_accuracy(X, y, cfg, "rbf_svm", k=2, variant="pca_angle")
    assert lr["cv_mean"] < 0.7 and svm["cv_mean"] > 0.85, (lr["cv_mean"], svm["cv_mean"])


def test_gate_table_refuses_mixed_variants():
    df = pd.DataFrame([{"task": "a", "k": 6, "model": "rbf_svm", "cv_mean": 0.7, "variant": v} for v in VARIANTS])
    with pytest.raises(ValueError, match="one feature variant"):
        headroom.gate_table(df, 0.6)


def test_variance_retained_grows_with_k():
    X, _ = linear_data(d=8)
    v = [variance_retained(X, k) for k in (2, 4, 8)]
    assert v[0] < v[1] < v[2] and v[2] == pytest.approx(1.0)
    assert compression_pipeline(3).fit_transform(X).shape == (len(X), 3)


def gate_frame(rows):
    return pd.DataFrame([{"task": t, "k": k, "model": "rbf_svm", "cv_mean": a} for t, k, a in rows])


def test_smallest_passing_k():
    df = gate_frame([("a", 4, 0.58), ("a", 6, 0.61), ("a", 8, 0.65),
                     ("b", 4, 0.70), ("b", 6, 0.59), ("b", 8, 0.62)])
    assert headroom.smallest_passing_k(df, 0.60, ["a", "b"]) == 8
    assert headroom.smallest_passing_k(df, 0.60, ["a"]) == 6
    assert headroom.smallest_passing_k(df, 0.70, ["a", "b"]) is None
    assert headroom.smallest_passing_k(df, 0.60, ["a", "b", "c"]) is None   # task c has no results


def test_grid_edge_note(cfg):
    at_max = [{"C": 10.0, "gamma": 0.3}] * 2 + [{"C": 1.0, "gamma": 0.3}]
    note = headroom.grid_edge_note(cfg, "rbf_svm", at_max)
    assert "C at grid maximum 10.0 in 2/3" in note and "gamma at grid minimum 0.3 in 3/3" in note
    assert headroom.grid_edge_note(cfg, "logreg", [{"C": 0.1}, {"C": 1.0}]) == ""


def test_grid_edge_counts(cfg):
    params = [{"C": 10.0, "gamma": 0.3}, {"C": 1.0, "gamma": 1.0}, {"C": 1.0, "gamma": 0.3}]
    counts = headroom.grid_edge_counts(cfg, "rbf_svm", params)
    assert counts == {"C": {"min": 2, "max": 1, "folds": 3}, "gamma": {"min": 2, "max": 1, "folds": 3}}
    assert headroom.format_edge_counts(counts) == "C min 2/3 max 1/3; gamma min 2/3 max 1/3"
