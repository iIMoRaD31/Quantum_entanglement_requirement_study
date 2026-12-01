"""Step 4: subsamples, the gap on synthetic data, pymfe sanity, ranking and the summary (small and fast)."""
import copy
import json

import numpy as np
import pandas as pd
import pytest

import qnlp_c1.headroom as headroom
from qnlp_c1.complexity import (FULL, combine, compress_features, fixed_param_gap, gap_from_headroom, kendall_tau,
                                measure_key, modal_params, ordering_groups, pymfe_measures, rank_tasks,
                                subsample_indices, summarize_predictions)
from qnlp_c1.config import load_config


@pytest.fixture
def cfg():
    c = copy.deepcopy(load_config())
    c["headroom"]["cv_folds"] = 3
    c["nonlinearity"]["cv_folds"] = 3
    c["nonlinearity"]["lr_C"] = [0.1, 1.0]
    c["nonlinearity"]["svm_C"] = [1.0, 10.0]
    c["nonlinearity"]["svm_gamma"] = [0.3, 1.0]
    return c


def linear_data(n=300, d=4, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, d))
    return X, (X[:, 0] + 0.5 * X[:, 1] > 0).astype(int)


def xor_data(n=300, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.uniform(-1, 1, size=(n, 2))
    return X, ((X[:, 0] > 0) ^ (X[:, 1] > 0)).astype(int)


def nested_gap(X, y, cfg, k, variant="pca_angle"):
    rows = {}
    for model in headroom.MODELS:
        r = headroom.nested_cv_accuracy(X, y, cfg, model, k, variant=variant)
        rows[model] = {"cv_mean": r["cv_mean"], "fold_accs": json.dumps(r["fold_accs"])}
    return gap_from_headroom(rows["logreg"], rows["rbf_svm"])


def test_subsample_indices_stratified_without_replacement():
    y = np.array([0] * 100 + [1] * 100)
    idx = subsample_indices(y, 0.8, seed=3)
    assert len(idx) == len(np.unique(idx)) == 160
    assert np.bincount(y[idx]).tolist() == [80, 80]
    assert np.array_equal(idx, subsample_indices(y, 0.8, seed=3))       # deterministic
    assert not np.array_equal(idx, subsample_indices(y, 0.8, seed=4))   # seeds differ


def test_gap_xor_large_linear_about_zero(cfg):
    X, y = xor_data()
    xor = nested_gap(X, y, cfg, k=2)
    X, y = linear_data()
    lin = nested_gap(X, y, cfg, k=4)
    assert xor["gap_abs"] > 0.25, xor
    assert abs(lin["gap_abs"]) < 0.05, lin
    assert xor["rel_err_reduction"] > 0.5 and xor["gap_fold_sd"] >= 0.0


def test_fixed_param_gap_xor(cfg):
    X, y = xor_data()
    g = fixed_param_gap(X, y, cfg, 2, "pca_angle", {"C": 1.0}, {"C": 10.0, "gamma": 1.0}, seed=0)
    assert g["gap_abs"] > 0.25 and set(g) >= {"lin_acc", "nonlin_acc", "gap_abs", "rel_err_reduction"}


def test_modal_params_and_ties():
    assert modal_params([{"C": 1.0}, {"C": 10.0}, {"C": 10.0}]) == {"C": 10.0}
    tie = [{"C": 100.0, "gamma": 0.01}, {"C": 1.0, "gamma": 0.1}, {"C": 100.0, "gamma": 0.01},
           {"C": 1.0, "gamma": 0.1}, {"C": 10.0, "gamma": 0.03}]
    assert modal_params(tie) == {"C": 1.0, "gamma": 0.1}   # tie -> smallest C
    assert modal_params([{"C": 1.0, "gamma": 0.3}, {"C": 1.0, "gamma": 0.1}]) == {"C": 1.0, "gamma": 0.1}


def test_ranks_with_ties_and_combination():
    assert rank_tasks({"a": 0.1, "b": 0.3, "c": 0.3}) == {"a": 1.0, "b": 2.5, "c": 2.5}
    with pytest.raises(ValueError):
        rank_tasks({"a": np.nan, "b": 1.0})
    values = {"gap_abs": {"a": 0.0, "b": 0.02, "c": 0.01},
              "L3": {"a": 0.1, "b": 0.3, "c": 0.2},
              "N4": {"a": 0.3, "b": 0.2, "c": 0.1}}
    t = combine(values, ["gap_abs", "L3", "N4"])
    # ranks: a (1,1,3) -> 5/3; b (3,3,2) -> 8/3; c (2,2,1) -> 5/3
    assert t.loc["b", "combined_score"] == pytest.approx(8 / 3)
    assert ordering_groups(t) == [["a", "c"], ["b"]]


def test_kendall_tau():
    assert kendall_tau({"a": 1, "b": 2, "c": 3}, {"a": 1, "b": 2, "c": 3}) == pytest.approx(1.0)
    assert kendall_tau({"a": 1, "b": 2, "c": 3}, {"a": 3, "b": 2, "c": 1}) == pytest.approx(-1.0)


def test_measure_key():
    assert measure_key("L3", {"l3.mean": 0.1, "l3.sd": np.nan}) == "l3.mean"
    assert measure_key("N1", {"n1": 0.2}) == "n1"
    with pytest.raises(KeyError, match="available"):
        measure_key("N4", {"n1": 0.2})


def test_pymfe_xor_more_nonlinear_and_variant_invariant(cfg):
    X, y = xor_data(n=200)
    xor = pymfe_measures(compress_features(X, cfg, 2, "pca_angle"), y, random_state=0)
    X2, y2 = linear_data(n=200, d=2)
    lin = pymfe_measures(compress_features(X2, cfg, 2, "pca_angle"), y2, random_state=0)
    assert xor[measure_key("L3", xor)] > lin[measure_key("L3", lin)] + 0.1, (xor, lin)
    # N4 of 2-d linear data is not near 0 in pymfe (0.21 at n=200 in the first run), so only the direction is tested.
    assert xor[measure_key("N4", xor)] > lin[measure_key("N4", lin)], (xor, lin)
    plain = pymfe_measures(compress_features(X, cfg, 2, "pca"), y, random_state=0)
    for m in ("L3", "N4", "L2", "N3", "F1"):
        key = measure_key(m, xor)
        assert xor[key] == pytest.approx(plain[key], abs=1e-6), (m, xor[key], plain[key])


def fake_table(cfg, tasks, n_sub):
    """Synthetic Step 4 table: task i is more nonlinear than task i-1 in every predictor."""
    k, other = cfg["compression"]["k"], [x for x in cfg["nonlinearity"]["stability_ks"] if x != cfg["compression"]["k"]]
    rows = []
    rng = np.random.default_rng(0)
    for i, task in enumerate(tasks):
        for kk in [k] + other:
            for variant in cfg["compression"]["classical_variants"]:
                for sample in [FULL] + (list(range(n_sub)) if kk == k else []):
                    noise = 0.0 if sample == FULL else rng.normal(0, 0.001)
                    gap = {"lin_acc": 0.8, "nonlin_acc": 0.8 + 0.01 * i + noise, "gap_abs": 0.01 * i + noise,
                           "rel_err_reduction": 0.05 * i, "gap_fold_sd": 0.01, "n_folds": 5,
                           "gap_abs_fold_min": 0.01 * i - 0.005, "gap_abs_fold_max": 0.01 * i + 0.005,
                           "lin_acc_fold_min": 0.79, "lin_acc_fold_max": 0.81,
                           "nonlin_acc_fold_min": 0.79 + 0.01 * i, "nonlin_acc_fold_max": 0.81 + 0.01 * i}
                    rows += [dict(task=task, k=kk, variant=variant, sample=sample, source="gap", measure=m, value=v)
                             for m, v in gap.items()]
                    mfe = {"l3.mean": 0.1 * i + noise, "n4.mean": 0.1 * i, "l2.mean": 0.2, "n3.mean": 0.3,
                           "f1.mean": 0.5, "t3": 0.001 * (variant == "pca")}
                    rows += [dict(task=task, k=kk, variant=variant, sample=sample, source="pymfe", measure=m, value=v)
                             for m, v in mfe.items()]
    return pd.DataFrame(rows)


@pytest.mark.parametrize("gap_subsamples", [False, True])
def test_summarize_predictions_on_synthetic_table(cfg, gap_subsamples):
    cfg["nonlinearity"]["n_subsamples"] = 5
    cfg["nonlinearity"]["gap_subsamples"] = gap_subsamples
    tasks = ["sst2", "enron_spam", "ag_business_scitech", "liar"]
    df = fake_table(cfg, tasks, 5)
    s = summarize_predictions(cfg, df, {"all_tasks": tasks, "gate_passing_tasks": tasks[:3]})
    main = s["orderings"]["all_tasks"]
    assert main["main"]["groups"] == [[t] for t in tasks]
    assert main["subsample_stability"]["same_ordering"] == 5
    assert all(r["tau_vs_main"] == pytest.approx(1.0) for r in main["other_k"].values())
    assert s["orderings"]["gate_passing_tasks"]["main"]["groups"] == [[t] for t in tasks[:3]]
    inv = s["invariance"]["sst2"]
    assert inv["used_max_abs_diff"] == 0.0 and inv["differing"] == ["t3"]   # t3 differs by design here
    iv = s["intervals"][(cfg["compression"]["primary_variant"], "ag_business_scitech", "gap_abs")]
    assert iv["full"] == pytest.approx(0.02) and iv["n"] == 5 and iv["low"] <= iv["mean"] <= iv["high"]
    if not gap_subsamples:   # option C: the range over the outer folds
        assert (iv["low"], iv["high"]) == (pytest.approx(0.015), pytest.approx(0.025))
        assert iv["kind"].startswith("outer folds")
