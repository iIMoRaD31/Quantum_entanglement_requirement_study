"""Step 3: classical headroom on the compressed features (CLAUDE.md Section 7, Step 3).

For each task, candidate k and feature variant ('pca' or 'pca_angle', see compress.py):
nested cross-validation on the TRAINING split only.
  outer loop: cv_folds stratified folds -> the reported accuracy (mean and SD over folds)
  inner loop: GridSearchCV inside each outer training fold -> picks C (and gamma)
Scaler and PCA sit inside the pipeline, so every fit (inner and outer) re-fits them on that
fold's training part only: no fold's held-out rows ever shape the compression (Rule 1).

The grids are the Step 4 grids (config `nonlinearity`), so the "tuned RBF-SVM" here is the same
model as the nonlinear model of the gap measure. Step 4 reuses nested_cv_accuracy.

Gate: a task passes at k if the RBF-SVM mean CV accuracy >= headroom.min_rbf_svm_acc.
The decision rules for k and for LIAR are pre-registered in CLAUDE.md (Step 3) and applied by
the user; the code only reports pass/fail. smallest_passing_k is kept as a tested helper.
"""
from __future__ import annotations

import json
import tempfile
import time

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC

from qnlp_c1.compress import variant_steps

MODELS = ("logreg", "rbf_svm")


def param_grid(cfg: dict, model: str) -> dict:
    nl = cfg["nonlinearity"]
    if model == "logreg":
        return {"clf__C": list(nl["lr_C"])}
    if model == "rbf_svm":
        return {"clf__C": list(nl["svm_C"]), "clf__gamma": list(nl["svm_gamma"])}
    raise ValueError(f"model must be one of {MODELS}, got {model!r}")


def make_search(cfg: dict, model: str, k: int, seed: int, n_jobs: int = 1, memory=None,
                variant: str = "pca") -> GridSearchCV:
    """Pipeline(scale -> PCA(k) [-> angle min-max] -> classifier) wrapped in an inner-CV grid search."""
    if model == "logreg":
        clf = LogisticRegression(max_iter=5000)
    elif model == "rbf_svm":
        # NOTE: in the 'pca' variant the features are not whitened (component variances differ), so
        # a given gamma means a different kernel width at different k; in 'pca_angle' every feature
        # spans [0, pi]. The grid is the same for all tasks (CLAUDE.md 3.7); grid_edge_counts()
        # reports how often the chosen value sits at the edge of the grid.
        clf = SVC(kernel="rbf", cache_size=1000)   # larger kernel cache (MB): faster at 6000 rows, same result
    else:
        raise ValueError(f"model must be one of {MODELS}, got {model!r}")
    # memory: caches the fitted scaler + PCA (+ angle scaling), so the grid does not refit them per C/gamma.
    pipe = Pipeline(variant_steps(cfg, k, variant) + [("clf", clf)], memory=memory)
    inner = StratifiedKFold(int(cfg["headroom"]["cv_folds"]), shuffle=True, random_state=seed + 1)
    return GridSearchCV(pipe, param_grid(cfg, model), cv=inner, scoring="accuracy", n_jobs=n_jobs, refit=True)


def nested_cv_accuracy(X: np.ndarray, y: np.ndarray, cfg: dict, model: str, k: int,
                       seed: int = 0, n_jobs: int = 1, variant: str = "pca") -> dict:
    """Outer-fold accuracies of the tuned model, plus the parameters chosen in each outer fold."""
    X = np.asarray(X)
    y = np.asarray(y)
    assert X.ndim == 2 and len(X) == len(y), f"X {X.shape}, y {y.shape}"
    assert set(np.unique(y)) == {0, 1}, f"labels must be 0/1, got {np.unique(y)}"
    assert k <= X.shape[1], f"k = {k} > {X.shape[1]} features"
    outer = StratifiedKFold(int(cfg["headroom"]["cv_folds"]), shuffle=True, random_state=seed)
    start = time.perf_counter()
    with tempfile.TemporaryDirectory() as cache_dir:
        search = make_search(cfg, model, k, seed, n_jobs=n_jobs, memory=cache_dir, variant=variant)
        res = cross_validate(search, X, y, cv=outer, scoring="accuracy", return_estimator=True)
    accs = [float(a) for a in res["test_score"]]
    params = [{name.removeprefix("clf__"): float(v) for name, v in est.best_params_.items()}
              for est in res["estimator"]]
    return {"cv_mean": float(np.mean(accs)), "cv_sd": float(np.std(accs, ddof=1)) if len(accs) > 1 else 0.0,
            "fold_accs": accs, "best_params": params, "fit_seconds": time.perf_counter() - start}


def grid_edge_counts(cfg: dict, model: str, best_params: list[dict]) -> dict:
    """{param: {"min": folds at the grid minimum, "max": folds at the grid maximum, "folds": n}}."""
    out = {}
    for full_name, values in param_grid(cfg, model).items():
        name = full_name.removeprefix("clf__")
        out[name] = {"min": sum(p[name] == min(values) for p in best_params),
                     "max": sum(p[name] == max(values) for p in best_params), "folds": len(best_params)}
    return out


def format_edge_counts(counts: dict) -> str:
    """'C min 0/5 max 1/5; gamma min 3/5 max 0/5'."""
    return "; ".join(f"{name} min {c['min']}/{c['folds']} max {c['max']}/{c['folds']}" for name, c in counts.items())


def grid_edge_note(cfg: dict, model: str, best_params: list[dict]) -> str:
    """'' or a note when a chosen parameter is at the min/max of its grid in most outer folds."""
    notes = []
    for full_name, values in param_grid(cfg, model).items():
        name = full_name.removeprefix("clf__")
        lo, hi = min(values), max(values)
        n_lo = sum(p[name] == lo for p in best_params)
        n_hi = sum(p[name] == hi for p in best_params)
        if 2 * n_lo > len(best_params):
            notes.append(f"{name} at grid minimum {lo} in {n_lo}/{len(best_params)} folds")
        if 2 * n_hi > len(best_params):
            notes.append(f"{name} at grid maximum {hi} in {n_hi}/{len(best_params)} folds")
    return "; ".join(notes)


def signature(cfg: dict, task: str, train_per_class: int, pool_sha256: str) -> str:
    """Everything a stored headroom row depends on; a row with another signature is stale."""
    sig = {"task": task, "pool_sha256": pool_sha256, "embedder": cfg["embedder"]["name"],
           "train_per_class": int(train_per_class), "cv_folds": int(cfg["headroom"]["cv_folds"]),
           "cv_seed": int(cfg["headroom"]["cv_seed"]), "method": cfg["compression"]["method"],
           "angle_range": [float(v) for v in cfg["compression"]["scale_to"]],
           "grids": {m: param_grid(cfg, m) for m in MODELS}}
    return json.dumps(sig, sort_keys=True)


def gate_table(df: pd.DataFrame, threshold: float) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(task x k RBF-SVM mean CV accuracy, task x k pass flags). Pass rows of ONE feature variant."""
    if "variant" in df and df["variant"].nunique() > 1:
        raise ValueError(f"gate_table needs one feature variant, got {sorted(df['variant'].unique())}")
    svm = df[df["model"] == "rbf_svm"]
    out = svm.pivot(index="task", columns="k", values="cv_mean").sort_index(axis=1)
    return out, out >= threshold


def smallest_passing_k(df: pd.DataFrame, threshold: float, tasks: list[str]):
    """Smallest k at which every task in `tasks` passes the gate; None if no k does.

    A k counts only if all tasks have a result at that k.
    """
    acc, _ = gate_table(df, threshold)
    missing = [t for t in tasks if t not in acc.index]
    if missing:
        return None
    acc = acc.loc[tasks]
    for k in sorted(acc.columns):
        col = acc[k]
        if col.notna().all() and (col >= threshold).all():
            return int(k)
    return None
