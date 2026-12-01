"""Step 4: nonlinearity measures of each task and the predicted ordering (CLAUDE.md 3.7).

Everything here works on the compressed TRAINING split (StandardScaler -> PCA(k) [-> angles]),
the same features the VQC sees. Nothing here ever touches val/test.

Measures
  gap      tuned RBF-SVM CV accuracy minus tuned logistic-regression CV accuracy (our measure).
           Its value on the full training split is the nested-CV result of Step 3 (same pipelines,
           grids and folds), read from the Step 3 CSV, not recomputed. Its interval (option C, decided
           2026-10-29, config nonlinearity.gap_subsamples: false) is the range of the 5 paired outer-fold
           differences SVM - LR from Step 3; in the subsample stability of the ordering the gap is held
           at its full-split value. With gap_subsamples: true (option B) the gap is instead recomputed on
           every subsample with hyperparameters fixed to the Step 3 modal choice.
  pymfe    all Lorena et al. complexity measures (MFE(groups=["complexity"])), e.g. L3, N4, L2, N3, F1.

Note on the two feature variants: pymfe rescales internally (read from the pymfe 0.4.4 source:
the L measures standardize the data inside a LinearSVC pipeline; the distance-based measures
min-max scale every feature to [0, 1] and use the Gower distance; F1 is a per-feature Fisher ratio).
The 'pca_angle' features are a per-feature affine map of the 'pca' features, so pymfe should give
the same values on both. Exception: T3/T4 count PCA components of the unscaled data, so they may
differ (they are not used). scripts/04_complexity.py computes both variants on the full split and
prints the difference of the predictors and controls as a check; the subsamples are then computed
on the primary variant only.

Combination (pre-specified): rank the tasks per predictor (1 = least nonlinear, ties get the
average rank), average the ranks with equal weights -> combined score -> predicted ordering.
"""
from __future__ import annotations

import json
from collections import Counter

import numpy as np
import pandas as pd
from scipy.stats import kendalltau, rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC

from qnlp_c1.compress import variant_steps

FULL = -1   # sample id of the full training split; subsamples are 0 .. n_subsamples-1


# ----------------------------------------------------------------------------- data

def subsample_indices(y: np.ndarray, frac: float, seed: int) -> np.ndarray:
    """Sorted row indices of a stratified subsample WITHOUT replacement (same share of each class)."""
    y = np.asarray(y)
    assert 0.0 < frac < 1.0, f"frac must be in (0, 1), got {frac}"
    rng = np.random.default_rng(seed)
    picked = []
    for label in np.unique(y):
        rows = np.flatnonzero(y == label)
        n = int(round(frac * len(rows)))
        assert 2 <= n <= len(rows), f"class {label}: subsample of {n} from {len(rows)} rows"
        picked.append(rng.choice(rows, size=n, replace=False))
    return np.sort(np.concatenate(picked))


def compress_features(X: np.ndarray, cfg: dict, k: int, variant: str) -> np.ndarray:
    """Fit the compression on X itself and return X compressed (X is a training set here)."""
    Z = Pipeline(variant_steps(cfg, k, variant)).fit_transform(X)
    assert Z.shape == (len(X), k), f"compressed shape {Z.shape}, expected {(len(X), k)}"
    return Z


# ----------------------------------------------------------------------------- pymfe

def pymfe_measures(Z: np.ndarray, y: np.ndarray, random_state: int) -> dict:
    """{name: value} of every pymfe complexity measure (summaries mean and sd), NaN kept as NaN.

    Names follow pymfe: 'l3.mean', 'n4.mean', 'f1.mean', ... for measures with one value per class
    pair / instance / feature, and plain 'n1', 't2', 'lsc', ... for single-value measures.
    """
    from pymfe.mfe import MFE   # imported here so the rest of the module works without pymfe

    y = np.asarray(y)
    assert set(np.unique(y)) == {0, 1}, f"labels must be 0/1, got {np.unique(y)}"
    # Arguments checked against the pymfe 0.4.4 source (MFE.__init__, MFE.fit, MFE.extract).
    # transform_num=False: no discretized copy of the data (only non-complexity groups use it).
    mfe = MFE(groups=["complexity"], summary=["mean", "sd"], random_state=int(random_state),
              suppress_warnings=True)
    mfe.fit(np.asarray(Z, dtype=float), y, transform_num=False, suppress_warnings=True)
    names, values = mfe.extract(suppress_warnings=True)
    out = {}
    for name, value in zip(names, values):
        try:
            out[str(name)] = float(value)
        except (TypeError, ValueError):
            out[str(name)] = float("nan")
    if not out:
        raise RuntimeError("pymfe returned no complexity measures; paste the output to Claude")
    return out


def measure_key(measure: str, available) -> str:
    """The stored name of a Lorena measure: 'L3' -> 'l3.mean' (or 'l3' if it is a single value)."""
    base = measure.lower()
    for key in (f"{base}.mean", base):
        if key in available:
            return key
    raise KeyError(f"measure {measure!r} not found in the pymfe output; available: {sorted(available)}")


# ----------------------------------------------------------------------------- gap

def gap_values(lin_acc: float, nonlin_acc: float) -> dict:
    """Absolute gap and relative error reduction (err_lin - err_nonlin) / err_lin."""
    err_lin = 1.0 - lin_acc
    rel = (err_lin - (1.0 - nonlin_acc)) / err_lin if err_lin > 0 else float("nan")
    return {"lin_acc": float(lin_acc), "nonlin_acc": float(nonlin_acc),
            "gap_abs": float(nonlin_acc - lin_acc), "rel_err_reduction": float(rel)}


def gap_from_headroom(lr_row, svm_row) -> dict:
    """Gap on the full training split from the two Step 3 rows (same task, k, variant).

    Both models used the same outer folds (same seed), so the per-fold differences are paired;
    their SD is reported as an extra uncertainty of the gap.
    """
    values = gap_values(float(lr_row["cv_mean"]), float(svm_row["cv_mean"]))
    lr_folds = np.asarray(json.loads(lr_row["fold_accs"]), dtype=float)
    svm_folds = np.asarray(json.loads(svm_row["fold_accs"]), dtype=float)
    assert lr_folds.shape == svm_folds.shape, "Step 3 rows have different fold counts"
    diff = svm_folds - lr_folds
    values.update({"gap_fold_sd": float(np.std(diff, ddof=1)), "n_folds": int(diff.size),
                   "gap_abs_fold_min": float(diff.min()), "gap_abs_fold_max": float(diff.max()),
                   "lin_acc_fold_min": float(lr_folds.min()), "lin_acc_fold_max": float(lr_folds.max()),
                   "nonlin_acc_fold_min": float(svm_folds.min()), "nonlin_acc_fold_max": float(svm_folds.max())})
    return values


def modal_params(best_params: list[dict]) -> dict:
    """The hyperparameters chosen most often over the outer folds.

    Ties (pre-specified): the smallest C, then the smallest gamma, i.e. the simplest model.
    """
    assert best_params, "no chosen parameters"
    keys = sorted(best_params[0])
    counts = Counter(tuple(float(p[key]) for key in keys) for p in best_params)
    top = max(counts.values())
    best = min(combo for combo, n in counts.items() if n == top)   # tuples sort by C first, then gamma
    return dict(zip(keys, best))


def fixed_param_gap(X: np.ndarray, y: np.ndarray, cfg: dict, k: int, variant: str, lr_params: dict,
                    svm_params: dict, seed: int, n_jobs: int = 1) -> dict:
    """Plain cv_folds CV of LR and RBF-SVM with FIXED hyperparameters, on the same folds."""
    folds = StratifiedKFold(int(cfg["nonlinearity"]["cv_folds"]), shuffle=True, random_state=seed)
    models = {"logreg": LogisticRegression(max_iter=5000, C=float(lr_params["C"])),
              "rbf_svm": SVC(kernel="rbf", C=float(svm_params["C"]), gamma=float(svm_params["gamma"]),
                             cache_size=1000)}
    accs = {}
    for name, clf in models.items():
        pipe = Pipeline(variant_steps(cfg, k, variant) + [("clf", clf)])
        accs[name] = cross_validate(pipe, X, y, cv=folds, scoring="accuracy", n_jobs=n_jobs)["test_score"]
    values = gap_values(float(np.mean(accs["logreg"])), float(np.mean(accs["rbf_svm"])))
    values["gap_fold_sd"] = float(np.std(accs["rbf_svm"] - accs["logreg"], ddof=1))
    return values


# ----------------------------------------------------------------------------- ranking

def rank_tasks(values: dict) -> dict:
    """{task: rank}, 1 = smallest value (least nonlinear); ties get the average rank."""
    tasks = list(values)
    vals = np.array([values[t] for t in tasks], dtype=float)
    if np.isnan(vals).any():
        raise ValueError(f"cannot rank NaN values: {values}")
    return dict(zip(tasks, (float(r) for r in rankdata(vals, method="average"))))


def combine(values_by_measure: dict, predictors: list) -> pd.DataFrame:
    """Per-predictor values and ranks, and the combined score (mean rank).

    values_by_measure: {measure: {task: value}}. Rows = tasks, sorted from least to most nonlinear.
    """
    tasks = list(values_by_measure[predictors[0]])
    for m in predictors:
        assert set(values_by_measure[m]) == set(tasks), f"{m}: tasks {sorted(values_by_measure[m])} != {sorted(tasks)}"
    table = pd.DataFrame(index=tasks)
    for m in predictors:
        table[m] = pd.Series(values_by_measure[m])
        table[f"rank_{m}"] = pd.Series(rank_tasks(values_by_measure[m]))
    table["combined_score"] = table[[f"rank_{m}" for m in predictors]].mean(axis=1)
    return table.sort_values(["combined_score"], kind="stable")


def ordering_groups(table: pd.DataFrame) -> list[list[str]]:
    """Least to most nonlinear; tasks with equal combined scores share a group (a tie)."""
    groups: list[list[str]] = []
    last = None
    for task, score in table["combined_score"].items():
        if last is not None and np.isclose(score, last):
            groups[-1].append(task)
        else:
            groups.append([task])
        last = score
    return groups


def format_ordering(groups: list[list[str]], names: dict | None = None) -> str:
    names = names or {}
    return "  <  ".join(" = ".join(names.get(t, t) for t in g) for g in groups)


def kendall_tau(a: dict, b: dict) -> float:
    """Kendall tau-b between two {task: score} maps over their common tasks (NaN if undefined)."""
    common = [t for t in a if t in b]
    if len(common) < 2:
        return float("nan")
    tau = kendalltau([a[t] for t in common], [b[t] for t in common])[0]   # [0] works on old and new scipy
    return float(tau)



# ----------------------------------------------------------------------------- summary (Step 4 report + lock)

GAP_MEASURES = ("lin_acc", "nonlin_acc", "gap_abs", "rel_err_reduction", "gap_fold_sd")


class MeasureStore:
    """Lookup over the long Step 4 table (task, k, variant, sample, source, measure, value)."""

    def __init__(self, df: pd.DataFrame, primary: str, gap_subsamples: bool = False):
        self.primary = primary
        self.gap_subsamples = gap_subsamples   # False (option C): every gap lookup uses the full split
        self.index: dict = {}
        for (task, k, variant, sample, source), part in df.groupby(["task", "k", "variant", "sample", "source"]):
            self.index[(task, int(k), variant, int(sample), source)] = dict(zip(part["measure"], part["value"]))

    def has(self, task, k, variant, sample, source) -> bool:
        return (task, int(k), variant, int(sample), source) in self.index

    def value(self, task: str, k: int, variant: str, sample: int, measure: str) -> float:
        if measure in GAP_MEASURES:
            key = (task, int(k), variant, int(sample) if self.gap_subsamples else FULL, "gap")
            if key not in self.index:
                raise KeyError(f"no gap result for {key}; run scripts/04_complexity.py until it finishes")
            return float(self.index[key][measure])
        key = (task, int(k), variant, int(sample), "pymfe")
        if key not in self.index and variant != self.primary:
            # pymfe is invariant to the variant (module docstring); subsamples exist for the primary only
            key = (task, int(k), self.primary, int(sample), "pymfe")
        if key not in self.index:
            raise KeyError(f"no pymfe result for {key}; run scripts/04_complexity.py until it finishes")
        values = self.index[key]
        return float(values[measure_key(measure, values)])


def _fold_interval(store: MeasureStore, task: str, k: int, variant: str, m: str) -> dict:
    """Option C: the range over the Step 3 outer folds (gap_abs: paired differences SVM - LR)."""
    values = store.index[(task, int(k), variant, FULL, "gap")]
    has_range = f"{m}_fold_min" in values
    return {"full": float(values[m]), "mean": float(values[m]),
            "low": float(values[f"{m}_fold_min"]) if has_range else float("nan"),
            "high": float(values[f"{m}_fold_max"]) if has_range else float("nan"),
            "n": int(values["n_folds"]), "kind": "outer folds (min, max)"}


def _ordering_block(store: MeasureStore, tasks: list, k: int, variant: str, sample: int, predictors: list) -> dict:
    values = {m: {t: store.value(t, k, variant, sample, m) for t in tasks} for m in predictors}
    table = combine(values, predictors)
    return {"table": table, "groups": ordering_groups(table),
            "scores": table["combined_score"].to_dict()}


def summarize_predictions(cfg: dict, df: pd.DataFrame, task_sets: dict, predictors: list | None = None) -> dict:
    """Everything Step 4 reports and locks, computed from the Step 4 table.

    task_sets: {name: [tasks]} in report order, e.g. {"all_tasks": [...], "gate_passing_tasks": [...]}.
    predictors: the measures combined into the ordering (default: nonlinearity.predictors);
    ["gap_abs"] gives the gap-only ordering (secondary prediction, decided 2026-10-29).
    The main ordering uses the primary variant at compression.k on the full training split.
    """
    nl, comp = cfg["nonlinearity"], cfg["compression"]
    k, primary = int(comp["k"]), comp["primary_variant"]
    predictors, controls = list(predictors or nl["predictors"]), list(nl["controls"])
    other_ks = [int(x) for x in nl["stability_ks"] if int(x) != k]
    variants = list(comp["classical_variants"])
    n_sub = int(nl["n_subsamples"])
    lo_p, hi_p = nl["interval_percentiles"]
    gap_subsamples = bool(nl["gap_subsamples"])
    store = MeasureStore(df, primary, gap_subsamples)
    all_tasks = sorted({t for ts in task_sets.values() for t in ts}, key=lambda t: cfg["tasks"].index(t))

    # Intervals over the subsamples (primary variant at k; the gap measures for every variant).
    intervals = {}
    for variant in variants:
        measures = predictors + controls + [m for m in GAP_MEASURES if m not in predictors]
        if variant != primary:
            measures = list(GAP_MEASURES)
        for task in all_tasks:
            for m in measures:
                if m in GAP_MEASURES and not gap_subsamples:
                    intervals[(variant, task, m)] = _fold_interval(store, task, k, variant, m)
                    continue
                vals = np.array([store.value(task, k, variant, i, m) for i in range(n_sub)], dtype=float)
                ok = vals[~np.isnan(vals)]
                intervals[(variant, task, m)] = {
                    "full": store.value(task, k, variant, FULL, m),
                    "mean": float(ok.mean()) if ok.size else float("nan"),
                    "low": float(np.percentile(ok, lo_p)) if ok.size else float("nan"),
                    "high": float(np.percentile(ok, hi_p)) if ok.size else float("nan"),
                    "n": int(ok.size), "kind": "subsamples"}

    # Check of the claim that pymfe does not depend on the variant (full split at k):
    # the largest difference over the predictors and controls, and every pymfe value that differs.
    invariance = {}
    if len(variants) > 1:
        used = [m for m in predictors + controls if m not in GAP_MEASURES]
        for task in all_tasks:
            keys = [(task, k, v, FULL, "pymfe") for v in variants]
            if all(key in store.index for key in keys):
                a, b = (store.index[key] for key in keys)
                diff = {n: abs(a[n] - b[n]) for n in a if n in b and not (np.isnan(a[n]) or np.isnan(b[n]))}
                used_keys = [measure_key(m, a) for m in used]
                invariance[task] = {"used_max_abs_diff": float(max(diff[n] for n in used_keys)),
                                    "differing": sorted(n for n, d in diff.items() if d > 1e-6)}

    orderings = {}
    for name, tasks in task_sets.items():
        main = _ordering_block(store, tasks, k, primary, FULL, predictors)
        # Stability over the subsamples: the same combination on each subsample. Not defined when
        # every predictor is a gap measure and the gap is not resampled (option C).
        resampled = gap_subsamples or any(m not in GAP_MEASURES for m in predictors)
        sub_taus, same = [], 0
        for i in range(n_sub if resampled else 0):
            sub = _ordering_block(store, tasks, k, primary, i, predictors)
            sub_taus.append(kendall_tau(main["scores"], sub["scores"]))
            same += sub["groups"] == main["groups"]
        robust = {}
        for variant in variants:
            if variant == primary:
                continue
            block = _ordering_block(store, tasks, k, variant, FULL, predictors)
            robust[variant] = {**block, "tau_vs_main": kendall_tau(main["scores"], block["scores"])}
        other = {}
        for k2 in other_ks:
            block = _ordering_block(store, tasks, k2, primary, FULL, predictors)
            other[k2] = {**block, "tau_vs_main": kendall_tau(main["scores"], block["scores"])}
        taus = np.array(sub_taus, dtype=float)
        orderings[name] = {
            "tasks": list(tasks), "main": main, "robustness_variants": robust, "other_k": other,
            "subsample_stability": None if not resampled else {"n": n_sub, "same_ordering": int(same),
                                    "tau_median": float(np.nanmedian(taus)) if np.isfinite(taus).any() else float("nan"),
                                    "tau_min": float(np.nanmin(taus)) if np.isfinite(taus).any() else float("nan")}}
    return {"k": k, "primary": primary, "predictors": predictors, "controls": controls, "other_ks": other_ks,
            "intervals": intervals, "invariance": invariance, "orderings": orderings}
