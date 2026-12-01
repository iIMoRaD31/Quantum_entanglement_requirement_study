#!/usr/bin/env python
"""Step 4: nonlinearity measures and the DRAFT predicted ordering (CLAUDE.md 3.7, Step 4).

Training split only, at compression.k (main) and the other k in nonlinearity.stability_ks:
  gap    full training split: read from the Step 3 CSV (nested CV, nothing recomputed). Interval:
         nonlinearity.gap_subsamples false (option C, the default) = the range of the 5 paired Step 3
         outer-fold differences; true (option B) = plain CV on the 30 subsamples with the Step 3 modal
         hyperparameters, for every feature variant.
  pymfe  all complexity measures: full split at k for every variant (an invariance check), full
         split at the other k for the primary variant, and the 30 subsamples (primary variant).
Then: the per-task table of all measures (full value, subsample mean and percentile interval),
the predictor ranks, the combined score and the predicted ordering for both task sets (all tasks;
tasks that pass the Step 3 gate), the subsample stability, the 'pca' robustness ordering and the
ordering at the other k with Kendall tau.

Nothing is locked here. After Checkpoint 2, scripts/04b_lock_prediction.py writes the lock file.

Resumable: every finished unit is saved at once to results/tables/04_complexity_train{N}.csv;
a rerun skips it. Rows made from another pool or other settings are dropped and redone.

Run from the project root:
    python -u scripts/04_complexity.py 2>&1 | tee results/logs/04_complexity.log
Options:
    --estimate          time one gap and one pymfe subsample (kept), print a runtime projection, stop
    --skip-subsamples   only the full-split units (quick first look; the report needs the subsamples)
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from importlib.metadata import version

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from qnlp_c1.complexity import (FULL, compress_features, fixed_param_gap, format_ordering,
                                gap_from_headroom, modal_params, pymfe_measures, subsample_indices,
                                summarize_predictions)
from qnlp_c1.config import display_name, load_config
from qnlp_c1.data import split_sizes
from qnlp_c1.embed import load_embeddings, load_split, output_paths
from qnlp_c1.headroom import signature as step3_signature
from qnlp_c1.utils import resolve_path

KEY = ["task", "k", "variant", "sample", "source"]


def banner(title: str) -> None:
    print("\n" + "=" * 78 + f"\n{title}\n" + "=" * 78, flush=True)


def save(df: pd.DataFrame, path) -> None:
    tmp = path.with_name(path.name + ".tmp")
    df.to_csv(tmp, index=False)
    os.replace(tmp, path)


def step4_signature(cfg: dict, step3_sig: str) -> str:
    nl = cfg["nonlinearity"]
    # n_subsamples is left out on purpose: subsample i depends only on (subsample_seed + i, frac),
    # so more subsamples only add units.
    return json.dumps({"step3": step3_sig, "subsample_frac": nl["subsample_frac"],
                       "subsample_seed": nl["subsample_seed"], "mfe_seed": nl["mfe_seed"],
                       "cv_folds": nl["cv_folds"], "pymfe": version("pymfe")}, sort_keys=True)


def rows_for(task, k, variant, sample, source, values: dict, sig: str) -> pd.DataFrame:
    return pd.DataFrame([{"task": task, "k": int(k), "variant": variant, "sample": int(sample), "source": source,
                          "measure": m, "value": float(v), "signature": sig} for m, v in values.items()])


class Store:
    """The resumable long table on disk."""

    def __init__(self, path, signatures: dict):
        self.path = path
        df = pd.read_csv(path) if path.exists() else pd.DataFrame(columns=KEY + ["measure", "value", "signature"])
        if not df.empty:
            keep = df["signature"] == df["task"].map(signatures)
            if (~keep).any():
                print(f"  dropping saved rows made from another pool or other settings: "
                      f"tasks {sorted(df.loc[~keep, 'task'].unique())}")
            df = df[keep].reset_index(drop=True)
        self.df = df
        self.done = set(map(tuple, df[KEY].drop_duplicates().itertuples(index=False, name=None)))

    def has(self, *key) -> bool:
        task, k, variant, sample, source = key
        return (task, int(k), variant, int(sample), source) in self.done

    def add(self, new: pd.DataFrame) -> None:
        keys = set(map(tuple, new[KEY].drop_duplicates().itertuples(index=False, name=None)))
        if not self.df.empty:
            old_keys = list(self.df[KEY].itertuples(index=False, name=None))
            self.df = self.df[[key not in keys for key in old_keys]]
        self.df = pd.concat([self.df, new], ignore_index=True) if not self.df.empty else new
        self.done |= keys
        save(self.df, self.path)


def step3_pair(step3: pd.DataFrame, task: str, k: int, variant: str):
    rows = step3[(step3["task"] == task) & (step3["k"] == k) & (step3["variant"] == variant)].set_index("model")
    missing = {"logreg", "rbf_svm"} - set(rows.index)
    if missing:
        raise RuntimeError(f"Step 3 has no {sorted(missing)} result for {task}, k={k}, variant {variant} at these "
                           "settings: rerun scripts/03_headroom.py first")
    return rows.loc["logreg"], rows.loc["rbf_svm"]


def pymfe_unit(X, y, cfg, k, variant, sample) -> tuple[int, dict, float]:
    """One pymfe run: compression fitted on the (sub)sample itself, then all complexity measures."""
    nl = cfg["nonlinearity"]
    start = time.perf_counter()
    if sample != FULL:
        idx = subsample_indices(y, float(nl["subsample_frac"]), int(nl["subsample_seed"]) + sample)
        X, y = X[idx], y[idx]
    Z = compress_features(X, cfg, k, variant)
    seed = int(nl["mfe_seed"]) + (0 if sample == FULL else sample)
    return sample, pymfe_measures(Z, y, random_state=seed), time.perf_counter() - start


def fixed_params(step3: pd.DataFrame, task: str, k: int, variant: str) -> tuple[dict, dict]:
    lr, svm = step3_pair(step3, task, k, variant)
    return modal_params(json.loads(lr["best_params"])), modal_params(json.loads(svm["best_params"]))


def gap_unit(X, y, cfg, k, variant, lr_p, svm_p, i, n_jobs) -> dict:
    """Gap on subsample i with fixed hyperparameters (option B)."""
    nl = cfg["nonlinearity"]
    idx = subsample_indices(y, float(nl["subsample_frac"]), int(nl["subsample_seed"]) + i)
    values = fixed_param_gap(X[idx], y[idx], cfg, k, variant, lr_p, svm_p,
                             seed=int(cfg["headroom"]["cv_seed"]) + i, n_jobs=n_jobs)
    values.update({"fixed_lr_C": lr_p["C"], "fixed_svm_C": svm_p["C"], "fixed_svm_gamma": svm_p["gamma"]})
    return values


def estimate(cfg, store, step3, data, tasks, ks, variants, primary, signatures, n_jobs_cv) -> int:
    """Time one gap subsample and one pymfe subsample (both saved, so nothing is wasted) and project."""
    nl = cfg["nonlinearity"]
    k, n_sub, n_jobs_mfe = int(cfg["compression"]["k"]), int(nl["n_subsamples"]), int(nl["pymfe_n_jobs"])
    # The task whose RBF-SVM took longest in Step 3 (primary, k): the gap estimate is then on the slow side.
    svm_rows = step3[(step3.k == k) & (step3.variant == primary) & (step3.model == "rbf_svm")]
    task = svm_rows.sort_values("fit_seconds")["task"].iloc[-1]
    X, y = data[task]
    banner(f"Runtime estimate: one gap subsample and one pymfe subsample of {display_name(cfg, task)}")

    lr_p, svm_p = fixed_params(step3, task, k, primary)
    start = time.perf_counter()
    store.add(rows_for(task, k, primary, 0, "gap", gap_unit(X, y, cfg, k, primary, lr_p, svm_p, 0, n_jobs_cv),
                       signatures[task]))
    t_gap = time.perf_counter() - start
    print(f"  one gap subsample (SVM C={svm_p['C']:g}, gamma={svm_p['gamma']:g}): {t_gap:.1f}s", flush=True)
    _, values, t_mfe = pymfe_unit(X, y, cfg, k, primary, 0)
    store.add(rows_for(task, k, primary, 0, "pymfe", values, signatures[task]))
    print(f"  one pymfe subsample ({int(round(nl['subsample_frac'] * len(y)))} rows): {t_mfe:.1f}s", flush=True)

    n_gap = sum(not store.has(t, k, v, i, "gap") for t in tasks for v in variants for i in range(n_sub)) \
        if nl["gap_subsamples"] else 0
    n_full = sum(not store.has(t, kk, v, FULL, "pymfe") for t in tasks for kk in ks
                 for v in (variants if kk == k else [primary]))
    n_mfe = sum(not store.has(t, k, primary, i, "pymfe") for t in tasks for i in range(n_sub))
    # Assumption: pymfe time grows with the square of the rows (pairwise distance matrices), so a full
    # split costs about 1 / frac^2 of a subsample. Rough: other tasks and settings can be faster or slower.
    t_full = t_mfe / float(nl["subsample_frac"]) ** 2
    parts = {"2. gap subsamples (option B)": n_gap * t_gap,
             "3. pymfe, full split": n_full * t_full,
             f"4. pymfe subsamples ({n_jobs_mfe} in parallel)": n_mfe * t_mfe / n_jobs_mfe}
    print("\n  ROUGH projection of the remaining work:")
    for name, sec in parts.items():
        print(f"    {name:40s} ~{sec / 60:6.1f} min")
    print(f"    {'total':40s} ~{sum(parts.values()) / 60:6.1f} min")
    print(f"  Option C (no gap subsamples) would save ~{parts['2. gap subsamples (option B)'] / 60:.1f} min of this.")
    print("  Nothing else was computed; rerun without --estimate to do the rest (the two timed runs are kept).")
    return 0


def main(argv=None) -> int:
    cfg = load_config()
    parser = argparse.ArgumentParser(description="Step 4: nonlinearity measures (resumable).")
    parser.add_argument("--skip-subsamples", action="store_true")
    parser.add_argument("--estimate", action="store_true",
                        help="time one gap and one pymfe subsample, print a projection, stop")
    args = parser.parse_args(argv)

    nl, comp = cfg["nonlinearity"], cfg["compression"]
    tasks = list(cfg["tasks"])
    sizes = split_sizes(cfg)
    n_train = sizes["train"]
    k = int(comp["k"])
    ks = [k] + [int(x) for x in nl["stability_ks"] if int(x) != k]
    variants, primary = list(comp["classical_variants"]), comp["primary_variant"]
    n_sub, n_jobs_mfe = int(nl["n_subsamples"]), int(nl["pymfe_n_jobs"])
    n_jobs_cv = int(cfg["headroom"]["n_jobs"])
    threshold = float(cfg["headroom"]["min_rbf_svm_acc"])
    tables = resolve_path(cfg["paths"]["results"]) / "tables"
    tables.mkdir(parents=True, exist_ok=True)
    store_path = tables / f"04_complexity_train{n_train}.csv"
    step3_path = tables / f"03_headroom_train{n_train}.csv"

    banner("Settings")
    print(f"  k = {k} (main), other k for the stability check: {ks[1:]}; train split {n_train} per class")
    print(f"  variants: {variants} (primary: {primary}); predictors {nl['predictors']}; controls {nl['controls']}")
    print(f"  subsamples: {n_sub} x {nl['subsample_frac']:.0%} stratified, without replacement, seeds "
          f"{nl['subsample_seed']}..{nl['subsample_seed'] + n_sub - 1}; pymfe {version('pymfe')}, {n_jobs_mfe} in parallel")
    print(f"  results: {store_path}")

    if not step3_path.exists():
        print(f"  {step3_path} not found: run Step 3 (scripts/03_headroom.py) first")
        return 1
    signatures, step3_sigs = {}, {}
    for task in tasks:
        pool_sha = json.loads(output_paths(cfg, task)["summary"].read_text())["pool_sha256"]
        step3_sigs[task] = step3_signature(cfg, task, n_train, pool_sha)
        signatures[task] = step4_signature(cfg, step3_sigs[task])
    step3 = pd.read_csv(step3_path)
    step3 = step3[step3["signature"] == step3["task"].map(step3_sigs)]
    store = Store(store_path, signatures)

    data = {}
    for task in tasks:
        data[task] = load_split(cfg, task, "train", sizes, cached=load_embeddings(cfg, task))
        X, y = data[task]
        assert X.shape[0] == 2 * n_train and np.bincount(y).tolist() == [n_train, n_train], (task, X.shape)

    # ---- 1. gap on the full split, from Step 3 (no fitting) -----------------------------------
    banner("1. Gap on the full training split (from Step 3, nested CV)")
    gate = {}
    for task in tasks:
        for kk in ks:
            for variant in variants:
                lr, svm = step3_pair(step3, task, kk, variant)
                values = gap_from_headroom(lr, svm)
                store.add(rows_for(task, kk, variant, FULL, "gap", values, signatures[task]))
                if kk == k:
                    print(f"  {display_name(cfg, task):42s} k={kk} {variant:9s} LR {values['lin_acc']:.4f}  "
                          f"SVM {values['nonlin_acc']:.4f}  gap {values['gap_abs']:+.4f} "
                          f"(paired fold SD {values['gap_fold_sd']:.4f})  rel. error reduction "
                          f"{values['rel_err_reduction']:+.3f}")
                if kk == k and variant == primary:
                    gate[task] = float(svm["cv_mean"])

    if args.estimate:
        return estimate(cfg, store, step3, data, tasks, ks, variants, primary, signatures, n_jobs_cv)

    # ---- 2. gap on the subsamples, fixed hyperparameters (option B) ---------------------------
    if not nl["gap_subsamples"]:
        banner("2. Gap on the subsamples: skipped (option C; interval = range over the Step 3 outer folds)")
    elif not args.skip_subsamples:
        banner("2. Gap on the subsamples (hyperparameters fixed to the Step 3 modal choice)")
        for task in tasks:
            X, y = data[task]
            for variant in variants:
                lr_p, svm_p = fixed_params(step3, task, k, variant)
                todo = [i for i in range(n_sub) if not store.has(task, k, variant, i, "gap")]
                print(f"  {display_name(cfg, task):42s} {variant:9s} LR C={lr_p['C']:g}; SVM C={svm_p['C']:g}, "
                      f"gamma={svm_p['gamma']:g}; {n_sub - len(todo)} saved, {len(todo)} to do", flush=True)
                start = time.perf_counter()
                for i in todo:
                    values = gap_unit(X, y, cfg, k, variant, lr_p, svm_p, i, n_jobs_cv)
                    store.add(rows_for(task, k, variant, i, "gap", values, signatures[task]))
                if todo:
                    print(f"      done in {time.perf_counter() - start:.0f}s", flush=True)

    # ---- 3. pymfe on the full split ---------------------------------------------------------
    banner("3. pymfe complexity measures on the full training split")
    full_units = [(task, kk, v) for task in tasks for kk in ks for v in (variants if kk == k else [primary])]
    for task, kk, variant in full_units:
        if store.has(task, kk, variant, FULL, "pymfe"):
            print(f"  {task} k={kk} {variant}: saved, skipped")
            continue
        X, y = data[task]
        _, values, seconds = pymfe_unit(X, y, cfg, kk, variant, FULL)
        n_nan = sum(np.isnan(v) for v in values.values())
        print(f"  {display_name(cfg, task):42s} k={kk} {variant:9s} {len(values)} values ({n_nan} NaN) "
              f"in {seconds:.0f}s", flush=True)
        store.add(rows_for(task, kk, variant, FULL, "pymfe", values, signatures[task]))

    # ---- 4. pymfe on the subsamples (primary variant) --------------------------------------
    if not args.skip_subsamples:
        banner(f"4. pymfe on the {n_sub} subsamples, variant {primary}, k={k} ({n_jobs_mfe} in parallel)")
        for task in tasks:
            X, y = data[task]
            todo = [i for i in range(n_sub) if not store.has(task, k, primary, i, "pymfe")]
            print(f"  {display_name(cfg, task)}: {n_sub - len(todo)} saved, {len(todo)} to do", flush=True)
            for b in range(0, len(todo), n_jobs_mfe):
                batch = todo[b:b + n_jobs_mfe]
                start = time.perf_counter()
                results = Parallel(n_jobs=len(batch))(delayed(pymfe_unit)(X, y, cfg, k, primary, i) for i in batch)
                for i, values, _ in results:
                    store.add(rows_for(task, k, primary, i, "pymfe", values, signatures[task]))
                left = sum(not store.has(t, k, primary, i, "pymfe") for t in tasks for i in range(n_sub))
                per_batch = time.perf_counter() - start
                print(f"    subsamples {batch} done in {per_batch:.0f}s; {left} subsample runs left in all tasks "
                      f"(about {left / max(1, len(batch)) * per_batch / 3600:.1f} h at this pace)", flush=True)

    if args.skip_subsamples:
        print("\n  --skip-subsamples: the report needs the subsamples; rerun without it.")
        return 0
    report(cfg, store.df, tasks, gate, threshold, n_train, tables)
    return 0


def report(cfg, df, tasks, gate, threshold, n_train, tables) -> None:
    nl = cfg["nonlinearity"]
    k, primary = int(cfg["compression"]["k"]), cfg["compression"]["primary_variant"]
    passing = [t for t in tasks if gate[t] >= threshold]
    task_sets = {"all_tasks": tasks, "gate_passing_tasks": passing}
    s = summarize_predictions(cfg, df, task_sets)
    names = {t: display_name(cfg, t) for t in tasks}
    lo_p, hi_p = nl["interval_percentiles"]

    banner(f"5. Measures per task (k={k}, variant {primary}): full split value, subsample mean "
           f"[{lo_p:g}th, {hi_p:g}th percentile]")
    for task in tasks:
        flag = "" if task in passing else f"   << below the headroom gate (RBF-SVM {gate[task]:.4f} < {threshold})"
        print(f"  {names[task]}{flag}")
        for group, measures in (("predictor", nl["predictors"]), ("control", nl["controls"]),
                                ("gap detail", ["lin_acc", "nonlin_acc", "rel_err_reduction", "gap_fold_sd"])):
            for m in measures:
                iv = s["intervals"][(primary, task, m)]
                if iv["kind"] == "subsamples":
                    spread = f"subsamples {iv['mean']:+.4f} [{iv['low']:+.4f}, {iv['high']:+.4f}]  (n={iv['n']})"
                else:
                    spread = f"Step 3 outer folds [{iv['low']:+.4f}, {iv['high']:+.4f}]  (min, max of {iv['n']})"
                print(f"    {group:10s} {m:18s} {iv['full']:+.4f}   {spread}")
    print("\n  Higher = more nonlinear for every predictor. A gap near zero can mean 'easy and linear' or\n"
          "  'hopeless'; read it next to lin_acc. L3 and N4 both use interpolated points, so the combined\n"
          "  score counts interpolation nonlinearity twice (CLAUDE.md 3.7).")

    print(f"\n  pymfe invariance check, full split, k={k}: max |pca - pca_angle| over the predictors and controls\n"
          "  (expected ~0), and every pymfe value that differs by more than 1e-6 (T3/T4 may: unscaled PCA):")
    for task, inv in s["invariance"].items():
        flag = "   << NOT invariant: tell Claude" if inv["used_max_abs_diff"] > 1e-6 else ""
        print(f"    {names[task]:42s} {inv['used_max_abs_diff']:.2e}{flag}   differing: {inv['differing'] or 'none'}")

    # All pymfe measures, saved as a table.
    rows = []
    for task in tasks:
        full = df[(df.task == task) & (df.k == k) & (df.variant == primary) & (df["sample"] == FULL)]
        subs = df[(df.task == task) & (df.k == k) & (df.variant == primary) & (df["sample"] >= 0)]
        if not nl["gap_subsamples"]:   # option C: ignore any gap subsample rows (e.g. the --estimate timing run)
            subs = subs[subs.source == "pymfe"]
        for (source, measure), part in full.groupby(["source", "measure"]):
            vals = subs[(subs.source == source) & (subs.measure == measure)]["value"].dropna().to_numpy()
            rows.append({"task": task, "display_name": names[task], "k": k, "variant": primary, "source": source,
                         "measure": measure, "full": float(part["value"].iloc[0]),
                         "sub_mean": vals.mean() if vals.size else np.nan,
                         "sub_low": np.percentile(vals, lo_p) if vals.size else np.nan,
                         "sub_high": np.percentile(vals, hi_p) if vals.size else np.nan, "n_sub": vals.size})
    table = pd.DataFrame(rows)
    table_path = tables / f"04_measures_train{n_train}_k{k}.csv"
    save(table, table_path)
    wide = table[table.source == "pymfe"].pivot(index="measure", columns="task", values="full")[tasks]
    print(f"\n  All pymfe complexity measures, full split (columns: {', '.join(tasks)}):")
    with pd.option_context("display.width", 200, "display.max_rows", 200, "display.float_format", "{:.4f}".format):
        print("    " + wide.to_string().replace("\n", "\n    "))
    print(f"  wrote {table_path}")

    for name, o in s["orderings"].items():
        title = {"all_tasks": "ALL TASKS (main ordering)",
                 "gate_passing_tasks": "TASKS THAT PASS THE HEADROOM GATE"}.get(name, name)
        banner(f"6. Predicted ordering, {title}: k={k}, {primary}, full training split")
        t = o["main"]["table"]
        cols = [c for m in s["predictors"] for c in (m, f"rank_{m}")] + ["combined_score"]
        with pd.option_context("display.width", 200, "display.float_format", "{:.4f}".format):
            print("    " + t[cols].rename(index=names).to_string().replace("\n", "\n    "))
        print(f"\n  ordering (least -> most nonlinear):  {format_ordering(o['main']['groups'], names)}")
        st = o["subsample_stability"]
        held = "" if nl["gap_subsamples"] else " (L3, N4 per subsample; gap held at its full-split value)"
        print(f"  subsample stability{held}: identical ordering in {st['same_ordering']}/{st['n']} subsamples; "
              f"Kendall tau to the main ordering: median {st['tau_median']:+.2f}, min {st['tau_min']:+.2f}")
        for variant, r in o["robustness_variants"].items():
            print(f"  robustness, variant {variant}: {format_ordering(r['groups'], names)}   "
                  f"(Kendall tau {r['tau_vs_main']:+.2f})")
        for k2, r in o["other_k"].items():
            flip = "" if r["groups"] == o["main"]["groups"] else "   << ordering differs from k=%d" % k
            print(f"  stability, k={k2}: {format_ordering(r['groups'], names)}   (Kendall tau {r['tau_vs_main']:+.2f}){flip}")

    banner("Next")
    print("  This ordering is a DRAFT: nothing is locked yet. After Checkpoint 2, run\n"
          "  scripts/04b_lock_prediction.py, which writes the locked file and prints the git commands.")


if __name__ == "__main__":
    sys.exit(main())
