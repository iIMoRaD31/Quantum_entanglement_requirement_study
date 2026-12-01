#!/usr/bin/env python
"""Step 3: classical headroom sweep over k (CLAUDE.md Section 7, Step 3).

For every task, every k in compression.candidate_ks and every feature variant in
compression.classical_variants ('pca' = StandardScaler -> PCA(k); 'pca_angle' = the same plus
min-max scaling to [0, pi], i.e. the VQC input angles), on the TRAINING split only:
nested 5-fold CV of {logistic regression, RBF-SVM}, tuned by inner CV.

Prints, per task, k and variant: the accuracies (mean and SD over outer folds), how often each
chosen hyperparameter sits at the edge of its grid, the variance retained by PCA(k), and the gate
(RBF-SVM >= min_rbf_svm_acc). Nothing is decided here: the pre-registered rules for k and LIAR
(CLAUDE.md, Step 3) are applied by the user to the PRIMARY variant (compression.primary_variant).

Resumable: each finished (task, k, variant) is saved at once to
results/tables/03_headroom_train{N}.csv (N = train size per class). A rerun skips finished work;
rows made from another pool or other settings are dropped and redone.

Run from the project root:
    python -u scripts/03_headroom.py 2>&1 | tee results/logs/03_headroom_train3000.log
Options:
    --tasks enron_spam            only some tasks
    --train-per-class 2000        headroom at another train size (does NOT change the config)
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import traceback

import numpy as np
import pandas as pd

from qnlp_c1.config import display_name, load_config
from qnlp_c1.compress import variance_retained
from qnlp_c1.data import split_sizes
from qnlp_c1.embed import load_embeddings, load_split, output_paths
from qnlp_c1.headroom import (MODELS, format_edge_counts, gate_table, grid_edge_counts, grid_edge_note,
                              nested_cv_accuracy, signature)
from qnlp_c1.utils import resolve_path

MODEL_LABEL = {"logreg": "Logistic regression", "rbf_svm": "RBF-SVM"}
KEY = ["task", "k", "variant", "model"]


def banner(title: str) -> None:
    print("\n" + "=" * 78 + f"\n{title}\n" + "=" * 78)


def read_done(path, signatures: dict) -> pd.DataFrame:
    """Saved rows whose signature still matches; stale rows are reported and dropped."""
    if not path.exists():
        return pd.DataFrame()
    df = pd.read_csv(path)
    if "variant" not in df.columns:
        print(f"  {path.name} has no 'variant' column (older format); all its rows are redone")
        return pd.DataFrame()
    keep = df["signature"] == df["task"].map(signatures)
    stale = df.loc[~keep, "task"].unique().tolist()
    if stale:
        print(f"  dropping saved rows made from another pool or other settings: tasks {stale}")
    return df[keep].reset_index(drop=True)


def is_done(done: pd.DataFrame, task: str, k: int, variant: str) -> bool:
    if done.empty:
        return False
    hit = (done["task"] == task) & (done["k"] == k) & (done["variant"] == variant)
    return int(hit.sum()) == len(MODELS)


def save(df: pd.DataFrame, path) -> None:
    tmp = path.with_name(path.name + ".tmp")
    df.to_csv(tmp, index=False)
    os.replace(tmp, path)   # never a half-written CSV under the final name


def plot(df: pd.DataFrame, cfg: dict, tasks: list, threshold: float, path, train_per_class: int,
         variant: str, primary: bool) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # Reference palette (light surface): categorical slot 1 blue, slot 2 orange; marker shape
    # also differs, so the two models stay apart without color.
    surface, ink, ink2, muted, grid = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9"
    style = {"logreg": dict(color="#2a78d6", marker="o"), "rbf_svm": dict(color="#eb6834", marker="s")}
    ncols = 2 if len(tasks) > 1 else 1
    nrows = math.ceil(len(tasks) / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(5.2 * ncols, 3.6 * nrows), sharey=True,
                             squeeze=False, facecolor=surface)
    lo = min(0.5, float((df["cv_mean"] - df["cv_sd"]).min()) - 0.02)
    hi = min(1.0, float((df["cv_mean"] + df["cv_sd"]).max()) + 0.02)
    for ax, task in zip(axes.flat, tasks):
        ax.set_facecolor(surface)
        sub = df[df["task"] == task].sort_values("k")
        for model in MODELS:
            m = sub[sub["model"] == model]
            ax.errorbar(m["k"], m["cv_mean"], yerr=m["cv_sd"], label=MODEL_LABEL[model], linewidth=2,
                        markersize=7, capsize=0, elinewidth=1, **style[model])
        ax.axhline(threshold, color=muted, linestyle="--", linewidth=1)
        ax.text(1.0, threshold, f" gate {threshold:.2f}", transform=ax.get_yaxis_transform(),
                color=ink2, fontsize=8, va="bottom", ha="right")
        ax.set_title(display_name(cfg, task), fontsize=10, color=ink, loc="left")
        ax.set_xticks(cfg["compression"]["candidate_ks"])
        ax.set_xlabel("k (PCA components = qubits)", color=ink2, fontsize=9)
        ax.set_ylim(lo, hi)
        ax.grid(axis="y", color=grid, linewidth=0.8)
        ax.tick_params(colors=ink2, labelsize=8)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(grid)
    for ax in axes.flat[len(tasks):]:
        ax.set_visible(False)
    for ax in axes[:, 0]:
        ax.set_ylabel("CV accuracy (train split)", color=ink2, fontsize=9)
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper left", bbox_to_anchor=(0.01, 0.965), frameon=False, fontsize=9, ncol=2)
    fig.suptitle(f"Headroom, features '{variant}'{' (primary)' if primary else ''}: nested "
                 f"{cfg['headroom']['cv_folds']}-fold CV, {train_per_class} train texts per class "
                 "(error bars: SD over outer folds)", x=0.01, ha="left", fontsize=10, color=ink)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(path, dpi=150, facecolor=surface)
    plt.close(fig)


def print_variant_report(done: pd.DataFrame, cfg: dict, tasks: list, ks: list, variant: str,
                         primary: bool, threshold: float, status: dict) -> None:
    tag = "PRIMARY, pre-registered" if primary else "robustness check"
    dv = done[done["variant"] == variant]
    banner(f"Features '{variant}' ({tag}): mean CV accuracy +/- SD over outer folds, train split only")
    for task in tasks:
        print(f"  {display_name(cfg, task)}  [{status.get(task, 'from saved CSV')}]")
        sub = dv[dv["task"] == task].set_index(["k", "model"])
        for k in ks:
            if (k, "rbf_svm") not in sub.index or (k, "logreg") not in sub.index:
                continue
            svm, lr = sub.loc[(k, "rbf_svm")], sub.loc[(k, "logreg")]
            flag = "pass" if svm["cv_mean"] >= threshold else "FAIL"
            print(f"    k={k:2d}  RBF-SVM {svm['cv_mean']:.3f} +/- {svm['cv_sd']:.3f}   "
                  f"LR {lr['cv_mean']:.3f} +/- {lr['cv_sd']:.3f}   gate: {flag}")
            for model, row in (("rbf_svm", svm), ("logreg", lr)):
                edges = format_edge_counts(json.loads(row["grid_edge_counts"]))
                print(f"           {MODEL_LABEL[model]:20s} at grid edge: {edges}")

    print(f"\n  grid-edge summary (folds at the grid edge, summed over k), features '{variant}':")
    for task in tasks:
        for model in MODELS:
            rows = dv[(dv["task"] == task) & (dv["model"] == model)]
            if rows.empty:
                continue
            total = {}
            for counts in rows["grid_edge_counts"].map(json.loads):
                for name, c in counts.items():
                    t = total.setdefault(name, {"min": 0, "max": 0, "folds": 0})
                    for key in t:
                        t[key] += c[key]
            print(f"    {display_name(cfg, task):45s} {MODEL_LABEL[model]:20s} {format_edge_counts(total)}")

    print(f"\n  gate (RBF-SVM >= {threshold}), features '{variant}' ({tag}):")
    acc, _ = gate_table(dv, threshold)
    for task in tasks:
        if task not in acc.index:
            continue
        row = acc.loc[task].dropna()
        cells = "  ".join(f"k={int(k)}: {a:.3f} {'pass' if a >= threshold else 'FAIL'}" for k, a in row.items())
        print(f"    {display_name(cfg, task):45s} {cells}")


def main(argv=None) -> int:
    cfg = load_config()
    parser = argparse.ArgumentParser(description="Step 3: headroom sweep (resumable).")
    parser.add_argument("--tasks", nargs="+", default=cfg["tasks"], choices=cfg["tasks"])
    parser.add_argument("--train-per-class", type=int, default=None,
                        help="train size per class for this sweep (default: split.train_per_class)")
    args = parser.parse_args(argv)

    sizes = split_sizes(cfg)
    if args.train_per_class is not None:
        sizes["train"] = args.train_per_class
    n_train = sizes["train"]
    ks = list(cfg["compression"]["candidate_ks"])
    variants = list(cfg["compression"]["classical_variants"])
    primary = cfg["compression"]["primary_variant"]
    threshold = float(cfg["headroom"]["min_rbf_svm_acc"])
    seed, n_jobs = int(cfg["headroom"]["cv_seed"]), int(cfg["headroom"]["n_jobs"])
    tables = resolve_path(cfg["paths"]["results"]) / "tables"
    figures = resolve_path(cfg["paths"]["reports"]) / "figures"
    tables.mkdir(parents=True, exist_ok=True)
    figures.mkdir(parents=True, exist_ok=True)
    csv_path = tables / f"03_headroom_train{n_train}.csv"

    banner("Settings")
    print(f"  train split: {n_train} per class ({'--train-per-class' if args.train_per_class else 'config'}); "
          f"the val/test sizes are only used to check availability; no val/test row is loaded")
    print(f"  candidate k: {ks}; feature variants: {variants} (primary, pre-registered: {primary})")
    print(f"  nested CV: {cfg['headroom']['cv_folds']} outer x {cfg['headroom']['cv_folds']} inner folds, "
          f"seed {seed}, n_jobs {n_jobs}")
    print(f"  grids: LR C {cfg['nonlinearity']['lr_C']}; SVM C {cfg['nonlinearity']['svm_C']}, "
          f"gamma {cfg['nonlinearity']['svm_gamma']}")
    print(f"  gate: RBF-SVM mean CV accuracy >= {threshold}")
    print(f"  results: {csv_path}")

    status, signatures = {}, {}
    for task in cfg["tasks"]:   # all tasks, so --tasks never drops the saved rows of the others
        summary_path = output_paths(cfg, task)["summary"]
        if summary_path.exists():
            pool_sha = json.loads(summary_path.read_text())["pool_sha256"]
            signatures[task] = signature(cfg, task, n_train, pool_sha)
    done = read_done(csv_path, signatures)

    for task in args.tasks:
        banner(f"Task: {task} = {display_name(cfg, task)}")
        try:
            cached = load_embeddings(cfg, task)   # fails clearly if Step 2 is missing or stale
            X, y = load_split(cfg, task, "train", sizes, cached=cached)
            print(f"  train split X {X.shape}, class counts {np.bincount(y).tolist()}")
            for k in ks:
                todo = [v for v in variants if not is_done(done, task, k, v)]
                if not todo:
                    print(f"  k={k:2d}: saved, skipped")
                    continue
                var = variance_retained(X, k)
                print(f"  k={k:2d}  variance retained by PCA({k}) on the standardized train split: {var:.1%}")
                for variant in todo:
                    new_rows = []
                    for model in MODELS:
                        r = nested_cv_accuracy(X, y, cfg, model, k, seed=seed, n_jobs=n_jobs, variant=variant)
                        edges = grid_edge_counts(cfg, model, r["best_params"])
                        print(f"    [{variant:9s}] {MODEL_LABEL[model]:20s} CV acc {r['cv_mean']:.3f} +/- "
                              f"{r['cv_sd']:.3f}  (folds {', '.join(f'{a:.3f}' for a in r['fold_accs'])})  "
                              f"{r['fit_seconds']:.0f}s\n"
                              f"                at grid edge: {format_edge_counts(edges)}")
                        new_rows.append({"task": task, "display_name": display_name(cfg, task), "k": k,
                                         "variant": variant, "primary": variant == primary, "model": model,
                                         "train_per_class": n_train, "cv_mean": r["cv_mean"], "cv_sd": r["cv_sd"],
                                         "fold_accs": json.dumps(r["fold_accs"]),
                                         "best_params": json.dumps(r["best_params"]),
                                         "grid_edge_counts": json.dumps(edges),
                                         "grid_edge_note": grid_edge_note(cfg, model, r["best_params"]),
                                         "variance_retained": var, "fit_seconds": r["fit_seconds"],
                                         "signature": signatures[task]})
                    new = pd.DataFrame(new_rows)
                    if not done.empty:
                        same = done.set_index(KEY).index.isin(new.set_index(KEY).index)
                        done = done[~same]
                    done = pd.concat([done, new], ignore_index=True)
                    save(done, csv_path)
            status[task] = "OK"
        except Exception as exc:  # keep going; a rerun resumes from the saved rows
            traceback.print_exc(file=sys.stdout)
            status[task] = f"FAILED: {type(exc).__name__}: {str(exc)[:200]}"

    if done.empty:
        print("  no results")
        return 1
    tasks = [t for t in cfg["tasks"] if t in set(done["task"])]
    for variant in sorted(variants, key=lambda v: v != primary):   # primary first
        if variant not in set(done["variant"]):
            continue
        print_variant_report(done, cfg, tasks, ks, variant, variant == primary, threshold, status)
        png_path = figures / f"03_headroom_train{n_train}_{variant}.png"
        plot(done[done["variant"] == variant], cfg, tasks, threshold, png_path, n_train, variant, variant == primary)
        print(f"\n  wrote {png_path}")

    banner("Decision rules")
    print(f"  The pre-registered rules in CLAUDE.md (Step 3) apply to the PRIMARY variant '{primary}'.\n"
          "  They are applied by the user; this script decides nothing.")
    print(f"\n  wrote {csv_path}")
    return 0 if all(v == "OK" for v in status.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
