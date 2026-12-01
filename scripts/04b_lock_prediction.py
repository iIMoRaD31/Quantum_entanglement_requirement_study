#!/usr/bin/env python
"""Step 4b: write the LOCKED prediction file (CLAUDE.md rule 2). Run once, after Checkpoint 2.

Reads the finished Step 4 table (scripts/04_complexity.py) and the Step 3 table, recomputes the
orderings exactly as the Step 4 report did, and writes results/predictions/predictions_<UTC>.json
with: both orderings (all tasks = main; tasks that pass the headroom gate), every predictor value
and rank, the combined scores, the subsample intervals and stability, the robustness and k-stability
orderings, all pymfe values, the headroom gate per task, the documented deviations, the config
snapshot, the code fingerprint and the git commit (if any). Then it PRINTS the git commands; the
user runs them. It refuses if a prediction file already exists or if VQC results exist.

Run from the project root:
    python -u scripts/04b_lock_prediction.py 2>&1 | tee results/logs/04b_lock_prediction.log
Only if a bug forces a regeneration (the old file is kept; tell Claude first):
    python -u scripts/04b_lock_prediction.py --regenerate-after-bug
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys

import numpy as np
import pandas as pd

from qnlp_c1.complexity import FULL, format_ordering, summarize_predictions
from qnlp_c1.config import display_name, load_config
from qnlp_c1.data import split_sizes
from qnlp_c1.embed import output_paths
from qnlp_c1.predict import PredictionLockError, code_fingerprint, git_commit, write_prediction
from qnlp_c1.utils import project_root, resolve_path


def jsonable(obj):
    """numpy scalars -> Python numbers, tuples -> lists, dict keys -> str (recursively)."""
    if isinstance(obj, dict):
        return {str(k): jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [jsonable(v) for v in obj]
    if isinstance(obj, np.generic):
        return obj.item()
    return obj


def file_sha256(path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main(argv=None) -> int:
    cfg = load_config()
    parser = argparse.ArgumentParser(description="Step 4b: write the locked prediction file.")
    parser.add_argument("--regenerate-after-bug", action="store_true",
                        help="write a NEW file although one exists (the old one is kept)")
    args = parser.parse_args(argv)

    tasks = list(cfg["tasks"])
    n_train = split_sizes(cfg)["train"]
    k, primary = int(cfg["compression"]["k"]), cfg["compression"]["primary_variant"]
    threshold = float(cfg["headroom"]["min_rbf_svm_acc"])
    tables = resolve_path(cfg["paths"]["results"]) / "tables"
    store_path = tables / f"04_complexity_train{n_train}.csv"
    step3_path = tables / f"03_headroom_train{n_train}.csv"
    for path in (store_path, step3_path):
        if not path.exists():
            print(f"{path} not found: finish Steps 3 and 4 first")
            return 1
    df = pd.read_csv(store_path)
    if df["task"].nunique() != len(tasks) or set(df["task"]) != set(tasks):
        print(f"the Step 4 table has tasks {sorted(set(df['task']))}, the config {tasks}: rerun 04_complexity.py")
        return 1

    # Headroom gate per task, from the Step 4 copy of the Step 3 numbers (nested CV, primary, k).
    gate = {}
    for task in tasks:
        rows = df[(df.task == task) & (df.k == k) & (df.variant == primary) & (df["sample"] == FULL)
                  & (df.source == "gap") & (df.measure == "nonlin_acc")]
        if len(rows) != 1:
            print(f"{task}: no full-split gap row; rerun 04_complexity.py")
            return 1
        gate[task] = float(rows["value"].iloc[0])
    passing = [t for t in tasks if gate[t] >= threshold]
    unexpected = [t for t in tasks if t not in passing and t != "liar"]
    if unexpected:   # only LIAR's failure was decided (2026-10-29); anything else needs the user
        print(f"{unexpected} fail the headroom gate: no decision exists for that. Stop and tell Claude.")
        return 1
    task_sets = {"all_tasks": tasks, "gate_passing_tasks": passing}
    try:
        s = summarize_predictions(cfg, df, task_sets)                          # pre-specified predictors
        s_gap = summarize_predictions(cfg, df, task_sets, predictors=["gap_abs"])   # secondary: gap only
    except KeyError as exc:
        print(f"Step 4 is not complete: {exc}")
        return 1

    names = {t: display_name(cfg, t) for t in tasks}
    # Four locked orderings (decided 2026-10-29): combined (main) and gap-only (secondary), each on
    # all tasks and on the tasks that pass the headroom gate. predicted_score: higher = predicted to
    # need more entangling capability; the analysis compares it with the measured required capability.
    orderings = {}
    for kind, summary, score in (("combined", s, "combined_score"), ("gap_only", s_gap, "gap_abs")):
        for set_name, o in summary["orderings"].items():
            name = set_name if kind == "combined" else f"gap_only_{set_name}"
            table = o["main"]["table"]
            orderings[name] = {
                "role": "main" if name == "all_tasks" else "secondary",
                "predictors": summary["predictors"], "predicted_score_name": score,
                "predicted_score": {t: float(table.loc[t, score]) for t in table.index},
                "tasks": o["tasks"],
                "ordering_least_to_most_nonlinear": o["main"]["groups"],
                "ordering_text": format_ordering(o["main"]["groups"], names),
                "per_task": table.to_dict(orient="index"),
                "subsample_stability": o["subsample_stability"],
                "robustness_variants": {v: {"ordering": r["groups"], "combined_score": r["scores"],
                                            "kendall_tau_vs_main": r["tau_vs_main"]}
                                        for v, r in o["robustness_variants"].items()},
                "other_k": {k2: {"ordering": r["groups"], "combined_score": r["scores"],
                                 "kendall_tau_vs_main": r["tau_vs_main"]} for k2, r in o["other_k"].items()},
            }
    measures = {}
    for (variant, task, m), iv in s["intervals"].items():
        measures.setdefault(variant, {}).setdefault(task, {})[m] = iv
    all_pymfe = {}
    for task in tasks:
        rows = df[(df.task == task) & (df.k == k) & (df.variant == primary) & (df["sample"] == FULL)
                  & (df.source == "pymfe")]
        all_pymfe[task] = dict(zip(rows["measure"], rows["value"].astype(float)))

    deviations = [f"{names[t]} is below the headroom gate (RBF-SVM CV accuracy {gate[t]:.4f} < {threshold}) and "
                  "is kept by the user's decision of 2026-10-29, a documented deviation from pre-registered rule 1 "
                  "(CLAUDE.md Step 3)." for t in tasks if t not in passing]
    payload = jsonable({
        "status": "LOCKED PREDICTION (CLAUDE.md rule 2). Written before any VQC run. Never edit this file.",
        "main_ordering": "all_tasks",
        "k": k, "train_per_class": n_train, "primary_variant": primary,
        "predictors": s["predictors"], "controls": s["controls"],
        "combination": "rank per predictor (1 = least nonlinear, ties averaged), equal-weight mean of ranks",
        "headroom_gate": {t: {"display_name": names[t], "rbf_svm_cv_acc": gate[t], "passes": gate[t] >= threshold}
                          for t in tasks},
        "deviations": deviations,
        "orderings": orderings,
        "measures_with_subsample_intervals": measures,
        "interval_percentiles": cfg["nonlinearity"]["interval_percentiles"],
        "pymfe_invariance_pca_vs_pca_angle": s["invariance"],
        "all_pymfe_full_split": all_pymfe,
        "notes": ["L3 and N4 both use interpolated points: the combined score counts interpolation "
                  "nonlinearity twice.",
                  "Checkpoint 2: L3 and N4 order the tasks exactly like their difficulty controls L2 and N3, so the "
                  "main ordering partly tracks task difficulty. The gap-only orderings are locked as secondary "
                  "predictions for that reason (decided 2026-10-29, before any VQC run).",
                  "The pymfe invariance check differs by 1/6000 (one point) in L1/L2/L3 or cls_coef for three "
                  "tasks: rounding between near-identical inputs; the pca robustness ordering is identical.",
                  "The ranked gap is the nested Step 3 value on the full train split. " + (
                      "Its subsample values use hyperparameters fixed to the Step 3 modal choice (option B)."
                      if cfg["nonlinearity"]["gap_subsamples"] else
                      "Option C: its interval is the range of the paired Step 3 outer-fold differences, and the "
                      "subsample stability varies L3 and N4 with the gap held at its full-split value."),
                  "Grids were not extended after Step 3: the SVM gamma often sits at the grid maximum for "
                  "AG News and Enron-Spam (stated limitation)."],
        "inputs": {"step3_csv_sha256": file_sha256(step3_path), "step4_csv_sha256": file_sha256(store_path),
                   "pool_sha256": {t: json.loads(output_paths(cfg, t)["summary"].read_text())["pool_sha256"]
                                   for t in tasks}},
        "config": cfg,
        "git_commit_at_writing": git_commit(),
        "code_sha256": code_fingerprint(),
    })
    try:
        path = write_prediction(cfg, payload, allow_additional=args.regenerate_after_bug)
    except PredictionLockError as exc:
        print(f"NOT WRITTEN: {exc}")
        return 1

    print(f"wrote {path}\n")
    print("Locked orderings (least -> most nonlinear = predicted to need the least -> most entangling capability):")
    for name, o in orderings.items():
        print(f"  {name:32s} [{o['role']:9s}] {o['ordering_text']}")
    for d in deviations:
        print(f"  deviation: {d}")
    rel = path.relative_to(project_root())
    print("\nNow run these git commands yourself (this script never runs git):\n"
          "  git add -A\n"
          "  git status            # check: no data/ or large files staged\n"
          f"  git commit -m \"Lock nonlinearity prediction ({rel.name})\"\n"
          "  git tag predictions-locked\n"
          "Then paste the output of: git log --oneline -1 && git tag")
    return 0


if __name__ == "__main__":
    sys.exit(main())
