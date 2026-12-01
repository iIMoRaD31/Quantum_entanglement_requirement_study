#!/usr/bin/env python
"""Step 7: analysis of the VQC runs (CLAUDE.md Step 9). Works on partial results at any time.

Reads results/runs.csv, the capability table of Step 5 and the locked prediction file. Prints and
saves (results/tables/07_*.csv, reports/figures/07_accuracy_vs_capability.png):
  - progress (jobs finished, complete seeds per task);
  - test accuracy mean +/- SD per task and topology (complete seeds only), with validation accuracy,
    best epoch, test macro-F1 and mean gradient norm;
  - paired differences against 'none' (mean over seeds, seed-bootstrap interval);
  - required capability per task (Section 1 rule) and the "no signal" flag;
  - the comparison of the measured ordering with each locked ordering (Spearman, Kendall, exact
    match, consistency, seed-bootstrap fractions); "no signal" tasks are excluded and listed;
  - gradient norms per topology.

Run from the project root:
    python -u scripts/07_analyze.py 2>&1 | tee results/logs/07_analyze.log
"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from qnlp_c1.analyze import (bootstrap_ordering, compare_ordering, complete_seed_table,
                             no_signal, paired_vs_none, required_capability)
from qnlp_c1.config import display_name, load_config
from qnlp_c1.predict import require_locked_prediction
from qnlp_c1.train import read_runs, run_paths
from qnlp_c1.utils import resolve_path


def banner(title: str) -> None:
    print("\n" + "=" * 78 + f"\n{title}\n" + "=" * 78)


def fmt_groups(groups, names) -> str:
    return "  <  ".join(" = ".join(names.get(t, t) for t in g) for g in groups)


def plot(tables: dict, capability: dict, cfg: dict, path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    surface, ink, ink2, grid, blue = "#fcfcfb", "#0b0b0b", "#52514e", "#e1e0d9", "#2a78d6"
    tasks = [t for t in tables if len(tables[t])]
    if not tasks:
        return
    ncols = 2 if len(tasks) > 1 else 1
    nrows = int(np.ceil(len(tasks) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(5.2 * ncols, 3.6 * nrows), squeeze=False, facecolor=surface)
    for ax, task in zip(axes.flat, tasks):
        acc = tables[task]
        x = [capability[t] for t in acc.columns]
        sd = acc.std(ddof=1) if len(acc) > 1 else acc.mean() * 0
        ax.set_facecolor(surface)
        ax.errorbar(x, acc.mean(), yerr=sd, fmt="o", color=blue, markersize=6, capsize=0, elinewidth=1)
        for xi, yi, t in zip(x, acc.mean(), acc.columns):
            ax.annotate(t, (xi, yi), textcoords="offset points", xytext=(5, 4), fontsize=8, color=ink2)
        ax.set_title(f"{display_name(cfg, task)} (n={len(acc)} seeds)", fontsize=10, color=ink, loc="left")
        ax.set_xlabel("entangling capability (Meyer-Wallach)", fontsize=9, color=ink2)
        ax.set_ylabel("test accuracy (mean +/- SD)", fontsize=9, color=ink2)
        ax.grid(axis="y", color=grid, linewidth=0.8)
        ax.tick_params(colors=ink2, labelsize=8)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    for ax in axes.flat[len(tasks):]:
        ax.set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=150, facecolor=surface)
    plt.close(fig)


def main() -> int:
    cfg = load_config()
    k = int(cfg["compression"]["k"])
    tasks, topologies = list(cfg["tasks"]), list(cfg["circuit"]["topologies"])
    seeds, an = list(cfg["train"]["seeds"]), cfg["analysis"]
    names = {t: display_name(cfg, t) for t in tasks}
    rng = np.random.default_rng(int(an["bootstrap_seed"]))
    n_boot = int(an["bootstrap_resamples"])
    tables_dir = resolve_path(cfg["paths"]["results"]) / "tables"
    fig_dir = resolve_path(cfg["paths"]["reports"]) / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    runs = read_runs(run_paths(cfg)["runs"])
    if runs.empty:
        print("no finished runs in results/runs.csv yet")
        return 1
    cap_df = pd.read_csv(tables_dir / f"05_capability_k{k}.csv")
    capability = dict(zip(cap_df["topology"], cap_df["capability"]))
    pred_path, lock = require_locked_prediction(cfg)

    banner("Progress")
    total = len(tasks) * len(topologies) * len(seeds)
    print(f"  {len(runs)}/{total} jobs finished; locked prediction {pred_path.name}")
    print("  capability: " + ", ".join(f"{t} {capability[t]:.4f}" for t in topologies))
    tables = {t: complete_seed_table(runs, t, topologies) for t in tasks}
    for t in tasks:
        n_runs = int((runs["task"] == t).sum())
        print(f"  {names[t]:42s} complete seeds {list(tables[t].index)}  ({n_runs} runs finished)")

    banner("Test accuracy per task and topology (complete seeds only)")
    rows = []
    for t in tasks:
        acc = tables[t]
        if acc.empty:
            print(f"  {names[t]}: no complete seed yet")
            continue
        print(f"  {names[t]}  (n = {len(acc)} seeds)")
        sub = runs[(runs["task"] == t) & runs["seed"].isin(acc.index)]
        for topo in topologies:
            r = sub[sub["topology"] == topo]
            row = {"task": t, "topology": topo, "capability": capability[topo], "n_seeds": len(r),
                   "test_acc_mean": r["test_acc"].mean(), "test_acc_sd": r["test_acc"].std(ddof=1),
                   "val_acc_mean": r["val_acc"].mean(), "test_macro_f1_mean": r["test_macro_f1"].mean(),
                   "best_epoch_mean": r["best_epoch"].mean(), "epochs_run_mean": r["epochs_run"].mean(),
                   "mean_grad_norm": r["mean_grad_norm"].mean()}
            rows.append(row)
            sd = f"{row['test_acc_sd']:.4f}" if len(r) > 1 else "  n/a "
            print(f"    {topo:9s} cap {capability[topo]:.3f}  test acc {row['test_acc_mean']:.4f} +/- {sd}  "
                  f"val {row['val_acc_mean']:.4f}  F1 {row['test_macro_f1_mean']:.4f}  best epoch "
                  f"{row['best_epoch_mean']:5.1f}/{row['epochs_run_mean']:5.1f}  grad {row['mean_grad_norm']:.2e}")
        diffs = paired_vs_none(acc, rng, n_boot)
        for _, d in diffs.iterrows():
            iv = f"[{d['low']:+.4f}, {d['high']:+.4f}]" if np.isfinite(d["low"]) else "(needs >= 2 seeds)"
            print(f"      {d['topology']:9s} - none: {d['mean_diff']:+.4f}  seed-bootstrap 95% {iv}")
    pd.DataFrame(rows).to_csv(tables_dir / "07_task_topology.csv", index=False)

    banner(f"Required capability per task (Section 1 rule; 'no signal' = every topology < {an['no_signal_acc']})")
    req_rows, measured, signal = [], {}, {}
    for t in tasks:
        acc = tables[t]
        r = required_capability(acc, capability)
        signal[t] = not no_signal(acc, float(an["no_signal_acc"]))
        flag = "" if signal[t] else "   << NO SIGNAL: excluded from the ordering test"
        if len(acc) < 2:
            print(f"  {names[t]:42s} needs >= 2 complete seeds (has {len(acc)}){flag if len(acc) else ''}")
        else:
            print(f"  {names[t]:42s} required capability {r['required']:.4f} ({r['required_topology']}); best "
                  f"{r['best_topology']} {r['best_mean']:.4f} +/- {r['best_sd']:.4f}; within 1 SD: {r['within']}{flag}")
        if len(acc) >= 2 and signal[t]:
            measured[t] = r["required"]
        req_rows.append({"task": t, **{k_: (str(v) if isinstance(v, list) else v) for k_, v in r.items()},
                         "signal": signal[t]})
    pd.DataFrame(req_rows).to_csv(tables_dir / "07_required_capability.csv", index=False)

    banner("Measured ordering vs each locked ordering (indicative only: 3-4 tasks)")
    test_rows = []
    for name, o in lock["orderings"].items():
        predicted = {t: float(v) for t, v in o["predicted_score"].items()}
        used = {t: v for t, v in predicted.items() if t in measured}
        left_out = [t for t in predicted if t not in used]
        c = compare_ordering(used, measured)
        b = bootstrap_ordering({t: tables[t] for t in used}, capability, used, rng, n_boot)
        print(f"  {name} [{o['role']}, score: {o['predicted_score_name']}]")
        print(f"    locked:    {o['ordering_text']}")
        print(f"    predicted (tasks used): {fmt_groups(c['predicted_groups'], names)}")
        print(f"    measured:               {fmt_groups(c['measured_groups'], names)}")
        if left_out:
            print(f"    left out (no signal or < 2 complete seeds): {[names[t] for t in left_out]}")
        if c["n"] < 2:
            print("    fewer than 2 tasks: no comparison yet")
        else:
            print(f"    Spearman {c['spearman']:+.2f}  Kendall {c['kendall']:+.2f}  exact match {c['exact_match']}  "
                  f"consistent {c['consistent']}  discordant pairs {c['discordant'] or 'none'}")
            print(f"    seed bootstrap ({b['n_boot']} resamples): exact match {b['exact']:.2f}, consistent {b['consistent']:.2f}")
            if len(set(measured[t] for t in used)) == 1:
                print("    note: every task has the same required capability, so Spearman/Kendall are undefined")
        test_rows.append({"ordering": name, "role": o["role"], "n_tasks": c["n"], "spearman": c["spearman"],
                          "kendall": c["kendall"], "exact_match": c["exact_match"], "consistent": c["consistent"],
                          "boot_exact": b["exact"], "boot_consistent": b["consistent"], "left_out": ";".join(left_out)})
    pd.DataFrame(test_rows).to_csv(tables_dir / "07_ordering_tests.csv", index=False)

    banner("Gradient norms of the quantum parameters per topology (trainability check)")
    g = runs.groupby("topology")["mean_grad_norm"].agg(["count", "mean", "min", "max"]).reindex(topologies)
    for topo, r in g.iterrows():
        if r["count"] > 0:
            print(f"  {topo:9s} runs {int(r['count']):3d}  mean {r['mean']:.2e}  min {r['min']:.2e}  max {r['max']:.2e}")

    fig_path = fig_dir / "07_accuracy_vs_capability.png"
    plot({t: tables[t] for t in tasks}, capability, cfg, fig_path)
    print(f"\n  wrote {tables_dir / '07_task_topology.csv'}, 07_required_capability.csv, 07_ordering_tests.csv, {fig_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
