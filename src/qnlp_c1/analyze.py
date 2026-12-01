"""Analysis of the VQC runs (CLAUDE.md Section 1 and Step 9). Works on partial results.

Only "complete seeds" enter the comparisons: for a task, the seeds that have finished for EVERY
topology, so all topologies are compared on the same seeds (seeds pair the runs).

Required capability of a task (Section 1): the entangling capability of the lowest-capability
topology whose mean test accuracy is within one SD of the best topology's mean, where SD = the
best topology's SD of test accuracy across seeds. Needs at least 2 complete seeds.

A task is "no signal" if every topology's mean test accuracy is below analysis.no_signal_acc;
such tasks are reported but excluded from the ordering test.

Ordering test: for each locked ordering, the predicted score (combined rank score, or the gap)
against the measured required capability of the tasks with signal: Spearman, Kendall tau-b,
whether the two orderings match exactly (ties included), and whether they are consistent (no pair
of tasks ordered the opposite way; ties allowed). The seed bootstrap resamples each task's complete
seeds with replacement and reports how often the orderings match / are consistent.
With 3-4 tasks these statistics are indicative only, never proof (CLAUDE.md Section 2).
"""
from __future__ import annotations

import itertools

import numpy as np
import pandas as pd
from scipy.stats import kendalltau, spearmanr


def complete_seed_table(runs: pd.DataFrame, task: str, topologies: list) -> pd.DataFrame:
    """seeds x topologies table of test accuracy, only seeds finished for every topology."""
    sub = runs[runs["task"] == task]
    if sub.empty:
        return pd.DataFrame(columns=topologies)
    table = sub.pivot_table(index="seed", columns="topology", values="test_acc", aggfunc="first")
    table = table.reindex(columns=topologies)
    return table.dropna(axis=0, how="any").sort_index()


def required_capability(acc: pd.DataFrame, capability: dict) -> dict:
    """Section 1 rule on one task's complete-seed table (columns = topologies)."""
    out = {"n_seeds": len(acc), "required": np.nan, "required_topology": None, "best_topology": None,
           "best_mean": np.nan, "best_sd": np.nan, "threshold": np.nan, "within": []}
    if len(acc) < 2:
        return out
    means, sds = acc.mean(), acc.std(ddof=1)
    best = means.idxmax()
    threshold = means[best] - sds[best]
    within = [t for t in acc.columns if means[t] >= threshold]
    required_topology = min(within, key=lambda t: (capability[t], t))
    out.update({"required": float(capability[required_topology]), "required_topology": required_topology,
                "best_topology": best, "best_mean": float(means[best]), "best_sd": float(sds[best]),
                "threshold": float(threshold), "within": within})
    return out


def no_signal(acc: pd.DataFrame, threshold: float) -> bool:
    return bool(len(acc) > 0 and (acc.mean() < threshold).all())


def paired_vs_none(acc: pd.DataFrame, rng: np.random.Generator, n_boot: int, levels=(2.5, 97.5)) -> pd.DataFrame:
    """Per topology: mean paired difference (topology - none) over seeds and a seed-bootstrap interval."""
    rows = []
    if "none" not in acc.columns or len(acc) == 0:
        return pd.DataFrame(rows)
    for topology in acc.columns:
        if topology == "none":
            continue
        diff = (acc[topology] - acc["none"]).to_numpy()
        if len(diff) >= 2:
            boot = np.array([rng.choice(diff, size=len(diff), replace=True).mean() for _ in range(n_boot)])
            low, high = np.percentile(boot, levels)
        else:
            low = high = np.nan
        rows.append({"topology": topology, "n_seeds": len(diff), "mean_diff": float(diff.mean()),
                     "sd_diff": float(diff.std(ddof=1)) if len(diff) > 1 else np.nan, "low": low, "high": high})
    return pd.DataFrame(rows)


def groups_from_scores(scores: dict) -> list[list[str]]:
    """Tasks from lowest to highest score; equal scores share a group."""
    out, last = [], None
    for task, s in sorted(scores.items(), key=lambda kv: (kv[1], kv[0])):
        if last is not None and np.isclose(s, last):
            out[-1].append(task)
        else:
            out.append([task])
        last = s
    return [sorted(g) for g in out]


def discordant_pairs(predicted: dict, measured: dict) -> list[tuple[str, str]]:
    """Pairs ordered strictly one way by the prediction and strictly the other way by the measurement."""
    bad = []
    for a, b in itertools.combinations(sorted(predicted), 2):
        dp, dm = predicted[b] - predicted[a], measured[b] - measured[a]
        if not (np.isclose(dp, 0) or np.isclose(dm, 0)) and np.sign(dp) != np.sign(dm):
            bad.append((a, b))
    return bad


def compare_ordering(predicted: dict, measured: dict) -> dict:
    tasks = [t for t in predicted if t in measured and np.isfinite(measured[t])]
    p = {t: predicted[t] for t in tasks}
    m = {t: measured[t] for t in tasks}
    out = {"tasks": tasks, "n": len(tasks), "spearman": np.nan, "kendall": np.nan,
           "exact_match": None, "consistent": None, "discordant": [],
           "predicted_groups": groups_from_scores(p), "measured_groups": groups_from_scores(m)}
    if len(tasks) < 2:
        return out
    if len(set(np.round(list(m.values()), 12))) > 1 and len(set(np.round(list(p.values()), 12))) > 1:
        out["spearman"] = float(spearmanr(list(p.values()), list(m.values()))[0])
        out["kendall"] = float(kendalltau(list(p.values()), list(m.values()))[0])
    out["discordant"] = discordant_pairs(p, m)
    out["exact_match"] = out["predicted_groups"] == out["measured_groups"]
    out["consistent"] = not out["discordant"]
    return out


def bootstrap_ordering(tables: dict, capability: dict, predicted: dict, rng: np.random.Generator,
                       n_boot: int) -> dict:
    """Fractions of seed-bootstrap resamples in which the orderings match exactly / are consistent."""
    tasks = [t for t in predicted if t in tables and len(tables[t]) >= 2]
    if len(tasks) < 2:
        return {"n_boot": 0, "exact": np.nan, "consistent": np.nan}
    exact = consistent = valid = 0
    for _ in range(n_boot):
        measured = {}
        for t in tasks:
            acc = tables[t]
            sample = acc.iloc[rng.integers(0, len(acc), size=len(acc))].reset_index(drop=True)
            measured[t] = required_capability(sample, capability)["required"]
        if not all(np.isfinite(v) for v in measured.values()):
            continue
        c = compare_ordering({t: predicted[t] for t in tasks}, measured)
        valid += 1
        exact += bool(c["exact_match"])
        consistent += bool(c["consistent"])
    return {"n_boot": valid, "exact": exact / valid if valid else np.nan,
            "consistent": consistent / valid if valid else np.nan}
