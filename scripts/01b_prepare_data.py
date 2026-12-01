#!/usr/bin/env python
"""Step 1b: build the pool file of every task (CLAUDE.md 3.1).

Per task:
  1. load all labeled splits (sources.py), map labels to 0/1;
  2. task-specific cleaning (cleaning.py), reported rule by rule: texts changed per class and
     before/after examples (windows around the change, shown with repr so line breaks are visible);
  3. drop texts that are empty after cleaning, and (Enron-Spam) texts under min_words;
  4. residual check: share of texts per class that still contain formatting or provenance
     patterns, and the most common '(...)' strings and prefixes before the first ' - ';
  5. dedupe: whitespace-normalize, drop conflicting-label texts (all copies), drop duplicates;
  6. shuffle each class once with data_seed -> class_rank; write data/processed/{task}_pool.parquet
     and {task}_pool.meta.json (counts, config snapshot, content hash).
Then: maximum balanced size per task, N_min, and the per-class counts of every split at the sizes
currently in the config, with hard balance and disjointness checks. Sizes are never reduced.

Run from the project root:
    python -u scripts/01b_prepare_data.py 2>&1 | tee results/logs/01b_prepare_data.log
Only some tasks (N_min then uses the saved .meta.json of the others):
    python -u scripts/01b_prepare_data.py --tasks enron_spam
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import traceback
from collections import Counter
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from qnlp_c1.cleaning import HTML_TAG_RE, URL_RE, EMAIL_RE, normalize_whitespace, task_rules, word_count
from qnlp_c1.config import display_name, get, load_config, per_class_total
from qnlp_c1.data import (SPLITS, InsufficientDataError, add_class_rank, check_availability, dedupe,
                          max_balanced_size, pool_content_hash, pool_meta_path, pool_path, split_sizes,
                          take_split)
from qnlp_c1.sources import load_raw
from qnlp_c1.utils import resolve_path

TOP_MARKERS = 10
MARKER_WINDOW = 150   # characters searched for "text before the first ' - '"

# Leftovers to look for AFTER cleaning (all tasks). Mentions of an agency inside the body are
# kept on purpose, so "(Reuters) anywhere" is expected to stay above zero for AG News.
RESIDUAL_PATTERNS = {
    "HTML tag": HTML_TAG_RE,
    "URL (usual form)": URL_RE,
    "email address (usual form)": EMAIL_RE,
    "spaced URL leftover ('http : /', 'www . x')": re.compile(r"\bhttps?\s+:\s*/|\bwww\s+\.\s*\w", re.I),
    "spaced address leftover ('x @ y')": re.compile(r"\w\s+@\s+\w"),
    "broken entity ('#39;', 'quot;')": re.compile(r"&?#\d{2,4};|&?\b(?:quot|amp|lt|gt|nbsp);"),
    "backslash": re.compile(r"\\"),
    "'(Reuters)' / '(AP)' / '(AFP)' anywhere": re.compile(r"\((?:Reuters|AP|AFP)\)"),
    "'forwarded by' / 'original message'": re.compile(r"\bforwarded by\b|\boriginal message\b", re.I),
    "header label ('cc :', 'subject :')": re.compile(r"\b(?:cc|bcc|subject)\s?:", re.I),
    "Notes routing ('/ hou /', '@ ect')": re.compile(r"/\s?(?:hou|corp|na)\s?/|@\s?ect\b", re.I),
    "charset / MIME fragment": re.compile(r"\bcharset\b|=\s?\?\s?(?:utf|iso|koi|windows)", re.I),
    "'??' run": re.compile(r"\?\s?\?"),
    "bracketed word ('[ ilug ]'; E3 removes it only at the subject start)": re.compile(r"\[\s?[a-z][a-z0-9_.-]*\s?\]", re.I),
    "word 'enron...'": re.compile(r"\benron\w*\b", re.I),
    "word 'ect' (E6 masks it only next to '/' or '@')": re.compile(r"\bect\b", re.I),
    "four-digit year 1950-2029": re.compile(r"\b(?:19[5-9]\d|20[0-2]\d)\b"),
}
PAREN_RE = re.compile(r"\(([^()]{1,30})\)")
DASH_PREFIX_RE = re.compile(r"(\S+(?:\s+\S+){0,2})\s+--?\s")


def banner(title: str) -> None:
    print("\n" + "=" * 78 + f"\n{title}\n" + "=" * 78)


def section(title: str) -> None:
    print(f"\n--- {title}")


def change_window(before: str, after: str, context: int = 60, max_chars: int = 300) -> tuple[str, str]:
    """The part of `before` and `after` that differs, with `context` characters around it."""
    i = len(os.path.commonprefix([before, after]))
    j = len(os.path.commonprefix([before[i:][::-1], after[i:][::-1]]))  # common suffix after the prefix
    start = max(0, i - context)

    def cut(s: str) -> str:
        piece = s[start:len(s) - j + context]
        return piece if len(piece) <= max_chars else piece[:max_chars] + "...<cut>"

    return cut(before), cut(after)


def class_line(counts, totals, names) -> str:
    return "  ".join(f"{names[c]} {counts.get(c, 0)} ({counts.get(c, 0) / max(totals[c], 1):.1%})" for c in (0, 1))


def run_rules(df: pd.DataFrame, rules, names: dict, n_examples: int) -> tuple[pd.Series, dict]:
    """Apply the rules in order; print per-rule counts per class and before/after examples."""
    texts = df["text"].tolist()
    labels = df["label"].tolist()
    totals = Counter(labels)
    order = np.random.default_rng(0).permutation(len(texts))  # examples from a fixed random order
    report = {}
    for rule in rules:
        changed = Counter()
        examples = []
        shown = Counter()
        for i in order:
            new = rule.apply(texts[i])
            if new != texts[i]:
                changed[labels[i]] += 1
                if shown[labels[i]] < n_examples:
                    examples.append((labels[i], *change_window(texts[i], new)))
                    shown[labels[i]] += 1
                texts[i] = new
        report[rule.rule_id] = {"description": rule.description, "changed_per_class": {str(c): changed.get(c, 0) for c in (0, 1)}}
        print(f"\n  {rule.rule_id}: {rule.description}")
        print(f"    texts changed: {class_line(changed, totals, names)}")
        for label, b, a in sorted(examples, key=lambda e: e[0]):
            print(f"    [{names[label]}] before: {b!r}")
            print(f"    {' ' * (len(names[label]) + 2)} after:  {a!r}")
    return pd.Series(texts, index=df.index), report


def residual_check(texts: pd.Series, labels: pd.Series, names: dict) -> None:
    y = labels.to_numpy()
    for name, pattern in RESIDUAL_PATTERNS.items():
        hits = texts.map(lambda t: bool(pattern.search(t))).to_numpy()
        line = f"  {name:44s} {names[0]}={hits[y == 0].mean():6.1%}  {names[1]}={hits[y == 1].mean():6.1%}"
        if hits.any():
            t = texts.iloc[int(np.flatnonzero(hits)[0])]
            m = pattern.search(t)
            line += f"   e.g. ...{normalize_whitespace(t[max(0, m.start() - 40): m.end() + 40])}..."
        print(line)


def source_markers(texts: pd.Series, labels: pd.Series, names: dict) -> None:
    """Most common '(...)' strings and prefixes before the first ' - ', per class (after cleaning)."""
    for c in (0, 1):
        sub = texts[labels == c]
        n = max(len(sub), 1)
        paren, dash = Counter(), Counter()
        for t in sub:
            paren.update(set(PAREN_RE.findall(t)))
            m = DASH_PREFIX_RE.search(t[:MARKER_WINDOW])
            if m:
                dash[m.group(1)] += 1
        print(f"  {names[c]}: '(...)': " + (", ".join(f"{k!r} {v / n:.1%}" for k, v in paren.most_common(TOP_MARKERS)) or "none"))
        print(f"  {' ' * len(names[c])}  before first ' - ': "
              + (", ".join(f"{k!r} {v / n:.1%}" for k, v in dash.most_common(TOP_MARKERS)) or "none"))


def process_task(cfg: dict, task: str, n_examples: int) -> dict:
    dcfg = cfg["datasets"][task]
    names = {int(k): str(v) for k, v in dcfg["class_names"].items()}

    section("Load (all labeled splits pooled)")
    raw, dropped = load_raw(cfg, task)
    print(f"  rows: {len(raw)}; rows dropped by binary_map (raw label: count): {dropped or 'none'}")
    print("  rows per source split and class:")
    print("    " + raw.groupby(["source_split", "label"]).size().unstack(fill_value=0)
          .rename(columns=names).to_string().replace("\n", "\n    "))
    counts_in = Counter(raw["label"])

    rules = task_rules(cfg, task)
    section(f"Cleaning rules, in order ({len(rules)} configured)")
    if rules:
        cleaned, rule_report = run_rules(raw, rules, names, n_examples)
        raw = raw.assign(text=cleaned)
    else:
        rule_report = {}
        print("  none for this task")

    section("Drops after cleaning")
    empty = raw["text"].map(lambda t: normalize_whitespace(t) == "")
    drops = {"empty_after_cleaning": {str(c): int((empty & (raw["label"] == c)).sum()) for c in (0, 1)}}
    raw = raw[~empty]
    min_words = get(cfg, f"datasets.{task}.cleaning.min_words", None)
    if min_words is not None:
        short = raw["text"].map(word_count) < min_words
        drops["under_min_words"] = {str(c): int((short & (raw["label"] == c)).sum()) for c in (0, 1)}
        raw = raw[~short]
    for what, per_class in drops.items():
        label = f"under {min_words} words" if what == "under_min_words" else "empty after cleaning"
        print(f"  {label}: " + ", ".join(f"{names[int(c)]} {n}" for c, n in per_class.items()))

    section("Residual check after cleaning (share of texts per class)")
    residual_check(raw["text"], raw["label"], names)
    section("Source markers after cleaning (provenance candidates; body mentions are kept on purpose)")
    source_markers(raw["text"], raw["label"], names)

    section("Dedupe (whitespace-normalize, drop conflicting-label texts, drop duplicates)")
    deduped, dd = dedupe(raw[["text", "label"]])
    print(f"  rows in: {dd['rows_in']}")
    print(f"  conflicting-label texts: {dd['conflicting_texts']} ({dd['conflicting_rows_removed']} rows removed)")
    print(f"  duplicate rows removed: {dd['duplicate_rows_removed']}")
    per_class = {c: int((deduped["label"] == c).sum()) for c in (0, 1)}
    for c in (0, 1):
        print(f"  {names[c]} (label {c}): {counts_in[c]} loaded -> {per_class[c]} available")
    max_bal = max_balanced_size(deduped)
    print(f"  MAXIMUM BALANCED SIZE per class: {max_bal}")

    pool = add_class_rank(deduped[["text", "label"]].astype({"label": "int64"}), cfg["split"]["data_seed"])
    assert pool.groupby("label")["class_rank"].apply(lambda r: sorted(r) == list(range(len(r)))).all(), \
        "class_rank must be 0..n-1 within each class"
    digest = pool_content_hash(pool)
    path, meta_path = pool_path(cfg, task), pool_meta_path(cfg, task)
    previous = json.loads(meta_path.read_text()).get("content_sha256") if meta_path.exists() else None
    path.parent.mkdir(parents=True, exist_ok=True)
    pool.to_parquet(path, index=False)
    meta = {
        "task": task,
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "rows_loaded_per_class": {str(c): int(counts_in[c]) for c in (0, 1)},
        "dropped_raw_labels": dropped,
        "cleaning": rule_report,
        "drops": drops,
        "dedupe": dd,
        "available_per_class": {str(c): per_class[c] for c in (0, 1)},
        "max_balanced_size": max_bal,
        "content_sha256": digest,
        "config_snapshot": {"dataset": dcfg, "dedupe": cfg["dedupe"], "data_seed": cfg["split"]["data_seed"]},
    }
    meta_path.write_text(json.dumps(meta, indent=2, default=str))
    status = "new" if previous is None else ("unchanged" if previous == digest else
                                             "CHANGED (any embeddings of the old pool are stale)")
    print(f"  wrote {path} ({len(pool)} rows) and {meta_path.name}; pool {status}")
    return meta


def check_splits(cfg: dict, tasks: list[str]) -> bool:
    sizes = split_sizes(cfg)
    banner(f"Splits at the current config sizes {sizes} per class")
    ok = True
    for task in tasks:
        pool = pd.read_parquet(pool_path(cfg, task))
        try:
            check_availability(pool, sizes, task)
        except InsufficientDataError as exc:
            print(f"  STOP: {exc}")
            ok = False
            continue
        parts = {s: take_split(pool, sizes, s, task) for s in SPLITS}  # asserts exact balance
        line = "  ".join(f"{s} {int((p['label'] == 0).sum())}/{int((p['label'] == 1).sum())}" for s, p in parts.items())
        texts = {s: set(p["text"]) for s, p in parts.items()}
        overlap = {f"{a}&{b}": len(texts[a] & texts[b]) for a, b in (("train", "val"), ("train", "test"), ("val", "test"))}
        assert not any(overlap.values()), f"{task}: splits share texts {overlap}"
        print(f"  {task:22s} class0/class1 per split: {line}   balanced: OK   disjoint: OK")
    return ok


def main(argv=None) -> int:
    cfg = load_config()
    parser = argparse.ArgumentParser(description="Step 1b: build pool files.")
    parser.add_argument("--tasks", nargs="+", default=cfg["tasks"], choices=cfg["tasks"])
    parser.add_argument("--examples", type=int, default=2, help="before/after examples per rule and class")
    args = parser.parse_args(argv)

    status, metas = {}, {}
    for task in args.tasks:
        banner(f"Task: {task} = {display_name(cfg, task)}")
        try:
            metas[task] = process_task(cfg, task, args.examples)
            status[task] = "OK"
        except Exception as exc:  # keep going so one broken task does not hide the others
            traceback.print_exc(file=sys.stdout)
            status[task] = f"FAILED: {type(exc).__name__}: {str(exc)[:200]}"

    for task in cfg["tasks"]:  # tasks not rebuilt in this run: use their saved summary
        if task not in metas and pool_meta_path(cfg, task).exists():
            metas[task] = json.loads(pool_meta_path(cfg, task).read_text())
            status.setdefault(task, "from saved .meta.json")

    banner("Summary")
    rows = []
    for task in cfg["tasks"]:
        m = metas.get(task)
        print(f"  {task:22s} {status.get(task, 'NOT BUILT'):24s}", end="")
        if m is None:
            print()
            continue
        a = m["available_per_class"]
        print(f" available class0 {a['0']:>6}  class1 {a['1']:>6}  max balanced {m['max_balanced_size']:>6}  "
              f"duplicates removed {m['dedupe']['duplicate_rows_removed']}, "
              f"conflicting texts {m['dedupe']['conflicting_texts']}")
        rows.append({"task": task, "display_name": display_name(cfg, task), "class0": a["0"], "class1": a["1"], "max_balanced_size": m["max_balanced_size"],
                     "duplicate_rows_removed": m["dedupe"]["duplicate_rows_removed"],
                     "conflicting_texts": m["dedupe"]["conflicting_texts"],
                     "conflicting_rows_removed": m["dedupe"]["conflicting_rows_removed"]})
    if rows:
        out = resolve_path(cfg["paths"]["results"]) / "tables" / "01b_data_summary.csv"
        out.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows).to_csv(out, index=False)
        print(f"  wrote {out}")

    all_ok = all(s == "OK" or s.startswith("from saved") for s in status.values())
    if len(rows) < len(cfg["tasks"]) or not all_ok:
        print("  N_min not computed: not every task has a pool (see FAILED / NOT BUILT above)")
        return 1
    n_min_task = min(rows, key=lambda r: r["max_balanced_size"])
    n_min = n_min_task["max_balanced_size"]
    print(f"\n  N_min = {n_min} per class ({n_min_task['task']}). Step 2 embeds class_rank < N_min of every pool.")
    print(f"  current config needs {per_class_total(cfg)} per class (train + val + test); "
          f"{n_min - per_class_total(cfg)} per class would remain unused at N_min.")
    return 0 if check_splits(cfg, cfg["tasks"]) else 1


if __name__ == "__main__":
    sys.exit(main())
