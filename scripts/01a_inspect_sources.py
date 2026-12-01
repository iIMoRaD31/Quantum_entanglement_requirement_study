#!/usr/bin/env python
"""Step 1a: inspect the four raw data sources before any loader is written.

For each source this prints: columns/features, label values and counts, split sizes,
text-length statistics, a formatting check (entities, HTML tags, URLs, email addresses),
a source-marker check (parenthesized tags and "X -" prefixes, which reveal news agencies
or publishers), dedupe counts with the agreed procedure, the maximum balanced size, a quick
look at the words that differ most between classes, and example texts. Task-specific
previews: the AG News entity fix and the Enron-Spam cleaning.

It writes nothing to data/. It decides nothing: the output is read before Step 1b.

Run from the project root:
    python -u scripts/01a_inspect_sources.py 2>&1 | tee results/logs/01a_inspect_sources.log
Only some sources:
    python -u scripts/01a_inspect_sources.py --only enron_spam ag_business_scitech
"""
from __future__ import annotations

import argparse
import csv
import io
import platform
import re
import sys
import traceback
import zipfile
from collections import Counter
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

from qnlp_c1.config import load_config, per_class_total
from qnlp_c1.cleaning import (EMAIL_RE, URL_RE, clean_email_text, fix_broken_entities,
                              join_subject_message, normalize_whitespace, word_count)
from qnlp_c1.data import dedupe, max_balanced_size
from qnlp_c1.utils import resolve_path

N_EXAMPLES = 3            # example texts printed per class
EXAMPLE_CHARS = 300       # examples are cut to this many characters
RAW_EXAMPLE_CHARS = 700   # raw (unnormalized) email examples
TOKEN_CHECK_MAX_CHARS = 2000
TOP_TOKENS = 15
TOP_MARKERS = 12

FORMAT_PATTERNS = {
    "broken numeric entity (e.g. #39;)": re.compile(r"&?#\d{2,4};"),
    "named entity (quot; amp; lt; gt; nbsp;)": re.compile(r"&?\b(?:quot|amp|lt|gt|apos|nbsp);"),
    "HTML tag": re.compile(r"<\s*/?\s*[a-zA-Z][^<>]{0,80}>"),
    "URL (http:// or www.)": URL_RE,
    "email address": EMAIL_RE,
    "tokenized URL leftover ('http : / /', 'www . x')": re.compile(r"\bhttps?\s+:\s*/|\bwww\s+\.\s*\w", re.I),
    "tokenized email leftover ('name @ domain')": re.compile(r"\w\s+@\s+\w"),
}
PAREN_RE = re.compile(r"\(([^()]{1,30})\)")
DASH_PREFIX_RE = re.compile(r"(\S+(?:\s+\S+){0,2})\s+--?\s")  # up to 3 words before the first " - "


# --------------------------------------------------------------------------- printing helpers

def banner(title: str) -> None:
    print("\n" + "=" * 78)
    print(title)
    print("=" * 78)


def section(title: str) -> None:
    print(f"\n--- {title}")


def snippet(text: str, chars: int = EXAMPLE_CHARS) -> str:
    t = normalize_whitespace(text)
    return t[:chars] + ("..." if len(t) > chars else "")


def length_stats(texts, prefix: str = "") -> None:
    """Whitespace word counts and character counts (tokenizer-independent)."""
    if len(texts) == 0:
        print(f"  {prefix}no texts")
        return
    words = np.array([word_count(t) for t in texts])
    chars = np.array([len(str(t)) for t in texts])
    for name, arr in (("words", words), ("chars", chars)):
        p = np.percentile(arr, [0, 5, 50, 95, 100])
        print(f"  {prefix}{name}: min={p[0]:.0f} p5={p[1]:.0f} median={p[2]:.0f} "
              f"mean={arr.mean():.1f} p95={p[3]:.0f} max={p[4]:.0f}")


def label_counts(labels, names: dict | None = None, indent: str = "  ") -> None:
    counts = pd.Series(list(labels), dtype=object).value_counts(dropna=False)
    for value, count in sorted(counts.items(), key=lambda kv: str(kv[0])):
        name = f" ({names[value]})" if names and value in names else ""
        print(f"{indent}{value!r}{name}: {count}")


def cross_split_overlap(split_texts: dict) -> None:
    if len(split_texts) < 2:
        print("  (single split: nothing to compare)")
        return
    sets = {name: set(map(normalize_whitespace, texts)) for name, texts in split_texts.items()}
    for a, b in combinations(sets, 2):
        print(f"  {a} & {b}: {len(sets[a] & sets[b])} shared whitespace-normalized texts")


def report_raw_splits(split_texts: dict, split_labels: dict, raw_names: dict | None = None) -> None:
    section("Split sizes and raw label counts")
    for split, texts in split_texts.items():
        print(f"  {split}: {len(texts)} rows")
        label_counts(split_labels[split], raw_names, indent="    ")
    section("Text length per split (whitespace words / characters)")
    for split, texts in split_texts.items():
        length_stats(texts, prefix=f"{split}: ")
    section("Cross-split overlap")
    cross_split_overlap(split_texts)


# --------------------------------------------------------------------------- checks on the binary view

def binary_view(split_texts: dict, split_labels: dict, binary_map: dict):
    """Pool all splits and map labels to 0/1; unmapped labels are dropped and counted."""
    texts, y, dropped = [], [], Counter()
    for split, split_t in split_texts.items():
        for text, raw in zip(split_t, split_labels[split]):
            b = binary_map.get(raw)
            if b is None:
                dropped[raw] += 1
                continue
            texts.append(text)
            y.append(b)
    return texts, np.asarray(y, dtype=int), dropped


def formatting_check(texts, y) -> None:
    """Share of texts per class containing each formatting pattern, with one example each."""
    y = np.asarray(y)
    for name, pattern in FORMAT_PATTERNS.items():
        hits = np.array([bool(pattern.search(str(t))) for t in texts])
        f0, f1 = hits[y == 0].mean(), hits[y == 1].mean()
        line = f"  {name:50s} class0={f0:6.1%} class1={f1:6.1%}"
        if hits.any():
            t = str(texts[int(np.flatnonzero(hits)[0])])
            m = pattern.search(t)
            context = normalize_whitespace(t[max(0, m.start() - 40): m.end() + 40])
            line += f"   e.g. ...{context}..."
        print(line)


def source_marker_check(texts, y, class_names: dict) -> None:
    """Most common '(...)' strings and words before the first ' - ' per class, with examples.

    News text often carries agency or publisher markers like 'NEW YORK (Reuters) -'. A marker
    that is much more common in one class is a provenance artifact candidate.
    """
    y = np.asarray(y)
    for label in (0, 1):
        idx = np.flatnonzero(y == label)
        paren = Counter()
        dash = Counter()
        for i in idx:
            t = str(texts[i])
            paren.update(set(PAREN_RE.findall(t)))
            m = DASH_PREFIX_RE.search(t[:200])
            if m:
                dash[m.group(1)] += 1
        n = max(len(idx), 1)
        print(f"  class {label} ({class_names.get(label, '?')}):")
        print("    most common '(...)': " + (", ".join(f"{k!r} {v / n:.1%}" for k, v in paren.most_common(TOP_MARKERS)) or "none"))
        print("    most common text before first ' - ': "
              + (", ".join(f"{k!r} {v / n:.1%}" for k, v in dash.most_common(TOP_MARKERS)) or "none"))
        if paren:
            marker = paren.most_common(1)[0][0]
            examples = [i for i in idx if f"({marker})" in str(texts[i])][:N_EXAMPLES]
            print(f"    examples containing '({marker})':")
            for i in examples:
                print(f"      {snippet(texts[i], 200)}")


def discriminative_tokens(texts, y) -> None:
    """Quick look only (document frequencies). The real check is Step 1d on the train split."""
    from sklearn.feature_extraction.text import CountVectorizer

    y = np.asarray(y)
    vec = CountVectorizer(binary=True, lowercase=True, min_df=5, max_features=50_000)
    X = vec.fit_transform([str(t)[:TOKEN_CHECK_MAX_CHARS] for t in texts])
    frac1 = np.asarray(X[y == 1].mean(axis=0)).ravel()
    frac0 = np.asarray(X[y == 0].mean(axis=0)).ravel()
    diff = frac1 - frac0
    vocab = vec.get_feature_names_out()
    print("  words whose presence differs most between classes (fraction of texts containing the word):")
    for i in np.argsort(-np.abs(diff))[:TOP_TOKENS]:
        print(f"    {vocab[i]!r:24s} class1={frac1[i]:.3f}  class0={frac0[i]:.3f}  diff={diff[i]:+.3f}")


def show_examples(texts, y, class_names: dict, seed: int = 0) -> None:
    rng = np.random.default_rng(seed)
    y = np.asarray(y)
    for c in (0, 1):
        idx = np.flatnonzero(y == c)
        for i in rng.choice(idx, size=min(N_EXAMPLES, len(idx)), replace=False):
            print(f"  [class {c} {class_names.get(c, '?')}] {snippet(texts[i])}")


def report_binary_task(cfg: dict, task: str, split_texts: dict, split_labels: dict) -> int:
    """Report the pooled 0/1 task; returns the maximum balanced size after dedupe."""
    dcfg = cfg["datasets"][task]
    names = dcfg["class_names"]
    texts, y, dropped = binary_view(split_texts, split_labels, dcfg["binary_map"])

    section(f"Binary view: all labeled splits pooled, binary_map {dcfg['binary_map']}")
    print(f"  dropped (raw label not in binary_map): {dict(dropped) or 'none'}")
    label_counts(y.tolist(), names)
    assert set(y.tolist()) == {0, 1}, f"binary view must contain both classes, got {set(y.tolist())}"

    section("Text length per class")
    for c in (0, 1):
        length_stats([t for t, l in zip(texts, y) if l == c], prefix=f"class {c}: ")
    section("Formatting check (share of texts per class)")
    formatting_check(texts, y)
    section("Source-marker check (provenance candidates)")
    source_marker_check(texts, y, names)

    section("Dedupe (agreed procedure: whitespace-normalize, drop conflicting texts, drop duplicates)")
    deduped, counts = dedupe(pd.DataFrame({"text": texts, "label": y}))
    print(f"  rows in: {counts['rows_in']}")
    print(f"  conflicting-label texts: {counts['conflicting_texts']} "
          f"({counts['conflicting_rows_removed']} rows removed)")
    print(f"  duplicate rows removed: {counts['duplicate_rows_removed']}")
    for c in (0, 1):
        print(f"  class {c} ({names[c]}) after dedupe: {int((deduped['label'] == c).sum())}")
    max_bal = max_balanced_size(deduped)
    needed = per_class_total(cfg)
    print(f"  MAXIMUM BALANCED SIZE per class: {max_bal} "
          f"(current config needs {needed}: {'OK' if max_bal >= needed else 'SHORT'})")

    section("Quick look: words that differ most between classes")
    discriminative_tokens(deduped["text"].tolist(), deduped["label"].to_numpy())
    section("Examples")
    show_examples(texts, y, names)
    return max_bal


# --------------------------------------------------------------------------- Hugging Face helpers

def load_hf(attempts: list[dict]):
    """Try each {id, ...options} in order; return the first DatasetDict that loads.

    We never pass trust_remote_code=True: that would run code downloaded from the Hub.
    """
    try:
        import datasets
    except ImportError as exc:
        raise RuntimeError("the 'datasets' package is not installed") from exc
    failed = []
    for attempt in attempts:
        options = dict(attempt)
        ds_id = options.pop("id")
        try:
            ds = datasets.load_dataset(ds_id, **options)
        except Exception as exc:  # report and try the next attempt
            msg = str(exc).strip().splitlines()[0] if str(exc).strip() else ""
            print(f"  could not load {ds_id!r} {options}: {type(exc).__name__}: {msg[:300]}")
            failed.append(ds_id)
            continue
        print(f"  loaded HF dataset {ds_id!r} {options}")
        return ds
    raise RuntimeError(f"all Hugging Face attempts failed: {failed}")


def require_columns(ds, fields: list[str]) -> None:
    """Fail with the real column names if any expected field is missing in any split."""
    for name, split in ds.items():
        missing = [f for f in fields if f not in split.column_names]
        if missing:
            raise KeyError(f"split {name!r} lacks expected columns {missing}; its columns are "
                           f"{split.column_names}. Update the field names in configs/default.yaml.")


def hf_splits(ds, text_field: str, label_field: str):
    """Return ({split: texts}, {split: labels}, label names or None)."""
    print(f"  splits: {list(ds.keys())}")
    first = next(iter(ds.values()))
    print(f"  features: {first.features}")
    require_columns(ds, [text_field, label_field])
    split_texts = {name: list(split[text_field]) for name, split in ds.items()}
    split_labels = {name: list(split[label_field]) for name, split in ds.items()}
    names = getattr(first.features[label_field], "names", None)  # set only for ClassLabel features
    return split_texts, split_labels, names


# --------------------------------------------------------------------------- per-source inspectors

def inspect_ag(cfg: dict) -> int:
    task = "ag_business_scitech"
    dcfg = cfg["datasets"][task]
    ds = load_hf(dcfg["hf_attempts"])
    texts, labels, names = hf_splits(ds, dcfg["text_field"], dcfg["label_field"])
    raw_names = dict(enumerate(names)) if names else None
    print(f"  label names: {names}")
    report_raw_splits(texts, labels, raw_names)

    section("Check: source labels kept for Business vs Sci/Tech")
    for raw, b in dcfg["binary_map"].items():
        actual = raw_names.get(raw) if raw_names else "<no ClassLabel names>"
        expected = dcfg["class_names"][b]
        status = "OK" if actual == expected else "MISMATCH"
        print(f"  source label {raw!r} -> {b}: dataset name {actual!r}, config expects {expected!r} -> {status}")

    section("Broken-entity check BEFORE the fix (kept classes only)")
    btexts, by, _ = binary_view(texts, labels, dcfg["binary_map"])
    formatting_check(btexts, by)
    changed = [i for i, t in enumerate(btexts) if fix_broken_entities(t) != t]
    by_class = Counter(int(by[i]) for i in changed)
    print(f"  texts changed by fix_broken_entities: {len(changed)} "
          f"(class 0: {by_class.get(0, 0)}, class 1: {by_class.get(1, 0)})")
    for i in changed[:N_EXAMPLES]:
        print(f"    before: {snippet(btexts[i], 200)}")
        print(f"    after:  {snippet(fix_broken_entities(btexts[i]), 200)}")
    if dcfg["cleaning"]["fix_broken_entities"] and changed:
        print("  fix_broken_entities is ON in the config: the report below uses fixed texts.")
        texts = {s: [fix_broken_entities(t) for t in ts] for s, ts in texts.items()}
    return report_binary_task(cfg, task, texts, labels)


def inspect_sst2(cfg: dict) -> int:
    dcfg = cfg["datasets"]["sst2"]
    ds = load_hf(dcfg["hf_attempts"])
    texts, labels, names = hf_splits(ds, dcfg["text_field"], dcfg["label_field"])
    raw_names = dict(enumerate(names)) if names else None
    report_raw_splits(texts, labels, raw_names)

    first = next(iter(ds.values()))
    if "label_text" in first.column_names:  # shows which integer means positive
        section("label vs label_text (all splits pooled)")
        all_labels = [l for s in ds.values() for l in s[dcfg["label_field"]]]
        all_label_text = [l for s in ds.values() for l in s["label_text"]]
        print(pd.crosstab(pd.Series(all_labels, name="label"),
                          pd.Series(all_label_text, name="label_text")).to_string())

    section("Sentence-level verification (CLAUDE.md 3.1)")
    tol = dcfg["size_tolerance"]
    checks = []
    for split, n_expected in dcfg["expected_sizes"].items():
        present = split in texts
        checks.append((f"split {split!r} present", present))
        if not present:
            continue
        n = len(texts[split])
        checks.append((f"split {split!r} has {n} rows, within {tol:.0%} of ~{n_expected}",
                       abs(n - n_expected) <= tol * n_expected))
        values = set(labels[split])
        checks.append((f"split {split!r} labels {sorted(values)} are exactly {{0, 1}}", values == {0, 1}))
    for desc, ok in checks:
        print(f"  [{'PASS' if ok else 'FAIL'}] {desc}")
    verdict = "ALL CHECKS PASSED" if all(ok for _, ok in checks) else "SOME CHECKS FAILED: do not use yet"
    print(f"  SST-2 sentence-level verdict: {verdict}")
    return report_binary_task(cfg, "sst2", texts, labels)


def inspect_enron_spam(cfg: dict) -> int:
    task = "enron_spam"
    dcfg = cfg["datasets"][task]
    ds = load_hf(dcfg["hf_attempts"])
    first = next(iter(ds.values()))
    print(f"  splits and sizes: {{{', '.join(f'{k}: {v.num_rows}' for k, v in ds.items())}}}")
    print(f"  columns: {first.column_names}")
    print(f"  features: {first.features}")
    sf, mf, lf = dcfg["subject_field"], dcfg["message_field"], dcfg["label_field"]
    require_columns(ds, [sf, mf, lf])
    others = [c for c in first.column_names if c not in (sf, mf, lf, dcfg.get("label_text_field"))]
    print(f"  columns never used as model input: {others}")

    names = getattr(first.features[lf], "names", None)
    raw_names = dict(enumerate(names)) if names else None
    print(f"  ClassLabel names: {names}")

    section("Missing or empty subject / message per split")
    texts, labels = {}, {}
    for split_name, split in ds.items():
        subjects, messages = list(split[sf]), list(split[mf])
        empty_s = sum(1 for s in subjects if s is None or not str(s).strip())
        empty_m = sum(1 for m in messages if m is None or not str(m).strip())
        print(f"  {split_name}: empty/missing subject {empty_s}, empty/missing message {empty_m}")
        texts[split_name] = [join_subject_message(s, m) for s, m in zip(subjects, messages)]
        labels[split_name] = list(split[lf])
    report_raw_splits(texts, labels, raw_names)

    section("Evidence for the label encoding (config assumes " + str(dcfg["class_names"]) + ")")
    ltf = dcfg.get("label_text_field")
    if ltf and ltf in first.column_names:
        all_labels = [l for s in ds.values() for l in s[lf]]
        all_text = [l for s in ds.values() for l in s[ltf]]
        print(pd.crosstab(pd.Series(all_labels, name=lf), pd.Series(all_text, name=ltf)).to_string())
        for raw, b in dcfg["binary_map"].items():
            seen = {str(t).strip().lower() for l, t in zip(all_labels, all_text) if l == raw}
            expected = str(dcfg["class_names"][b]).lower()
            status = "OK" if seen == {expected} else "MISMATCH: fix binary_map/class_names"
            print(f"  raw label {raw!r} -> {b} ({expected}): {ltf} values {sorted(seen)} -> {status}")
    elif raw_names:
        print(f"  no {ltf!r} column; ClassLabel names {raw_names} are the evidence")
    else:
        print(f"  WARNING: no {ltf!r} column and no ClassLabel names: the label meaning cannot be "
              "confirmed from the data. Read the examples below before we rely on it.")

    section("Raw examples (subject + newline + message, unnormalized, first chars)")
    pooled = [(t, l) for s in texts for t, l in zip(texts[s], labels[s])]
    rng = np.random.default_rng(0)
    for i in rng.choice(len(pooled), size=min(N_EXAMPLES, len(pooled)), replace=False):
        t, l = pooled[i]
        print(f"  [raw label {l!r}] {t[:RAW_EXAMPLE_CHARS]!r}")

    section("Cleaning preview (config datasets.enron_spam.cleaning)")
    ccfg = dcfg["cleaning"]
    print(f"  settings: {ccfg}")
    clean_texts, clean_labels = {}, {}
    url_hits = email_hits = 0
    before, after = Counter(), Counter()
    for split_name in texts:
        kept_t, kept_l = [], []
        for t, l in zip(texts[split_name], labels[split_name]):
            url_hits += len(URL_RE.findall(t))
            email_hits += len(EMAIL_RE.findall(t))
            c = clean_email_text(t, ccfg)
            before[l] += 1
            if word_count(c) >= ccfg["min_words"]:
                kept_t.append(c)
                kept_l.append(l)
                after[l] += 1
        clean_texts[split_name], clean_labels[split_name] = kept_t, kept_l
    print(f"  URLs replaced: {url_hits}; email addresses replaced: {email_hits}")
    for l in sorted(before, key=str):
        print(f"  raw label {l!r}: {before[l]} emails, {after[l]} kept with >= {ccfg['min_words']} words "
              f"({before[l] - after[l]} dropped)")
    print("  (check the formatting section below for tokenized URL/email leftovers the patterns miss)")
    return report_binary_task(cfg, task, clean_texts, clean_labels)


# ASSUMPTION: column order of the LIAR TSVs from the dataset README (Wang 2017); verified in
# the earlier Step 1a run. Only `label` and `statement` are used.
LIAR_TSV_COLUMNS = [
    "id", "label", "statement", "subject", "speaker", "speaker_job", "state", "party",
    "barely_true_count", "false_count", "half_true_count", "mostly_true_count",
    "pants_on_fire_count", "context",
]
LIAR_SPLIT_FILES = {"train": "train.tsv", "validation": "valid.tsv", "test": "test.tsv"}


def _read_liar_tsv(handle) -> pd.DataFrame:
    # QUOTE_NONE: statements contain quote characters that are not CSV quoting.
    return pd.read_csv(handle, sep="\t", header=None, quoting=csv.QUOTE_NONE,
                       dtype=str, keep_default_na=False)


def read_liar_local(local_dir: Path):
    zip_path = local_dir / "liar_dataset.zip"
    frames = {}
    for split, fname in LIAR_SPLIT_FILES.items():
        tsv = local_dir / fname
        if tsv.exists():
            frames[split] = _read_liar_tsv(tsv)
        elif zip_path.exists():
            with zipfile.ZipFile(zip_path) as zf:  # read in memory, nothing is extracted
                members = [m for m in zf.namelist() if m == fname or m.endswith("/" + fname)]
                if not members:
                    raise FileNotFoundError(f"{fname} not in {zip_path}; members: {zf.namelist()}")
                with zf.open(members[0]) as fh:
                    frames[split] = _read_liar_tsv(io.TextIOWrapper(fh, encoding="utf-8", errors="replace"))
        else:
            raise FileNotFoundError(
                f"no {fname} or liar_dataset.zip in {local_dir}. Download the zip by hand from "
                "https://www.cs.ucsb.edu/~william/data/liar_dataset.zip into that folder.")
    texts, labels = {}, {}
    for split, df in frames.items():
        if df.shape[1] != len(LIAR_TSV_COLUMNS):
            raise ValueError(f"{split}: expected {len(LIAR_TSV_COLUMNS)} columns, got {df.shape[1]}")
        df.columns = LIAR_TSV_COLUMNS
        texts[split] = df["statement"].tolist()
        labels[split] = df["label"].str.strip().tolist()
    print(f"  read LIAR from {local_dir}: " + ", ".join(f"{s} {len(t)}" for s, t in texts.items()))
    return texts, labels


def inspect_liar(cfg: dict) -> int:
    dcfg = cfg["datasets"]["liar"]
    try:
        ds = load_hf(dcfg["hf_attempts"])
        texts, int_labels, names = hf_splits(ds, dcfg["text_field"], dcfg["label_field"])
        if not names:
            raise RuntimeError("HF LIAR label feature has no class names; cannot map to truth labels")
        labels = {s: [names[i] for i in v] for s, v in int_labels.items()}
    except Exception as exc:
        print(f"  Hugging Face route failed ({type(exc).__name__}); using local files.")
        texts, labels = read_liar_local(resolve_path(dcfg["local_dir"]))
    report_raw_splits(texts, labels)
    uncovered = {l for split in labels.values() for l in split} - set(dcfg["binary_map"])
    print(f"\n  raw labels not in binary_map: {sorted(uncovered) or 'none'}")
    return report_binary_task(cfg, "liar", texts, labels)


INSPECTORS = {
    "ag_business_scitech": inspect_ag,
    "sst2": inspect_sst2,
    "enron_spam": inspect_enron_spam,
    "liar": inspect_liar,
}


# --------------------------------------------------------------------------- main

def print_environment() -> None:
    banner("Environment")
    print(f"  python {platform.python_version()} on {platform.platform()}")
    for module in ("numpy", "pandas", "sklearn", "datasets", "pyarrow"):
        try:
            mod = __import__(module)
            print(f"  {module} {getattr(mod, '__version__', '?')}")
        except ImportError:
            print(f"  {module}: NOT INSTALLED")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Step 1a: inspect raw data sources.")
    parser.add_argument("--config", default=None, help="path to a YAML config (default: configs/default.yaml)")
    parser.add_argument("--only", nargs="+", choices=list(INSPECTORS), default=list(INSPECTORS))
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    unknown = set(cfg["tasks"]) - set(INSPECTORS)
    if unknown:
        raise SystemExit(f"config tasks without an inspector: {sorted(unknown)}")
    print_environment()
    print(f"  examples needed per class (train + val + test, current config): {per_class_total(cfg)}")

    status, max_bal = {}, {}
    for name in args.only:
        banner(f"Source: {name}")
        try:
            max_bal[name] = INSPECTORS[name](cfg)
            status[name] = "OK"
        except Exception as exc:  # keep going so one broken source does not hide the others
            traceback.print_exc(file=sys.stdout)
            first_line = str(exc).splitlines()[0][:200] if str(exc) else ""
            status[name] = f"FAILED: {type(exc).__name__}: {first_line}"

    banner("Summary")
    for name, s in status.items():
        print(f"  {name:22s} {s:10s} max balanced size per class: {max_bal.get(name, '-')}")
    in_tasks = {t: max_bal[t] for t in cfg["tasks"] if t in max_bal}
    if len(in_tasks) == len(cfg["tasks"]):
        task_min = min(in_tasks, key=in_tasks.get)
        print(f"  provisional N_min (before Step 1b's final processing): {in_tasks[task_min]} per class ({task_min})")
    else:
        print("  N_min not computed: not every task in the config was inspected successfully")
    return 0 if all(s == "OK" for s in status.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
