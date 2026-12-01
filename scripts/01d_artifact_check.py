#!/usr/bin/env python
"""Step 1d: artifact check for every task (runs after Step 1b has written the pool files).

Per task, using the TRAIN split only for fitting (validation split for accuracy):
  - logistic regression on bag-of-words: the most predictive words for each class;
  - text-length-only baseline (whitespace word count), warning above the configured accuracy;
  - provenance warnings for top words: hand-written watchlist (agencies, publishers, Enron
    tokens, formatting tags), proper-noun heuristic (word mostly capitalized mid-sentence),
    and pure numbers (often formatting codes such as '39');
  - tracked words (config artifact_check.tracked_words), e.g. 'reuters' for AG News and
    'enron' / 'ect' / the placeholders for Enron-Spam: are they still predictive after cleaning?

The warnings are heuristics for a human to review, not proof of an artifact. Nothing here
changes the data.

Run from the project root:
    python -u scripts/01d_artifact_check.py 2>&1 | tee results/logs/01d_artifact_check.log
"""
from __future__ import annotations

import argparse
import re
import sys
import traceback

import numpy as np
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression

from qnlp_c1.config import display_name, load_config
from qnlp_c1.cleaning import word_count
from qnlp_c1.data import load_pool, split_sizes, take_split

TOKEN_RE = re.compile(r"\w+")


def proper_noun_shares(texts, words: set[str]) -> tuple[dict, float]:
    """For each word: share of its mid-sentence occurrences that start with a capital letter.

    Mid-sentence = not the first token of the text and not right after '.', '!', '?' or a newline.
    Also returns the share of uppercase letters in tokens that are not ALL-CAPS (so placeholders
    such as URL or COMPANY do not count): if it is ~0 the source is lowercased and the
    heuristic cannot work.
    """
    cap, total = dict.fromkeys(words, 0), dict.fromkeys(words, 0)
    n_upper = n_alpha = 0
    for text in texts:
        text = str(text)
        prev_end = None
        for m in TOKEN_RE.finditer(text):
            token = m.group(0)
            if not token.isupper():
                n_upper += sum(ch.isupper() for ch in token)
                n_alpha += sum(ch.isalpha() for ch in token)
            low = token.lower()
            if low in total:
                gap = text[prev_end:m.start()] if prev_end is not None else None
                sentence_start = gap is None or bool(re.search(r"[.!?\n]", gap))
                if not sentence_start:
                    total[low] += 1
                    cap[low] += token[0].isupper()
            prev_end = m.end()
    shares = {w: (cap[w] / total[w] if total[w] else float("nan")) for w in words}
    return shares, (n_upper / n_alpha if n_alpha else 0.0)


def check_task(cfg: dict, task: str) -> list[str]:
    acfg = cfg["artifact_check"]
    names = cfg["datasets"][task]["class_names"]
    sizes = split_sizes(cfg)
    pool = load_pool(cfg, task)
    train = take_split(pool, sizes, "train", task)
    val = take_split(pool, sizes, "val", task)
    print(f"  train {len(train)} rows, val {len(val)} rows (sizes from config: {sizes})")

    # Bag of words, fitted on train only.
    # Enron-Spam is lowercased at the source; keeping case there keeps the placeholders
    # (URL, EMAIL, COMPANY, YEAR) apart from ordinary words such as "company".
    lowercase = bool(acfg["lowercase"].get(task, acfg["lowercase"]["default"]))
    vec = CountVectorizer(lowercase=lowercase, min_df=acfg["min_df"])
    X_train = vec.fit_transform(train["text"])
    X_val = vec.transform(val["text"])
    bow = LogisticRegression(C=acfg["lr_C"], max_iter=5000).fit(X_train, train["label"])
    bow_acc = float(bow.score(X_val, val["label"]))

    # Length-only baseline (whitespace word count, log-scaled), fitted on train only.
    len_train = np.log1p(train["text"].map(word_count).to_numpy()).reshape(-1, 1)
    len_val = np.log1p(val["text"].map(word_count).to_numpy()).reshape(-1, 1)
    len_acc = float(LogisticRegression().fit(len_train, train["label"]).score(len_val, val["label"]))

    print(f"  validation accuracy, bag-of-words LR (C={acfg['lr_C']}, lowercase={lowercase}, "
          f"vocabulary {X_train.shape[1]}): {bow_acc:.3f}")
    print(f"  validation accuracy, text-length-only LR: {len_acc:.3f}")
    warnings = []
    if len_acc > acfg["length_baseline_warn_acc"]:
        warnings.append(f"length-only baseline {len_acc:.3f} > {acfg['length_baseline_warn_acc']} (probable artifact)")

    vocab = vec.get_feature_names_out()
    coef = bow.coef_.ravel()  # positive -> class 1
    y = train["label"].to_numpy()
    df1 = np.asarray((X_train[y == 1] > 0).mean(axis=0)).ravel()
    df0 = np.asarray((X_train[y == 0] > 0).mean(axis=0)).ravel()
    top = acfg["top_words"]
    order1 = np.argsort(-coef)[:top]
    order0 = np.argsort(coef)[:top]
    top_words = {vocab[i].lower() for i in np.concatenate([order1, order0])}
    shares, upper_share = proper_noun_shares(train["text"], top_words)
    use_caps = upper_share >= 0.01
    if not use_caps:
        print(f"  note: only {upper_share:.2%} of letters are uppercase (lowercased source); "
              "the proper-noun heuristic is skipped for this task")
    watch = {w.lower() for w in acfg["provenance_watchlist"]}

    for label, order in ((1, order1), (0, order0)):
        print(f"\n  top {top} words predicting class {label} ({names[label]}):")
        print(f"    {'word':20s} {'coef':>7s} {'in class1':>9s} {'in class0':>9s}  flags")
        for i in order:
            w = vocab[i]
            flags = []
            if w.lower() in watch:
                flags.append("watchlist")
            share = shares[w.lower()]
            if use_caps and not np.isnan(share) and share >= acfg["proper_noun_share"]:
                flags.append(f"proper noun? ({share:.0%} capitalized mid-sentence)")
            if w.isdigit():
                flags.append("number/code")
            print(f"    {w:20s} {coef[i]:+7.2f} {df1[i]:9.3f} {df0[i]:9.3f}  {'; '.join(flags)}")
            if flags:
                warnings.append(f"top word for class {label} {w!r}: {'; '.join(flags)}")

    warnings += tracked_words(acfg, task, vocab, coef, df1, df0, names)
    return warnings


def tracked_words(acfg: dict, task: str, vocab, coef, df1, df0, names: dict) -> list[str]:
    """Rank of each tracked word among the words predicting class 1 and class 0 (1 = strongest).

    A tracked word in the top `top_words` of either class is STRONG: report it to the user;
    do not clean further without asking (decided 2026-10-28).
    """
    words = acfg["tracked_words"].get(task) or []
    if not words:
        return []
    top = acfg["top_words"]
    index = {w: i for i, w in enumerate(vocab)}
    rank1 = np.empty(len(coef), dtype=int)
    rank1[np.argsort(-coef)] = np.arange(1, len(coef) + 1)
    rank0 = len(coef) + 1 - rank1
    print(f"\n  tracked words (artifact_check.tracked_words; rank 1 = most predictive; vocabulary {len(vocab)}):")
    print(f"    {'word':14s} {'coef':>7s} {'rank ' + names[1]:>14s} {'rank ' + names[0]:>14s} "
          f"{'in ' + names[1]:>10s} {'in ' + names[0]:>10s}  verdict")
    out = []
    for w in words:
        key = w if w in index else (w.lower() if w.lower() in index else None)
        if key is None:
            print(f"    {w:14s} {'':>7s} {'-':>14s} {'-':>14s} {'-':>10s} {'-':>10s}  absent (or below min_df)")
            continue
        i = index[key]
        strong = rank1[i] <= top or rank0[i] <= top
        side = names[1] if coef[i] > 0 else names[0]
        verdict = f"STRONG (top {top} for {side})" if strong else "not in the top lists"
        print(f"    {key:14s} {coef[i]:+7.2f} {rank1[i]:>14d} {rank0[i]:>14d} {df1[i]:10.3f} {df0[i]:10.3f}  {verdict}")
        if strong:
            out.append(f"tracked word {key!r} is still STRONG (top {top} for {side}); ask before cleaning further")
    return out


def main(argv=None) -> int:
    cfg = load_config()
    parser = argparse.ArgumentParser(description="Step 1d: artifact check.")
    parser.add_argument("--tasks", nargs="+", default=cfg["tasks"])
    args = parser.parse_args(argv)

    all_warnings, status = {}, {}
    for task in args.tasks:
        print("\n" + "=" * 78 + f"\nTask: {task} = {display_name(cfg, task)}\n" + "=" * 78)
        try:
            all_warnings[task] = check_task(cfg, task)
            status[task] = "OK"
        except Exception as exc:
            traceback.print_exc(file=sys.stdout)
            status[task] = f"FAILED: {type(exc).__name__}: {exc}"

    print("\n" + "=" * 78 + "\nWarnings to review (heuristics, not verdicts)\n" + "=" * 78)
    for task in args.tasks:
        print(f"  {display_name(cfg, task)}: {status[task]}")
        for w in all_warnings.get(task, []):
            print(f"    WARNING {w}")
        if status[task] == "OK" and not all_warnings.get(task):
            print("    no warnings")
    return 0 if all(s == "OK" for s in status.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
