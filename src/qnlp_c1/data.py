"""Dedupe, pool files and balanced splits (Step 1b onward). Text cleaning lives in cleaning.py.

Pool format (one parquet per task, written by Step 1b): columns text, label (0/1), class_rank.
class_rank is the position of the example in its class after one shuffle with data_seed.
Splits are consecutive slices of that order (CLAUDE.md 3.1), so they are disjoint and
exactly balanced by construction, and changing the sizes never reshuffles anything.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from qnlp_c1.cleaning import normalize_whitespace

SPLITS = ("train", "val", "test")


class InsufficientDataError(ValueError):
    """A class has fewer examples than the requested train + val + test."""


def dedupe(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Whitespace-normalize, drop texts seen with conflicting labels (all copies), drop duplicates.

    Returns the deduplicated frame (text is the normalized text) and the counts removed.
    """
    assert {"text", "label"} <= set(df.columns), f"need text and label columns, got {list(df.columns)}"
    out = df.assign(text=df["text"].map(normalize_whitespace))
    n_labels = out.groupby("text")["label"].nunique()
    conflicting = set(n_labels[n_labels > 1].index)
    n_conflict_rows = int(out["text"].isin(conflicting).sum())
    out = out[~out["text"].isin(conflicting)]
    before = len(out)
    out = out.drop_duplicates("text").reset_index(drop=True)
    counts = {"rows_in": len(df), "conflicting_texts": len(conflicting),
              "conflicting_rows_removed": n_conflict_rows, "duplicate_rows_removed": before - len(out),
              "rows_out": len(out)}
    return out, counts


def max_balanced_size(df: pd.DataFrame) -> int:
    """Largest per-class size usable with exact balance: the smaller class count."""
    counts = df["label"].value_counts()
    return int(min(counts.get(0, 0), counts.get(1, 0)))


def add_class_rank(df: pd.DataFrame, seed: int) -> pd.DataFrame:
    """Shuffle each class once with `seed` and record each row's position as class_rank."""
    parts = []
    for label in (0, 1):
        part = df[df["label"] == label]
        order = np.random.default_rng([seed, label]).permutation(len(part))
        part = part.iloc[order].reset_index(drop=True)
        parts.append(part.assign(class_rank=np.arange(len(part))))
    return pd.concat(parts, ignore_index=True)


def split_sizes(cfg: dict) -> dict:
    s = cfg["split"]
    return {"train": s["train_per_class"], "val": s["val_per_class"], "test": s["test_per_class"]}


def check_availability(pool: pd.DataFrame, sizes: dict, task: str) -> None:
    needed = sum(sizes.values())
    for label in (0, 1):
        have = int((pool["label"] == label).sum())
        if have < needed:
            raise InsufficientDataError(
                f"task {task!r}, class {label}: {have} examples available, {needed} requested "
                f"(train {sizes['train']} + val {sizes['val']} + test {sizes['test']} per class). "
                "Sizes are NOT reduced automatically; choose smaller sizes for all tasks in the config.")


def pool_path(cfg: dict, task: str):
    from qnlp_c1.utils import resolve_path
    return resolve_path(cfg["paths"]["processed"]) / f"{task}_pool.parquet"


def pool_meta_path(cfg: dict, task: str):
    """Sidecar JSON written by Step 1b: counts, cleaning report, config snapshot, content hash."""
    return pool_path(cfg, task).with_suffix(".meta.json")


def pool_content_hash(pool: pd.DataFrame) -> str:
    """sha256 over (label, class_rank, text) rows: later steps use it to detect a changed pool."""
    import hashlib

    h = hashlib.sha256()
    for text, label, rank in zip(pool["text"], pool["label"], pool["class_rank"]):
        h.update(f"{int(label)}\t{int(rank)}\t{text}\n".encode("utf-8"))
    return h.hexdigest()


def read_pool_meta(cfg: dict, task: str) -> dict:
    import json

    path = pool_meta_path(cfg, task)
    if not path.exists():
        raise FileNotFoundError(f"{path} not found: run Step 1b (scripts/01b_prepare_data.py) first")
    return json.loads(path.read_text())


def n_min_from_meta(cfg: dict) -> tuple[int, str]:
    """N_min = the smallest maximum balanced size across cfg['tasks'], and the task that sets it."""
    sizes = {task: int(read_pool_meta(cfg, task)["max_balanced_size"]) for task in cfg["tasks"]}
    task = min(sizes, key=sizes.get)
    return sizes[task], task


def load_pool(cfg: dict, task: str) -> pd.DataFrame:
    path = pool_path(cfg, task)
    if not path.exists():
        raise FileNotFoundError(f"{path} not found: run Step 1b (scripts/01b_prepare_data.py) first")
    pool = pd.read_parquet(path)
    missing = {"text", "label", "class_rank"} - set(pool.columns)
    if missing:
        raise ValueError(f"{path} lacks columns {sorted(missing)}; rerun Step 1b")
    if set(pool["label"].unique()) != {0, 1}:
        raise ValueError(f"{path}: labels must be exactly {{0, 1}}, got {sorted(pool['label'].unique())}")
    return pool


def take_split(pool: pd.DataFrame, sizes: dict, split: str, task: str = "?") -> pd.DataFrame:
    """Rows of one split: class_rank in [start, start + size) for each class, with hard checks."""
    if split not in SPLITS:
        raise ValueError(f"split must be one of {SPLITS}, got {split!r}")
    check_availability(pool, sizes, task)
    start = {"train": 0, "val": sizes["train"], "test": sizes["train"] + sizes["val"]}[split]
    stop = start + sizes[split]
    out = pool[(pool["class_rank"] >= start) & (pool["class_rank"] < stop)]
    counts = out["label"].value_counts()
    for label in (0, 1):
        if int(counts.get(label, 0)) != sizes[split]:
            raise AssertionError(
                f"task {task!r}, split {split!r}: class {label} has {int(counts.get(label, 0))} rows, "
                f"expected exactly {sizes[split]}. The pool file may be corrupt; rerun Step 1b.")
    return out.reset_index(drop=True)
