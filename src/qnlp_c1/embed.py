"""Step 2: frozen sentence embeddings of the pool files (CLAUDE.md 3.2), cached and resumable.

What is embedded: for every task, the rows with class_rank < N_min in each class (N_min = the
smallest maximum balanced size across tasks, read from the Step 1b .meta.json files). Every
split size the user can choose fits inside that, so choosing sizes never needs new embeddings.

The embedder is used exactly as the model outputs it: all-mpnet-base-v2 already does mean
pooling and L2 normalization inside its pipeline, so nothing is re-pooled or re-normalized here.
The norms are checked instead.

Cache layout, under data/embeddings/<embedder name with '/' replaced by '__'>/:
  {task}_parts/c{label}_r{start:06d}.npy  one part = up to chunk_size consecutive class ranks of one class
  {task}_parts/parts.json                 what the parts were made from (pool hash, model, max length, chunk)
  {task}_pool.npy                         float32 [rows, dim], rows ordered by (label, class_rank)
  {task}_pool_rows.parquet                label, class_rank, text_sha1 of every row of the .npy
  {task}_pool.embed.json                  summary: shape, norms, pool hash, settings
The parts are the resumable cache: a stopped run continues with the missing parts. If the pool
or the embedder settings change, the old parts are stale and are deleted, then re-made.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
from typing import Callable

import numpy as np
import pandas as pd

from qnlp_c1.config import max_seq_length
from qnlp_c1.data import load_pool, pool_content_hash, read_pool_meta
from qnlp_c1.utils import resolve_path

Encoder = Callable[[list], np.ndarray]


def embedding_dir(cfg: dict):
    return resolve_path(cfg["paths"]["embeddings"]) / cfg["embedder"]["name"].replace("/", "__")


def text_sha1(text: str) -> str:
    return hashlib.sha1(str(text).encode("utf-8")).hexdigest()


def select_rows(pool: pd.DataFrame, n_per_class: int, task: str = "?") -> pd.DataFrame:
    """Rows with class_rank < n_per_class, ordered by (label, class_rank); exactly n per class."""
    rows = pool[pool["class_rank"] < n_per_class].sort_values(["label", "class_rank"]).reset_index(drop=True)
    for label in (0, 1):
        ranks = rows.loc[rows["label"] == label, "class_rank"].tolist()
        if ranks != list(range(n_per_class)):
            raise ValueError(f"{task}: class {label} needs class_rank 0..{n_per_class - 1}, "
                             f"the pool has {len(ranks)} such rows. Rerun Step 1b.")
    return rows


def plan_parts(n_per_class: int, chunk_size: int) -> list[tuple[int, int, int]]:
    """(label, start, stop) of every part, label 0 first, ranks ascending (= the row order)."""
    return [(label, start, min(start + chunk_size, n_per_class))
            for label in (0, 1) for start in range(0, n_per_class, chunk_size)]


def part_path(parts_dir, label: int, start: int):
    return parts_dir / f"c{label}_r{start:06d}.npy"


def output_paths(cfg: dict, task: str) -> dict:
    d = embedding_dir(cfg)
    return {"dir": d, "parts": d / f"{task}_parts", "npy": d / f"{task}_pool.npy",
            "rows": d / f"{task}_pool_rows.parquet", "summary": d / f"{task}_pool.embed.json"}


def _save_npy_atomic(path, array: np.ndarray) -> None:
    tmp = path.with_name(path.stem + ".tmp.npy")
    np.save(tmp, array)
    os.replace(tmp, path)   # a stopped run never leaves a half-written file under the final name


def embed_task(cfg: dict, task: str, n_per_class: int, encode: Encoder, recheck_rows: int = 4,
               log: Callable[[str], None] = print, progress: Callable = lambda it, **kw: it) -> dict:
    """Embed rows class_rank < n_per_class of the task's pool; reuse every cached part that is valid."""
    pool = load_pool(cfg, task)
    pool_hash = pool_content_hash(pool)
    if pool_hash != read_pool_meta(cfg, task).get("content_sha256"):
        raise ValueError(f"{task}: the pool file does not match its .meta.json (edited or half-written?). "
                         "Rerun Step 1b for this task.")
    rows = select_rows(pool, n_per_class, task)
    paths = output_paths(cfg, task)
    signature = {"pool_sha256": pool_hash, "embedder": cfg["embedder"]["name"],
                 "max_seq_length": max_seq_length(cfg, task), "chunk_size": int(cfg["embedder"]["chunk_size"])}

    sig_path = paths["parts"] / "parts.json"
    if paths["parts"].exists():
        old = json.loads(sig_path.read_text()) if sig_path.exists() else None
        if old != signature:
            log(f"  cached parts were made from a different pool or settings ({old}); deleting them")
            shutil.rmtree(paths["parts"])
    paths["parts"].mkdir(parents=True, exist_ok=True)
    sig_path.write_text(json.dumps(signature, indent=2))

    plan = plan_parts(n_per_class, signature["chunk_size"])
    todo = []
    for label, start, stop in plan:
        p = part_path(paths["parts"], label, start)
        if p.exists() and np.load(p, mmap_mode="r").shape[0] >= stop - start:
            continue  # cached (possibly longer, from an earlier larger N_min: only its first rows are used)
        todo.append((label, start, stop))
    log(f"  {n_per_class} rows per class in {len(plan)} parts: {len(plan) - len(todo)} cached, {len(todo)} to embed")

    dim = None
    for label, start, stop in progress(todo, desc=task, unit="part"):
        part = rows[(rows["label"] == label) & (rows["class_rank"] >= start) & (rows["class_rank"] < stop)]
        texts = part["text"].tolist()
        assert len(texts) == stop - start, f"part {label}/{start}: {len(texts)} texts, expected {stop - start}"
        vecs = np.asarray(encode(texts), dtype=np.float32)
        if vecs.ndim != 2 or vecs.shape[0] != len(texts) or (dim is not None and vecs.shape[1] != dim):
            raise ValueError(f"encoder returned shape {vecs.shape} for {len(texts)} texts")
        if not np.isfinite(vecs).all():
            raise ValueError(f"{task}: non-finite values in part c{label}_r{start}")
        dim = vecs.shape[1]
        _save_npy_atomic(part_path(paths["parts"], label, start), vecs)

    X = np.concatenate([np.load(part_path(paths["parts"], label, start))[: stop - start]
                        for label, start, stop in plan]).astype(np.float32)
    if X.shape[0] != len(rows):
        raise AssertionError(f"{task}: assembled {X.shape[0]} rows, expected {len(rows)}")

    recheck = None
    if recheck_rows:
        k = min(recheck_rows, len(rows))
        again = np.asarray(encode(rows["text"].iloc[:k].tolist()), dtype=np.float32)
        recheck = float(np.abs(again - X[:k]).max())

    norms = np.linalg.norm(X, axis=1)
    _save_npy_atomic(paths["npy"], X)
    out_rows = rows[["label", "class_rank"]].assign(text_sha1=rows["text"].map(text_sha1))
    out_rows.to_parquet(paths["rows"], index=False)
    summary = {"task": task, "n_per_class": int(n_per_class), "shape": list(X.shape), "dtype": str(X.dtype),
               "norm_min": float(norms.min()), "norm_mean": float(norms.mean()), "norm_max": float(norms.max()),
               "parts_embedded_this_run": len(todo), "recheck_max_abs_diff": recheck, **signature}
    paths["summary"].write_text(json.dumps(summary, indent=2))
    return summary


def load_embeddings(cfg: dict, task: str) -> tuple[np.ndarray, pd.DataFrame]:
    """(X, rows with label, class_rank, text) checked against the current pool file.

    Fails if the pool changed after embedding or if any row's text differs from the pool's.
    """
    paths = output_paths(cfg, task)
    for key in ("npy", "rows", "summary"):
        if not paths[key].exists():
            raise FileNotFoundError(f"{paths[key]} not found: run Step 2 (scripts/02_embed.py) first")
    summary = json.loads(paths["summary"].read_text())
    pool = load_pool(cfg, task)
    if pool_content_hash(pool) != summary["pool_sha256"]:
        raise ValueError(f"{task}: the pool changed after embedding; rerun Step 2 (only this task is re-embedded)")
    X = np.load(paths["npy"])
    rows = pd.read_parquet(paths["rows"])
    merged = rows.merge(pool, on=["label", "class_rank"], how="left", validate="one_to_one")
    if len(merged) != len(X) or merged["text"].isna().any() or \
            (merged["text"].map(text_sha1) != merged["text_sha1"]).any():
        raise ValueError(f"{task}: embedding rows do not match the pool rows; rerun Step 2")
    return X, merged[["label", "class_rank", "text"]]


def load_split(cfg: dict, task: str, split: str, sizes: dict | None = None,
               cached: tuple | None = None) -> tuple[np.ndarray, np.ndarray]:
    """(X, y) of one split, sliced from the cached embeddings by class_rank (CLAUDE.md 3.1).

    sizes defaults to the config sizes. cached = the output of load_embeddings, to avoid reloading.
    """
    from qnlp_c1.data import split_sizes, take_split

    sizes = sizes or split_sizes(cfg)
    X, rows = cached if cached is not None else load_embeddings(cfg, task)
    rows = rows.assign(row=np.arange(len(rows)))
    part = take_split(rows, sizes, split, task)   # checks availability and exact class balance
    X_split = X[part["row"].to_numpy()]
    y = part["label"].to_numpy().astype(np.int64)
    assert X_split.shape == (2 * sizes[split], X.shape[1]), f"{task}/{split}: X shape {X_split.shape}"
    assert set(np.unique(y)) == {0, 1}, f"{task}/{split}: labels {np.unique(y)}"
    return X_split, y
