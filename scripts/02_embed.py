#!/usr/bin/env python
"""Step 2: embed the first N_min rows per class of every pool with the frozen embedder.

Resumable: work is saved per part (embedder.chunk_size rows). Stop it at any time (Ctrl+C)
and run the same command again; finished parts are skipped. If a pool file changed since its
parts were made (e.g. Step 1b was rerun with new cleaning), only that task is re-embedded.

Per task it prints: how many parts are cached / to embed, the share of texts longer than the
model's max_seq_length (they are truncated: a documented limitation), the embedding shape,
norm statistics (the model L2-normalizes, so norms should be 1), and a re-encode check.

Run from the project root (needs internet the first time, to download the model):
    python -u scripts/02_embed.py 2>&1 | tee results/logs/02_embed.log
Only some tasks:
    python -u scripts/02_embed.py --tasks enron_spam
"""
from __future__ import annotations

import argparse
import platform
import sys
import time
import traceback

import numpy as np

from qnlp_c1.config import display_name, load_config, max_seq_length
from qnlp_c1.data import load_pool, n_min_from_meta
from qnlp_c1.embed import embed_task, embedding_dir, select_rows


def banner(title: str) -> None:
    print("\n" + "=" * 78 + f"\n{title}\n" + "=" * 78)


def load_model(cfg: dict):
    import torch
    from sentence_transformers import SentenceTransformer

    device = cfg["embedder"]["device"]
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    model = SentenceTransformer(cfg["embedder"]["name"], device=device)
    modules = [type(m).__name__ for m in model]
    print(f"  model {cfg['embedder']['name']} on {device}; pipeline modules: {modules}")
    # ASSUMPTION (CLAUDE.md 3.2): the model ends with a Normalize module, so outputs are unit vectors.
    if "Normalize" not in modules:
        print("  WARNING: no Normalize module in the pipeline; the norm check below will show it. "
              "Nothing is re-normalized here; tell Claude.")
    return model


def token_length_report(model, texts: list, labels: np.ndarray, max_len: int) -> dict:
    """Share of texts longer than max_len tokens (special tokens included), per class.

    ASSUMPTION: sentence-transformers truncates at max_seq_length tokens counting the special
    tokens, so a text is truncated when its tokenized length (with special tokens) exceeds it.
    """
    lengths = np.array([len(ids) for ids in model.tokenizer(texts, add_special_tokens=True,
                                                             truncation=False)["input_ids"]])
    out = {}
    for c in (0, 1):
        lc = lengths[labels == c]
        out[c] = (float((lc > max_len).mean()), float(np.median(lc)), int(np.percentile(lc, 95)))
    return out


def main(argv=None) -> int:
    cfg = load_config()
    parser = argparse.ArgumentParser(description="Step 2: embeddings (resumable).")
    parser.add_argument("--tasks", nargs="+", default=cfg["tasks"], choices=cfg["tasks"])
    args = parser.parse_args(argv)

    banner("Environment and settings")
    import sentence_transformers
    import torch
    import transformers
    print(f"  python {platform.python_version()}, torch {torch.__version__} (threads {torch.get_num_threads()}), "
          f"transformers {transformers.__version__}, sentence-transformers {sentence_transformers.__version__}")
    n_min, n_min_task = n_min_from_meta(cfg)
    print(f"  N_min = {n_min} per class (set by {n_min_task}); embedding class_rank < {n_min} of every pool")
    print(f"  cache: {embedding_dir(cfg)}")
    model = load_model(cfg)
    bs = int(cfg["embedder"]["batch_size"])
    tol = float(cfg["embedder"]["norm_tolerance"])

    def encode(texts):
        return model.encode(texts, batch_size=bs, convert_to_numpy=True, normalize_embeddings=False,
                            show_progress_bar=False)

    from tqdm import tqdm
    status, summaries = {}, {}
    for task in args.tasks:
        banner(f"Task: {task} = {display_name(cfg, task)}")
        try:
            max_len = max_seq_length(cfg, task)
            model.max_seq_length = max_len
            names = cfg["datasets"][task]["class_names"]
            rows = select_rows(load_pool(cfg, task), n_min, task)
            trunc = token_length_report(model, rows["text"].tolist(), rows["label"].to_numpy(), max_len)
            for c, (share, med, p95) in trunc.items():
                print(f"  {names[c]}: {share:.1%} of texts exceed {max_len} tokens (truncated); "
                      f"median {med:.0f} tokens, p95 {p95}")
            start = time.perf_counter()
            s = embed_task(cfg, task, n_min, encode, progress=tqdm)
            elapsed = time.perf_counter() - start
            print(f"  shape {tuple(s['shape'])} {s['dtype']}; norms min {s['norm_min']:.6f} "
                  f"mean {s['norm_mean']:.6f} max {s['norm_max']:.6f}; {elapsed / 60:.1f} min this run")
            off = max(abs(s["norm_min"] - 1), abs(s["norm_max"] - 1))
            print(f"  norm check: max |norm - 1| = {off:.2e} -> {'OK' if off <= tol else 'WARNING: not unit norm'}")
            print(f"  re-encode check (first 4 rows, max abs diff vs stored): {s['recheck_max_abs_diff']:.2e}"
                  + ("" if s["recheck_max_abs_diff"] <= 1e-4 else "  WARNING: encoding is not reproducible"))
            summaries[task] = (s, elapsed, trunc)
            status[task] = "OK"
        except Exception as exc:  # keep going; a rerun resumes from the saved parts
            traceback.print_exc(file=sys.stdout)
            status[task] = f"FAILED: {type(exc).__name__}: {str(exc)[:200]}"

    banner("Summary")
    for task in args.tasks:
        line = f"  {display_name(cfg, task):45s} {status[task]}"
        if task in summaries:
            s, elapsed, trunc = summaries[task]
            line += (f"  shape {tuple(s['shape'])}  parts embedded this run {s['parts_embedded_this_run']}"
                     f"  truncated {trunc[0][0]:.1%} / {trunc[1][0]:.1%}  {elapsed / 60:.1f} min")
        print(line)
    return 0 if all(v == "OK" for v in status.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
