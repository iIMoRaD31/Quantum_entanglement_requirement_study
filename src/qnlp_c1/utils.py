"""Small shared helpers: project paths, global seeding, logging."""
from __future__ import annotations

import logging
import random
import sys
from pathlib import Path

import numpy as np


def project_root() -> Path:
    """Repository root (the folder that contains configs/ and src/)."""
    root = Path(__file__).resolve().parents[2]
    if not (root / "configs").is_dir():
        raise RuntimeError(
            f"Could not find configs/ under {root}. Install the package in editable mode "
            "from the project root: pip install -e ."
        )
    return root


def resolve_path(path: str | Path) -> Path:
    """Relative paths in the config are relative to the project root."""
    path = Path(path)
    return path if path.is_absolute() else project_root() / path


def set_global_seed(seed: int, deterministic_torch: bool = True) -> None:
    """Seed Python, NumPy and (if installed) PyTorch.

    New code should still prefer an explicit np.random.default_rng(seed) over the
    global NumPy state; this function covers libraries that use the global state.
    """
    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)) or seed < 0:
        raise ValueError(f"seed must be a non-negative int, got {seed!r}")
    seed = int(seed)
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
    except ImportError:
        return
    torch.manual_seed(seed)
    if deterministic_torch:
        # warn_only: ops without a deterministic CPU kernel warn instead of crashing.
        torch.use_deterministic_algorithms(True, warn_only=True)


def get_logger(name: str = "qnlp_c1", log_file: str | Path | None = None,
               level: int = logging.INFO) -> logging.Logger:
    """Logger that writes to stdout and, optionally, to a file. Safe to call twice."""
    logger = logging.getLogger(name)
    logger.setLevel(level)
    logger.propagate = False
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s", "%H:%M:%S")

    has_stream = any(type(h) is logging.StreamHandler for h in logger.handlers)
    if not has_stream:
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(fmt)
        logger.addHandler(handler)

    if log_file is not None:
        log_file = Path(log_file).resolve()
        has_file = any(isinstance(h, logging.FileHandler) and Path(h.baseFilename) == log_file
                       for h in logger.handlers)
        if not has_file:
            log_file.parent.mkdir(parents=True, exist_ok=True)
            handler = logging.FileHandler(log_file)
            handler.setFormatter(fmt)
            logger.addHandler(handler)
    return logger
