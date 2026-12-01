"""Load and validate configs/default.yaml.

The config is a plain nested dict. Validation catches typos and impossible values
early, so a long run never starts with a broken setting.
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import yaml

from qnlp_c1.utils import project_root

ALLOWED_TOPOLOGIES = ("none", "linear", "circular", "full")
ALLOWED_SIMULATORS = ("torch", "qiskit_ml")

REQUIRED_KEYS = [
    "tasks", "quick_tasks",
    "split.train_per_class", "split.val_per_class", "split.test_per_class", "split.data_seed",
    "dedupe.normalize_whitespace", "dedupe.drop_conflicting_labels",
    "paths.raw", "paths.processed", "paths.embeddings", "paths.results", "paths.predictions",
    "datasets",
    "embedder.name", "embedder.max_length.default", "embedder.device", "embedder.batch_size",
    "embedder.chunk_size", "embedder.norm_tolerance",
    "compression.k", "compression.candidate_ks", "compression.method", "compression.scale_to",
    "compression.classical_variants", "compression.primary_variant",
    "circuit.layers", "circuit.topologies", "circuit.init_std",
    "simulator",
    "train.lr", "train.batch_size", "train.max_epochs", "train.patience", "train.seeds",
    "quick.seeds", "quick.max_epochs",
    "headroom.min_rbf_svm_acc", "headroom.cv_folds", "headroom.cv_seed", "headroom.n_jobs",
    "nonlinearity.lr_C", "nonlinearity.svm_C", "nonlinearity.svm_gamma",
    "nonlinearity.predictors", "nonlinearity.controls",
    "nonlinearity.n_subsamples", "nonlinearity.subsample_frac", "nonlinearity.subsample_seed",
    "nonlinearity.interval_percentiles", "nonlinearity.mfe_seed", "nonlinearity.pymfe_n_jobs",
    "nonlinearity.stability_ks", "nonlinearity.gap_subsamples",
    "capability.n_samples", "capability.expressibility.enabled",
    "analysis.required_capability_tolerance",
    "analysis.no_signal_acc", "analysis.bootstrap_resamples", "analysis.bootstrap_seed",
    "analysis.verify_samples",
    "smoke.task", "smoke.topology", "smoke.seed", "smoke.max_epochs", "smoke.patience",
    "equivalence.samples", "equivalence.tol", "equivalence.seed",
    "benchmark.timing_samples", "benchmark.qiskit_timing_samples", "benchmark.max_batch_seconds",
    "benchmark.agreement_samples", "benchmark.candidate_train_per_class",
    "artifact_check.top_words", "artifact_check.min_df", "artifact_check.lr_C",
    "artifact_check.length_baseline_warn_acc", "artifact_check.proper_noun_share",
    "artifact_check.provenance_watchlist", "artifact_check.lowercase.default", "artifact_check.tracked_words",
]

_MISSING = object()


class ConfigError(ValueError):
    """Raised when the config is missing a key or has an invalid value."""


def get(cfg: dict, dotted_key: str, default: Any = _MISSING) -> Any:
    """Read a nested value, e.g. get(cfg, "split.train_per_class")."""
    node: Any = cfg
    for part in dotted_key.split("."):
        if not isinstance(node, dict) or part not in node:
            if default is _MISSING:
                raise ConfigError(f"config is missing key '{dotted_key}'")
            return default
        node = node[part]
    return node


def load_config(path: str | Path | None = None) -> dict:
    path = Path(path) if path is not None else project_root() / "configs" / "default.yaml"
    if not path.exists():
        raise FileNotFoundError(f"config file not found: {path}")
    with path.open("r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    if not isinstance(cfg, dict):
        raise ConfigError(f"{path} did not parse to a mapping")
    validate_config(cfg)
    return cfg


def _check(condition: bool, message: str) -> None:
    if not condition:
        raise ConfigError(message)


def _is_int(x: Any) -> bool:
    return isinstance(x, int) and not isinstance(x, bool)


def validate_config(cfg: dict) -> None:
    for key in REQUIRED_KEYS:
        get(cfg, key)

    tasks, quick = cfg["tasks"], cfg["quick_tasks"]
    _check(isinstance(tasks, list) and len(tasks) > 0, "tasks must be a non-empty list")
    _check(set(quick) <= set(tasks), f"quick_tasks {quick} must be a subset of tasks {tasks}")
    unknown = set(tasks) - set(cfg["datasets"])
    _check(not unknown, f"tasks without a datasets entry: {sorted(unknown)}")
    for task in tasks:
        bmap = get(cfg, f"datasets.{task}.binary_map")
        _check(set(bmap.values()) == {0, 1},
               f"datasets.{task}.binary_map must map onto exactly {{0, 1}}, got {bmap}")
        _check(isinstance(get(cfg, f"datasets.{task}.display_name", None), str),
               f"datasets.{task}.display_name (the name used in reports) must be set")
        # Build the cleaning rules once so a missing switch or a bad pattern fails here, not mid-run.
        from qnlp_c1.cleaning import task_rules
        try:
            task_rules(cfg, task)
        except (KeyError, TypeError, ValueError, re.error) as exc:
            raise ConfigError(f"datasets.{task}.cleaning: {exc}") from exc

    emb = cfg["embedder"]
    for key in ("batch_size", "chunk_size"):
        _check(_is_int(emb[key]) and emb[key] > 0, f"embedder.{key} must be a positive int")
    _check(emb["device"] in ("auto", "cpu", "cuda"), "embedder.device must be auto, cpu or cuda")

    for key in ("train_per_class", "val_per_class", "test_per_class", "data_seed"):
        value = cfg["split"][key]
        _check(_is_int(value) and value >= 0, f"split.{key} must be a non-negative int")

    comp = cfg["compression"]
    _check(_is_int(comp["k"]) and comp["k"] > 0, "compression.k must be a positive int")
    _check(comp["k"] in comp["candidate_ks"],
           f"compression.k={comp['k']} is not in candidate_ks {comp['candidate_ks']}")
    low, high = comp["scale_to"]
    _check(low < high, "compression.scale_to must be [low, high] with low < high")

    topologies = cfg["circuit"]["topologies"]
    bad = set(topologies) - set(ALLOWED_TOPOLOGIES)
    _check(not bad, f"unknown topologies {sorted(bad)}; allowed: {ALLOWED_TOPOLOGIES}")
    _check(_is_int(cfg["circuit"]["layers"]) and cfg["circuit"]["layers"] > 0,
           "circuit.layers must be a positive int")

    _check(cfg["simulator"] in ALLOWED_SIMULATORS,
           f"simulator must be one of {ALLOWED_SIMULATORS}, got {cfg['simulator']!r}")

    for key in ("train.seeds", "quick.seeds"):
        seeds = get(cfg, key)
        _check(isinstance(seeds, list) and seeds and all(_is_int(s) and s >= 0 for s in seeds),
               f"{key} must be a non-empty list of non-negative ints")

    threshold = cfg["headroom"]["min_rbf_svm_acc"]
    _check(0.5 < threshold < 1.0, "headroom.min_rbf_svm_acc must be in (0.5, 1.0)")
    hr = cfg["headroom"]
    _check(_is_int(hr["cv_folds"]) and hr["cv_folds"] >= 2, "headroom.cv_folds must be an int >= 2")
    _check(_is_int(hr["cv_seed"]) and hr["cv_seed"] >= 0, "headroom.cv_seed must be a non-negative int")
    _check(_is_int(hr["n_jobs"]) and hr["n_jobs"] != 0, "headroom.n_jobs must be a non-zero int (-1 = all cores)")
    _check(all(_is_int(k) and k > 0 for k in comp["candidate_ks"]),
           "compression.candidate_ks must be positive ints")
    variants = comp["classical_variants"]
    _check(isinstance(variants, list) and variants and set(variants) <= {"pca", "pca_angle"}
           and len(set(variants)) == len(variants),
           f"compression.classical_variants must be distinct values from [pca, pca_angle], got {variants}")
    _check(comp["primary_variant"] in variants,
           f"compression.primary_variant {comp['primary_variant']!r} must be one of classical_variants {variants}")
    for key in ("lr_C", "svm_C", "svm_gamma"):
        values = cfg["nonlinearity"][key]
        _check(isinstance(values, list) and values and all(isinstance(v, (int, float)) and v > 0 for v in values),
               f"nonlinearity.{key} must be a non-empty list of positive numbers")

    nl = cfg["nonlinearity"]
    _check(_is_int(nl["n_subsamples"]) and nl["n_subsamples"] >= 2, "nonlinearity.n_subsamples must be an int >= 2")
    _check(0.0 < nl["subsample_frac"] < 1.0, "nonlinearity.subsample_frac must be in (0, 1)")
    lo_p, hi_p = nl["interval_percentiles"]
    _check(0 <= lo_p < hi_p <= 100, "nonlinearity.interval_percentiles must be [low, high] within [0, 100]")
    _check(_is_int(nl["pymfe_n_jobs"]) and nl["pymfe_n_jobs"] >= 1, "nonlinearity.pymfe_n_jobs must be an int >= 1")
    _check(comp["k"] in nl["stability_ks"] and len(set(nl["stability_ks"])) >= 2,
           f"nonlinearity.stability_ks {nl['stability_ks']} must contain compression.k={comp['k']} and another k")
    _check(set(nl["stability_ks"]) <= set(comp["candidate_ks"]),
           "nonlinearity.stability_ks must be within compression.candidate_ks (Step 3 results exist only there)")

    for key in ("dedupe.normalize_whitespace", "dedupe.drop_conflicting_labels", "nonlinearity.gap_subsamples",
                "capability.expressibility.enabled"):
        _check(isinstance(get(cfg, key), bool), f"{key} must be true or false")
    _check(cfg["smoke"]["task"] in tasks and cfg["smoke"]["topology"] in topologies,
           "smoke.task must be in tasks and smoke.topology in circuit.topologies")
    _check(0.5 <= cfg["analysis"]["no_signal_acc"] < 1.0, "analysis.no_signal_acc must be in [0.5, 1)")
    _check(cfg["analysis"]["required_capability_tolerance"] == "best_circuit_sd",
           "analysis.required_capability_tolerance: only 'best_circuit_sd' is implemented")


def per_class_total(cfg: dict) -> int:
    """Examples needed per class across train + val + test."""
    s = cfg["split"]
    return s["train_per_class"] + s["val_per_class"] + s["test_per_class"]


def display_name(cfg: dict, task: str) -> str:
    """Task name for reports and tables, e.g. 'Enron-Spam (Enron office email vs spam)'."""
    return str(cfg["datasets"][task]["display_name"])


def max_seq_length(cfg: dict, task: str) -> int:
    lengths = cfg["embedder"]["max_length"]
    return int(lengths.get(task, lengths["default"]))
