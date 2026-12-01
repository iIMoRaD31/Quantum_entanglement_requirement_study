"""Raw loaders for Step 1b: one function per task, returning raw text, 0/1 label and source split.

Field names, label encodings and split names were verified in the Step 1a output (2026-10-28).
Only the text fields named in the config are read as model input; every other column
(speaker, dates, ids, label_text) is dropped here. The text is returned unnormalized:
cleaning (cleaning.py) and dedupe (data.py) happen afterwards.
"""
from __future__ import annotations

import csv
import io
import zipfile
from pathlib import Path

import pandas as pd

from qnlp_c1.cleaning import join_subject_message
from qnlp_c1.utils import resolve_path


def load_hf(attempts: list[dict]):
    """Try each {id, ...options} in order; return the first DatasetDict that loads.

    We never pass trust_remote_code=True: that would run code downloaded from the Hub.
    """
    import datasets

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
    for name, split in ds.items():
        missing = [f for f in fields if f not in split.column_names]
        if missing:
            raise KeyError(f"split {name!r} lacks expected columns {missing}; its columns are "
                           f"{split.column_names}. Update the field names in configs/default.yaml.")


def to_binary_frame(texts: list, raw_labels: list, splits: list, binary_map: dict, task: str):
    """Map raw labels to 0/1; rows whose raw label is not in binary_map are dropped (and counted)."""
    assert len(texts) == len(raw_labels) == len(splits), "texts, labels and splits differ in length"
    df = pd.DataFrame({"text": texts, "raw_label": raw_labels, "source_split": splits})
    df["label"] = df["raw_label"].map(lambda r: binary_map.get(r))
    dropped = df.loc[df["label"].isna(), "raw_label"].value_counts().to_dict()
    df = df[df["label"].notna()].copy()
    df["label"] = df["label"].astype("int64")
    df["text"] = df["text"].map(lambda t: "" if t is None else str(t))
    if set(df["label"].unique()) != {0, 1}:
        raise ValueError(f"{task}: after binary_map the labels are {sorted(df['label'].unique())}, expected {{0, 1}}")
    return df[["text", "label", "source_split"]].reset_index(drop=True), {str(k): int(v) for k, v in dropped.items()}


def _hf_columns(ds, fields: list[str]) -> dict:
    return {f: [v for split in ds.values() for v in split[f]] for f in fields}


def _split_names(ds) -> list:
    return [name for name, split in ds.items() for _ in range(split.num_rows)]


def load_ag(cfg: dict):
    dcfg = cfg["datasets"]["ag_business_scitech"]
    ds = load_hf(dcfg["hf_attempts"])
    tf, lf = dcfg["text_field"], dcfg["label_field"]
    require_columns(ds, [tf, lf])
    names = getattr(next(iter(ds.values())).features[lf], "names", None)
    for raw, b in dcfg["binary_map"].items():  # confirmed in Step 1a; re-checked so a changed source fails loudly
        if not names or names[raw] != dcfg["class_names"][b]:
            raise ValueError(f"AG News label {raw} is named {names[raw] if names else None!r}, "
                             f"config expects {dcfg['class_names'][b]!r}")
    cols = _hf_columns(ds, [tf, lf])
    return to_binary_frame(cols[tf], cols[lf], _split_names(ds), dcfg["binary_map"], "ag_business_scitech")


def load_sst2(cfg: dict):
    dcfg = cfg["datasets"]["sst2"]
    ds = load_hf(dcfg["hf_attempts"])
    tf, lf = dcfg["text_field"], dcfg["label_field"]
    require_columns(ds, [tf, lf])
    tol = dcfg["size_tolerance"]
    for split, expected in dcfg["expected_sizes"].items():  # sentence-level check (CLAUDE.md 3.1)
        if split not in ds:
            raise ValueError(f"SST-2: split {split!r} missing; splits are {list(ds.keys())}")
        n = ds[split].num_rows
        if abs(n - expected) > tol * expected:
            raise ValueError(f"SST-2: split {split!r} has {n} rows, expected about {expected}: "
                             "not the sentence-level version. STOP and ask (CLAUDE.md 3.1).")
    cols = _hf_columns(ds, [tf, lf])
    return to_binary_frame(cols[tf], cols[lf], _split_names(ds), dcfg["binary_map"], "sst2")


def load_enron_spam(cfg: dict):
    dcfg = cfg["datasets"]["enron_spam"]
    ds = load_hf(dcfg["hf_attempts"])
    sf, mf, lf = dcfg["subject_field"], dcfg["message_field"], dcfg["label_field"]
    require_columns(ds, [sf, mf, lf])
    cols = _hf_columns(ds, [sf, mf, lf])
    ltf = dcfg.get("label_text_field")
    if ltf and ltf in next(iter(ds.values())).column_names:  # confirmed in Step 1a (0 = ham, 1 = spam)
        for raw, text in set(zip(cols[lf], _hf_columns(ds, [ltf])[ltf])):
            b = dcfg["binary_map"].get(raw)
            if b is not None and str(text).strip().lower() != str(dcfg["class_names"][b]).lower():
                raise ValueError(f"Enron-Spam: raw label {raw} has {ltf}={text!r}, config expects "
                                 f"{dcfg['class_names'][b]!r}")
    texts = [join_subject_message(s, m) for s, m in zip(cols[sf], cols[mf])]
    return to_binary_frame(texts, cols[lf], _split_names(ds), dcfg["binary_map"], "enron_spam")


# Column order of the LIAR TSVs from the dataset README (Wang 2017); verified in Step 1a.
LIAR_TSV_COLUMNS = [
    "id", "label", "statement", "subject", "speaker", "speaker_job", "state", "party",
    "barely_true_count", "false_count", "half_true_count", "mostly_true_count",
    "pants_on_fire_count", "context",
]
LIAR_SPLIT_FILES = {"train": "train.tsv", "validation": "valid.tsv", "test": "test.tsv"}


def _read_liar_tsv(handle) -> pd.DataFrame:
    # QUOTE_NONE: statements contain quote characters that are not CSV quoting.
    return pd.read_csv(handle, sep="\t", header=None, quoting=csv.QUOTE_NONE, dtype=str, keep_default_na=False)


def _read_liar_local(local_dir: Path):
    zip_path = local_dir / "liar_dataset.zip"
    texts, labels, splits = [], [], []
    for split, fname in LIAR_SPLIT_FILES.items():
        tsv = local_dir / fname
        if tsv.exists():
            df = _read_liar_tsv(tsv)
        elif zip_path.exists():
            with zipfile.ZipFile(zip_path) as zf:  # read in memory, nothing is extracted
                members = [m for m in zf.namelist() if m == fname or m.endswith("/" + fname)]
                if not members:
                    raise FileNotFoundError(f"{fname} not in {zip_path}; members: {zf.namelist()}")
                with zf.open(members[0]) as fh:
                    df = _read_liar_tsv(io.TextIOWrapper(fh, encoding="utf-8", errors="replace"))
        else:
            raise FileNotFoundError(f"no {fname} or liar_dataset.zip in {local_dir}")
        if df.shape[1] != len(LIAR_TSV_COLUMNS):
            raise ValueError(f"LIAR {split}: expected {len(LIAR_TSV_COLUMNS)} columns, got {df.shape[1]}")
        df.columns = LIAR_TSV_COLUMNS
        texts += df["statement"].tolist()          # statement ONLY: no speaker or metadata
        labels += df["label"].str.strip().tolist()
        splits += [split] * len(df)
    print(f"  read LIAR from {local_dir}: {len(texts)} rows")
    return texts, labels, splits


def load_liar(cfg: dict):
    dcfg = cfg["datasets"]["liar"]
    try:
        ds = load_hf(dcfg["hf_attempts"])
        tf, lf = dcfg["text_field"], dcfg["label_field"]
        require_columns(ds, [tf, lf])
        names = getattr(next(iter(ds.values())).features[lf], "names", None)
        if not names:
            raise RuntimeError("HF LIAR label feature has no class names")
        cols = _hf_columns(ds, [tf, lf])
        texts, labels, splits = cols[tf], [names[i] for i in cols[lf]], _split_names(ds)
    except Exception as exc:
        print(f"  Hugging Face route failed ({type(exc).__name__}); using local files.")
        texts, labels, splits = _read_liar_local(resolve_path(dcfg["local_dir"]))
    unknown = set(labels) - set(dcfg["binary_map"])
    if unknown:
        raise ValueError(f"LIAR labels not covered by binary_map: {sorted(unknown)}")
    return to_binary_frame(texts, labels, splits, dcfg["binary_map"], "liar")


LOADERS = {
    "ag_business_scitech": load_ag,
    "sst2": load_sst2,
    "enron_spam": load_enron_spam,
    "liar": load_liar,
}


def load_raw(cfg: dict, task: str):
    """Return (frame with text, label, source_split; dict of dropped raw labels and counts)."""
    if task not in LOADERS:
        raise KeyError(f"no loader for task {task!r}; known: {sorted(LOADERS)}")
    return LOADERS[task](cfg)
