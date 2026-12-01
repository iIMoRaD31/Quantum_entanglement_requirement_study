"""The locked prediction file (CLAUDE.md rule 2).

results/predictions/predictions_<UTC timestamp>.json holds the predicted orderings, every measure
value and rank, the config snapshot and the code fingerprint. It is written ONCE, before any VQC
run, and then committed and tagged by the user. This module never edits or deletes such a file:
  - write_prediction refuses if a prediction file already exists (a deliberate regeneration after a
    bug needs allow_additional=True and keeps the old file), and always refuses once VQC results exist;
  - verify_prediction recomputes the content hash, so any later edit of the file is detected;
  - require_locked_prediction is what train.py calls first: no valid file, no training.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path

from qnlp_c1.utils import project_root, resolve_path

PREFIX = "predictions_"
HASH_KEY = "payload_sha256"


class PredictionLockError(RuntimeError):
    """The prediction file is missing, altered, or may not be (re)written."""


def prediction_dir(cfg: dict) -> Path:
    return resolve_path(cfg["paths"]["predictions"])


def vqc_results_path(cfg: dict) -> Path:
    return resolve_path(cfg["paths"]["results"]) / "runs.csv"


def existing_predictions(cfg: dict) -> list[Path]:
    """Prediction files, oldest first (the UTC timestamp in the name sorts by time)."""
    d = prediction_dir(cfg)
    return sorted(d.glob(f"{PREFIX}*.json")) if d.exists() else []


def payload_hash(payload: dict) -> str:
    """sha256 of the payload without its own hash field, as canonical JSON."""
    body = {k: v for k, v in payload.items() if k != HASH_KEY}
    text = json.dumps(body, sort_keys=True, ensure_ascii=True, allow_nan=True)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def code_fingerprint() -> dict:
    """sha256 of every source file, the scripts and the config: identifies the code without git."""
    root = project_root()
    files = sorted(list((root / "src" / "qnlp_c1").glob("*.py")) + list((root / "scripts").glob("*.py"))
                   + [root / "configs" / "default.yaml"])
    return {str(f.relative_to(root)): hashlib.sha256(f.read_bytes()).hexdigest() for f in files}


def git_commit() -> str | None:
    """HEAD commit, read-only, or None (no git, or no commit yet). The user commits, not this code."""
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], cwd=project_root(), capture_output=True,
                             text=True, timeout=10)
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout.strip() if out.returncode == 0 and out.stdout.strip() else None


def write_prediction(cfg: dict, payload: dict, allow_additional: bool = False, now: datetime | None = None) -> Path:
    """Write a new prediction file (never overwrites). Returns its path."""
    if vqc_results_path(cfg).exists():
        raise PredictionLockError(
            f"{vqc_results_path(cfg)} exists: VQC results already exist, so the prediction may never be "
            "regenerated (CLAUDE.md rule 2). Tell Claude what happened.")
    old = existing_predictions(cfg)
    if old and not allow_additional:
        raise PredictionLockError(
            f"a prediction file already exists: {old[-1].name}. It is never edited or replaced. If a bug forces "
            "a regeneration, rerun with --regenerate-after-bug (the old file is kept) and tell Claude.")
    now = now or datetime.now(timezone.utc)
    path = prediction_dir(cfg) / f"{PREFIX}{now.strftime('%Y%m%dT%H%M%SZ')}.json"
    if path.exists():
        raise PredictionLockError(f"{path} already exists")
    payload = dict(payload)
    payload["created_utc"] = now.isoformat()
    payload["replaces"] = [p.name for p in old]   # empty for the first lock
    payload[HASH_KEY] = payload_hash(payload)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as fh:   # 'x': fail rather than overwrite
        json.dump(payload, fh, indent=2, sort_keys=True, allow_nan=True)
        fh.write("\n")
    verify_prediction(path)
    return path


def verify_prediction(path: Path) -> dict:
    """Load a prediction file and check that its content is unchanged since it was written."""
    path = Path(path)
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise PredictionLockError(f"cannot read prediction file {path}: {exc}") from exc
    for key in (HASH_KEY, "orderings", "main_ordering", "config", "created_utc"):
        if key not in payload:
            raise PredictionLockError(f"{path.name} has no '{key}' field; not a valid prediction file")
    if payload_hash(payload) != payload[HASH_KEY]:
        raise PredictionLockError(f"{path.name} was modified after it was written (hash mismatch)")
    return payload


def require_locked_prediction(cfg: dict) -> tuple[Path, dict]:
    """The newest valid prediction file; raises if there is none. train.py calls this first."""
    files = existing_predictions(cfg)
    if not files:
        raise PredictionLockError(
            f"no locked prediction in {prediction_dir(cfg)}: run Step 4 (scripts/04b_lock_prediction.py), "
            "commit and tag it (predictions-locked) before any VQC run (CLAUDE.md rule 2)")
    return files[-1], verify_prediction(files[-1])
