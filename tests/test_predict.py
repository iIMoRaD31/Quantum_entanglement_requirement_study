"""Prediction lock (CLAUDE.md rule 2): write once, detect edits, refuse without a lock or after VQC results."""
import copy
import json
from datetime import datetime, timezone

import pytest

from qnlp_c1.config import load_config
from qnlp_c1.predict import (PredictionLockError, existing_predictions, require_locked_prediction,
                             verify_prediction, write_prediction)


@pytest.fixture
def cfg(tmp_path):
    c = copy.deepcopy(load_config())
    c["paths"]["predictions"] = str(tmp_path / "predictions")
    c["paths"]["results"] = str(tmp_path / "results")
    return c


def payload(cfg):
    return {"main_ordering": "all_tasks", "orderings": {"all_tasks": {"ordering": [["a"], ["b", "c"]]}},
            "config": cfg, "value": float("nan")}


def at(minute):
    return datetime(2026, 10, 29, 12, minute, tzinfo=timezone.utc)


def test_require_raises_without_a_lock(cfg):
    with pytest.raises(PredictionLockError, match="no locked prediction"):
        require_locked_prediction(cfg)


def test_write_verify_and_require(cfg):
    path = write_prediction(cfg, payload(cfg), now=at(0))
    loaded = verify_prediction(path)
    assert loaded["orderings"]["all_tasks"]["ordering"] == [["a"], ["b", "c"]] and loaded["replaces"] == []
    assert require_locked_prediction(cfg)[0] == path


def test_edit_is_detected(cfg):
    path = write_prediction(cfg, payload(cfg), now=at(0))
    data = json.loads(path.read_text())
    data["orderings"]["all_tasks"]["ordering"] = [["c"], ["b", "a"]]
    path.write_text(json.dumps(data))
    with pytest.raises(PredictionLockError, match="modified"):
        verify_prediction(path)
    with pytest.raises(PredictionLockError, match="modified"):
        require_locked_prediction(cfg)


def test_second_lock_refused_unless_regeneration_keeps_old(cfg):
    first = write_prediction(cfg, payload(cfg), now=at(0))
    with pytest.raises(PredictionLockError, match="already exists"):
        write_prediction(cfg, payload(cfg), now=at(1))
    second = write_prediction(cfg, payload(cfg), allow_additional=True, now=at(2))
    assert first.exists() and existing_predictions(cfg) == [first, second]
    assert verify_prediction(second)["replaces"] == [first.name]
    assert require_locked_prediction(cfg)[0] == second


def test_refused_once_vqc_results_exist(cfg, tmp_path):
    (tmp_path / "results").mkdir()
    (tmp_path / "results" / "runs.csv").write_text("task\n")
    with pytest.raises(PredictionLockError, match="VQC results"):
        write_prediction(cfg, payload(cfg), allow_additional=True, now=at(0))
