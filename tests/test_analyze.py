"""Analysis: complete seeds, required capability, no signal, ordering comparison."""
import numpy as np
import pandas as pd
import pytest

from qnlp_c1.analyze import (bootstrap_ordering, compare_ordering, complete_seed_table, groups_from_scores,
                             no_signal, required_capability)

TOPS = ["none", "linear", "circular", "full"]
CAP = {"none": 0.0, "linear": 0.3, "circular": 0.35, "full": 0.5}


def runs_frame(rows):
    return pd.DataFrame([{"task": t, "topology": topo, "seed": s, "test_acc": a} for t, topo, s, a in rows])


def test_complete_seeds_only():
    rows = [("a", topo, 0, 0.8) for topo in TOPS] + [("a", "none", 1, 0.8)]
    table = complete_seed_table(runs_frame(rows), "a", TOPS)
    assert list(table.index) == [0] and list(table.columns) == TOPS


def test_required_capability_rule():
    acc = pd.DataFrame({"none": [0.70, 0.72, 0.71], "linear": [0.78, 0.79, 0.79],
                        "circular": [0.80, 0.82, 0.81], "full": [0.795, 0.815, 0.805]})
    r = required_capability(acc, CAP)
    # best = circular (0.81, SD 0.01) -> threshold 0.80 -> within: circular, full (0.805) -> lowest capability: circular
    assert r["best_topology"] == "circular" and set(r["within"]) == {"circular", "full"}
    assert r["required_topology"] == "circular" and r["required"] == CAP["circular"]
    flat = pd.DataFrame({t: [0.8, 0.8] for t in TOPS})
    assert required_capability(flat, CAP)["required"] == 0.0   # no entanglement needed
    assert np.isnan(required_capability(flat.iloc[:1], CAP)["required"])   # needs >= 2 seeds


def test_no_signal():
    assert no_signal(pd.DataFrame({t: [0.52, 0.54] for t in TOPS}), 0.55)
    assert not no_signal(pd.DataFrame({"none": [0.52, 0.54], "full": [0.56, 0.57]}), 0.55)


def test_compare_ordering():
    pred = {"a": 1.0, "b": 2.0, "c": 3.0}
    assert compare_ordering(pred, {"a": 0.0, "b": 0.3, "c": 0.5})["exact_match"] is True
    tied = compare_ordering(pred, {"a": 0.0, "b": 0.0, "c": 0.5})
    assert tied["exact_match"] is False and tied["consistent"] is True
    rev = compare_ordering(pred, {"a": 0.5, "b": 0.3, "c": 0.0})
    assert rev["consistent"] is False and rev["kendall"] == pytest.approx(-1.0)
    assert groups_from_scores({"x": 1.0, "y": 1.0, "z": 0.0}) == [["z"], ["x", "y"]]


def test_bootstrap_ordering_runs():
    tables = {"a": pd.DataFrame({t: [0.8, 0.8, 0.8] for t in TOPS}),
              "b": pd.DataFrame({"none": [0.6, 0.61, 0.6], "linear": [0.8, 0.81, 0.8],
                                 "circular": [0.8, 0.8, 0.81], "full": [0.8, 0.8, 0.8]})}
    b = bootstrap_ordering(tables, CAP, {"a": 1.0, "b": 2.0}, np.random.default_rng(0), 50)
    assert b["n_boot"] == 50 and b["exact"] == 1.0 and b["consistent"] == 1.0
