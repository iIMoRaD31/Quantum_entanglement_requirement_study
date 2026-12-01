"""Step 0 scaffold tests: config loads and validates, seeding is reproducible."""
import random

import numpy as np
import pytest
import yaml

from qnlp_c1.config import ConfigError, load_config, max_seq_length, per_class_total
from qnlp_c1.utils import project_root, set_global_seed


def test_project_root_has_configs():
    assert (project_root() / "configs" / "default.yaml").is_file()


def test_default_config_loads():
    cfg = load_config()
    assert cfg["compression"]["k"] in cfg["compression"]["candidate_ks"]
    assert set(cfg["quick_tasks"]) <= set(cfg["tasks"])
    s = cfg["split"]
    assert per_class_total(cfg) == s["train_per_class"] + s["val_per_class"] + s["test_per_class"]
    assert max_seq_length(cfg, "enron_spam") == 256
    assert max_seq_length(cfg, "sst2") == 128


def test_decided_tasks():
    cfg = load_config()
    assert cfg["tasks"] == ["ag_business_scitech", "sst2", "enron_spam", "liar"]
    assert cfg["quick_tasks"] == ["ag_business_scitech", "sst2", "enron_spam"]
    assert cfg["pilot"]["task"] == "ag_business_scitech"
    assert cfg["datasets"]["ag_business_scitech"]["binary_map"] == {2: 0, 3: 1}
    assert cfg["datasets"]["enron_spam"]["cleaning"]["lowercase"] is False


def test_liar_binary_map_keys_are_strings():
    # Unquoted `false:` / `true:` in YAML would parse as booleans and silently break the mapping.
    cfg = load_config()
    keys = set(cfg["datasets"]["liar"]["binary_map"])
    assert keys == {"pants-fire", "false", "barely-true", "half-true", "mostly-true", "true"}


def _write_modified(tmp_path, edit):
    cfg = load_config()
    edit(cfg)
    path = tmp_path / "cfg.yaml"
    path.write_text(yaml.safe_dump(cfg))
    return path


def test_invalid_topology_rejected(tmp_path):
    path = _write_modified(tmp_path, lambda c: c["circuit"].update(topologies=["none", "star"]))
    with pytest.raises(ConfigError):
        load_config(path)


def test_decided_defaults():
    cfg = load_config()
    assert cfg["capability"]["expressibility"]["enabled"] is False
    assert cfg["dedupe"] == {"normalize_whitespace": True, "drop_conflicting_labels": True}


def test_k_outside_candidates_rejected(tmp_path):
    path = _write_modified(tmp_path, lambda c: c["compression"].update(k=7))
    with pytest.raises(ConfigError):
        load_config(path)


def test_seed_determinism_python_numpy():
    set_global_seed(123)
    a = (random.random(), np.random.rand(5))
    set_global_seed(123)
    b = (random.random(), np.random.rand(5))
    assert a[0] == b[0]
    np.testing.assert_array_equal(a[1], b[1])


def test_seed_determinism_torch():
    torch = pytest.importorskip("torch")
    set_global_seed(7)
    a = torch.randn(4, 3)
    set_global_seed(7)
    b = torch.randn(4, 3)
    assert torch.equal(a, b)
