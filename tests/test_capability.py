"""Meyer-Wallach entangling capability (CLAUDE.md 3.8)."""
import numpy as np
import pytest

from qnlp_c1.capability import entangling_capability, meyer_wallach, qubit_purity


def test_product_state_is_zero():
    plus = np.array([1, 1]) / np.sqrt(2)
    state = np.kron(np.kron(plus, np.array([1, 0])), np.array([np.cos(0.3), np.sin(0.3)]))
    assert meyer_wallach(state) == 0.0


def test_bell_and_ghz_are_one():
    bell = np.array([1, 0, 0, 1]) / np.sqrt(2)
    ghz = np.zeros(8)
    ghz[0] = ghz[7] = 1 / np.sqrt(2)
    assert meyer_wallach(bell) == pytest.approx(1.0)
    assert meyer_wallach(ghz) == pytest.approx(1.0)


def test_purity_uses_little_endian_qubit_index():
    # |q1 q0> = |0>|+>: qubit 0 is |+>, qubit 1 is |0>; both pure, but check the right reduced state is read.
    plus = np.array([1, 1]) / np.sqrt(2)
    state = np.kron(np.array([1, 0]), plus)   # index = 2*q1 + q0
    assert qubit_purity(state, 0, 2) == pytest.approx(1.0) and qubit_purity(state, 1, 2) == pytest.approx(1.0)
    # entangle only qubits 0 and 1 of three; qubit 2 stays pure
    bell = np.array([1, 0, 0, 1]) / np.sqrt(2)
    state3 = np.kron(np.array([1, 0]), bell)   # qubit 2 = |0>, qubits 0-1 Bell
    assert qubit_purity(state3, 2, 3) == pytest.approx(1.0)
    assert qubit_purity(state3, 0, 3) == pytest.approx(0.5) and qubit_purity(state3, 1, 3) == pytest.approx(0.5)


def test_topology_capabilities():
    none = entangling_capability(4, 2, "none", n_samples=50, seed=0)
    full = entangling_capability(4, 2, "full", n_samples=50, seed=0)
    assert none["capability"] == 0.0 and none["sd"] == 0.0
    assert 0.0 < full["capability"] <= 1.0
