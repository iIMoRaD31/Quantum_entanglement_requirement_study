"""Entangling capability of each topology (CLAUDE.md 3.8), computed with Qiskit's Statevector.

Quantum background, briefly: a state of n qubits is a "product state" if each qubit can be
described on its own; otherwise the qubits are entangled. Meyer-Wallach measures this:
    Q(psi) = 2 * (1 - (1/n) * sum_k Tr(rho_k^2))
where rho_k is the state of qubit k alone (the reduced density matrix) and Tr(rho_k^2) its
purity. A qubit that is not entangled with the rest is pure (purity 1), so a product state has
Q = 0; a Bell or GHZ state has every qubit maximally mixed (purity 1/2), so Q = 1.

Entangling capability of a circuit = the mean of Q over random parameters, uniform in [0, 2pi),
on the ANSATZ only (no data encoding), after Sim, Johnson & Aspuru-Guzik (2019).
"""
from __future__ import annotations

import numpy as np

from qnlp_c1.circuits import build_circuit, n_quantum_params, statevector


def qubit_purity(state: np.ndarray, qubit: int, n: int) -> float:
    """Tr(rho_k^2) of one qubit. Little-endian: qubit k is bit k of the index (Qiskit's order)."""
    psi = np.asarray(state, dtype=complex).reshape([2] * n)   # axis a = bit n-1-a of the index
    m = np.moveaxis(psi, n - 1 - qubit, 0).reshape(2, -1)
    rho = m @ m.conj().T
    return float(np.real(np.sum(np.abs(rho) ** 2)))


def meyer_wallach(state: np.ndarray) -> float:
    state = np.asarray(state, dtype=complex).ravel()
    n = int(round(np.log2(state.size)))
    assert 2 ** n == state.size and n >= 1, f"state length {state.size} is not a power of 2"
    assert abs(np.vdot(state, state) - 1) < 1e-9, "state is not normalized"
    purities = [qubit_purity(state, k, n) for k in range(n)]
    q = 2.0 * (1.0 - float(np.mean(purities)))
    if abs(q) < 1e-12:   # floating-point noise of a product state: report exactly 0
        return 0.0
    return float(min(max(q, 0.0), 1.0))


def entangling_capability(n: int, layers: int, topology: str, n_samples: int, seed: int) -> dict:
    """Mean (and SD, SEM) of Meyer-Wallach over random ansatz parameters."""
    qc, xp, wp = build_circuit(n, layers, topology, encode=False)
    rng = np.random.default_rng(seed)
    x = np.zeros(n)   # not in the circuit (encode=False); bind() skips it
    values = np.array([meyer_wallach(statevector(qc, xp, wp, x, rng.uniform(0, 2 * np.pi, n_quantum_params(n, layers))))
                       for _ in range(n_samples)])
    return {"topology": topology, "n_qubits": n, "layers": layers, "n_samples": n_samples, "seed": seed,
            "capability": float(values.mean()), "sd": float(values.std(ddof=1)),
            "sem": float(values.std(ddof=1) / np.sqrt(n_samples))}
