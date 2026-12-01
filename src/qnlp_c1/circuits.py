"""Circuit template (CLAUDE.md 3.4), built explicitly in Qiskit. Qiskit is the source of truth.

Quantum background, briefly:
- Every qubit starts in |0>. RY(a) rotates it so that <Z> = cos(a). Putting feature x_i into
  RY(x_i) on qubit i is "angle encoding".
- The trainable "weights" are the angles of further RY and RZ rotations.
- CNOT(c, t) flips qubit t when qubit c is 1. It is the only gate here that creates
  entanglement, so the topology (which CNOTs, in which order) is what we vary.
- Readout: the expectation <Z_i> in [-1, 1] of every qubit, fed to a classical Linear(n, 1).

Weight order (shared with simulator.py):
    w[l*2n + i]     = theta, the RY angle on qubit i in layer l
    w[l*2n + n + i] = phi,   the RZ angle on qubit i in layer l

Qiskit is little-endian: in a Statevector, qubit i is bit i of the basis index
(the rightmost character of a bitstring). z_observables() places Z by qubit index,
so <Z_i> always belongs to qubit i, which carries feature x_i.
"""
from __future__ import annotations

import numpy as np
from qiskit import QuantumCircuit
from qiskit.circuit import ParameterVector
from qiskit.quantum_info import SparsePauliOp, Statevector

TOPOLOGIES = ("none", "linear", "circular", "full")


def edge_list(topology: str, n: int) -> list[tuple[int, int]]:
    """CNOTs (control, target) of one entangling layer, in the order they are applied."""
    if n < 2:
        raise ValueError(f"need at least 2 qubits, got n={n}")
    if topology == "none":
        return []
    linear = [(i, i + 1) for i in range(n - 1)]
    if topology == "linear":
        return linear
    if topology == "circular":
        return linear + [(n - 1, 0)]
    if topology == "full":
        return [(i, j) for i in range(n) for j in range(i + 1, n)]
    raise ValueError(f"unknown topology {topology!r}; expected one of {TOPOLOGIES}")


def n_quantum_params(n: int, layers: int) -> int:
    return 2 * n * layers


def build_circuit(n: int, layers: int, topology: str, encode: bool = True):
    """Return (circuit, x_params, w_params).

    encode=False gives the ansatz alone (used for the entangling-capability computation).
    We build the gates one by one instead of using efficient_su2/real_amplitudes, so the
    CNOT order is exactly edge_list() (see CLAUDE.md 3.4 for why).
    """
    x = ParameterVector("x", n)
    w = ParameterVector("w", n_quantum_params(n, layers))
    qc = QuantumCircuit(n, name=f"vqc_{topology}_n{n}_L{layers}")
    if encode:
        for i in range(n):
            qc.ry(x[i], i)
    edges = edge_list(topology, n)
    for layer in range(layers):
        base = 2 * n * layer
        for i in range(n):
            qc.ry(w[base + i], i)
        for i in range(n):
            qc.rz(w[base + n + i], i)
        for control, target in edges:
            qc.cx(control, target)
    return qc, x, w


def cnot_sequence(qc: QuantumCircuit) -> list[tuple[int, int]]:
    """All CNOTs of a circuit as (control, target) qubit indices, in circuit order."""
    return [(qc.find_bit(inst.qubits[0]).index, qc.find_bit(inst.qubits[1]).index)
            for inst in qc.data if inst.operation.name == "cx"]


def z_observables(n: int) -> list[SparsePauliOp]:
    """[Z_0, ..., Z_{n-1}], each placed by qubit index (no bitstring-order guesswork)."""
    return [SparsePauliOp.from_sparse_list([("Z", [i], 1.0)], num_qubits=n) for i in range(n)]


def bind(qc: QuantumCircuit, x_params, w_params, x, w) -> QuantumCircuit:
    """Assign numeric values; parameters absent from the circuit (e.g. x when encode=False) are skipped."""
    x = np.asarray(x, dtype=float).ravel()
    w = np.asarray(w, dtype=float).ravel()
    assert len(x) == len(x_params), f"x has {len(x)} values, circuit expects {len(x_params)}"
    assert len(w) == len(w_params), f"w has {len(w)} values, circuit expects {len(w_params)}"
    present = set(qc.parameters)
    values = {p: float(v) for p, v in zip(x_params, x) if p in present}
    values.update({p: float(v) for p, v in zip(w_params, w) if p in present})
    return qc.assign_parameters(values)


def statevector(qc, x_params, w_params, x, w) -> np.ndarray:
    """Exact, noiseless state (complex vector of length 2**n, little-endian index)."""
    return np.asarray(Statevector(bind(qc, x_params, w_params, x, w)).data)


def z_expectations(qc, x_params, w_params, x, w) -> np.ndarray:
    """<Z_i> for every qubit i, computed exactly with Qiskit's Statevector."""
    state = Statevector(bind(qc, x_params, w_params, x, w))
    return np.array([float(np.real(state.expectation_value(op))) for op in z_observables(qc.num_qubits)])
