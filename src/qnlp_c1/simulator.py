"""Batched PyTorch statevector simulator that mirrors circuits.build_circuit exactly.

Why it exists: training needs gradients over batches of 32. Autograd through a small exact
simulator is much faster than evaluating Qiskit circuits sample by sample. It is trusted only
because tests/test_circuits.py checks it against Qiskit's Statevector (to 1e-6), including
gradients against the parameter-shift rule.

State layout: tensor [batch, 2**n], complex128, basis index in Qiskit's little-endian order
(qubit q = bit q of the index), so states compare directly with Statevector.data.
complex128 is used throughout: at these sizes the cost is small and the 1e-6 check is safe.
"""
from __future__ import annotations

import torch
from torch import nn

from qnlp_c1.circuits import edge_list

CDTYPE = torch.complex128
RDTYPE = torch.float64


def ry_matrix(angle: torch.Tensor) -> torch.Tensor:
    """RY(a) = [[cos a/2, -sin a/2], [sin a/2, cos a/2]]; angle [...] -> [..., 2, 2]."""
    c, s = torch.cos(angle / 2), torch.sin(angle / 2)
    m = torch.stack([torch.stack([c, -s], dim=-1), torch.stack([s, c], dim=-1)], dim=-2)
    return m.to(CDTYPE)


def rz_matrix(angle: torch.Tensor) -> torch.Tensor:
    """RZ(a) = diag(e^{-ia/2}, e^{+ia/2}) (Qiskit's convention, including global phase)."""
    e = torch.exp(-0.5j * angle.to(CDTYPE))
    zero = torch.zeros_like(e)
    return torch.stack([torch.stack([e, zero], dim=-1), torch.stack([zero, torch.conj(e)], dim=-1)], dim=-2)


def apply_single_qubit(state: torch.Tensor, gate: torch.Tensor, qubit: int, n: int) -> torch.Tensor:
    """Apply a 2x2 gate ([2,2] shared, or [B,2,2] per sample) to one qubit.

    With little-endian indexing, index = high * 2**(q+1) + bit * 2**q + low, so viewing the
    state as [B, high, bit, low] puts qubit q on its own axis.
    """
    b = state.shape[0]
    s = state.reshape(b, 2 ** (n - 1 - qubit), 2, 2 ** qubit)
    if gate.dim() == 2:
        s = torch.einsum("ab,xhbl->xhal", gate, s)
    else:
        s = torch.einsum("xab,xhbl->xhal", gate, s)
    return s.reshape(b, 2 ** n)


def cnot_permutation(edges: list[tuple[int, int]], n: int) -> torch.Tensor:
    """One entangling layer as an index permutation: new_state = state[:, perm].

    A CNOT only permutes basis states (b -> b XOR (bit_c(b) << t)), so a whole sequence of
    CNOTs is one permutation. With gates g1..gm applied in order, new[b] = old[g1(...gm(b))],
    hence the reversed loop.
    """
    perm = torch.arange(2 ** n)
    for control, target in reversed(edges):
        perm = perm ^ (((perm >> control) & 1) << target)
    return perm


def z_sign_matrix(n: int) -> torch.Tensor:
    """[2**n, n]: entry (b, q) = +1 if bit q of b is 0, else -1 (the eigenvalue of Z_q)."""
    idx = torch.arange(2 ** n).unsqueeze(1)
    bits = (idx >> torch.arange(n).unsqueeze(0)) & 1
    return (1 - 2 * bits).to(RDTYPE)


class TorchVQC(nn.Module):
    """Angle encoding -> L x (RY, RZ, CNOT layer) -> <Z_i> for all i -> Linear(n, 1) logit."""

    def __init__(self, n: int, layers: int, topology: str, init_std: float = 0.1):
        super().__init__()
        self.n, self.layers, self.topology = n, layers, topology
        self.edges = edge_list(topology, n)
        # Quantum parameters ~ N(0, init_std^2) (CLAUDE.md 3.4). Seed beforehand for reproducibility.
        self.theta = nn.Parameter(torch.randn(layers, n, dtype=RDTYPE) * init_std)
        self.phi = nn.Parameter(torch.randn(layers, n, dtype=RDTYPE) * init_std)
        self.readout = nn.Linear(n, 1, dtype=RDTYPE)  # PyTorch default init
        self.register_buffer("perm", cnot_permutation(self.edges, n), persistent=False)
        self.register_buffer("z_signs", z_sign_matrix(n), persistent=False)

    def quantum_parameters(self) -> list[nn.Parameter]:
        return [self.theta, self.phi]

    def flat_weights(self) -> torch.Tensor:
        """Quantum weights in circuits.build_circuit order: per layer [theta (n), phi (n)]."""
        return torch.cat([torch.cat([self.theta[l], self.phi[l]]) for l in range(self.layers)])

    def _check_input(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() != 2 or x.shape[1] != self.n:
            raise ValueError(f"expected x of shape [batch, {self.n}], got {tuple(x.shape)}")
        return x.to(RDTYPE)

    def statevector(self, x: torch.Tensor) -> torch.Tensor:
        x = self._check_input(x)
        n = self.n
        state = torch.zeros(x.shape[0], 2 ** n, dtype=CDTYPE, device=x.device)
        state[:, 0] = 1.0
        encoding = ry_matrix(x)  # [B, n, 2, 2]: per-sample RY(x_i)
        for q in range(n):
            state = apply_single_qubit(state, encoding[:, q], q, n)
        for layer in range(self.layers):
            # RY first, then RZ, on each qubit: combined matrix RZ @ RY.
            gates = rz_matrix(self.phi[layer]) @ ry_matrix(self.theta[layer])  # [n, 2, 2]
            for q in range(n):
                state = apply_single_qubit(state, gates[q], q, n)
            if self.edges:
                state = state[:, self.perm]
        return state

    def expectations(self, x: torch.Tensor) -> torch.Tensor:
        """<Z_i> for every qubit, shape [B, n]."""
        state = self.statevector(x)
        probs = state.real ** 2 + state.imag ** 2  # not abs(): its gradient is undefined at 0
        return probs @ self.z_signs

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Logits, shape [B] (use with BCEWithLogitsLoss)."""
        return self.readout(self.expectations(x)).squeeze(-1)
