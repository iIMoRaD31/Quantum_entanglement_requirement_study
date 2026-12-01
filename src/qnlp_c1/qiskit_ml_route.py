"""Simulation route (a): qiskit-machine-learning EstimatorQNN + TorchConnector (CLAUDE.md 3.6).

Optional: needs `pip install -r requirements-qiskit-ml.txt`. Every import is inside a function
so the rest of the project works without these packages.

VERSION ASSUMPTIONS (unverified; written against the documented APIs, not run):
- qiskit 2.x removed the V1 `Estimator`; we pass the V2 `qiskit.primitives.StatevectorEstimator`
  (exact, noiseless) and assume EstimatorQNN accepts a V2 estimator.
- An exact statevector gradient `ReverseEstimatorGradient` is looked up first in
  `qiskit_machine_learning.gradients`, then in `qiskit_algorithms.gradients`. If neither
  exists, EstimatorQNN's default (parameter-shift, slow) is used and reported.
- EstimatorQNN returns one output per observable, in the order given.
- TorchConnector(qnn, initial_weights=...) exposes the quantum weights as `.weight`.
"""
from __future__ import annotations

import numpy as np
import torch
from torch import nn

from qnlp_c1.circuits import build_circuit, n_quantum_params, z_observables


def exact_gradient():
    """Return (gradient object or None, description)."""
    for module in ("qiskit_machine_learning.gradients", "qiskit_algorithms.gradients"):
        try:
            mod = __import__(module, fromlist=["ReverseEstimatorGradient"])
            return mod.ReverseEstimatorGradient(), f"{module}.ReverseEstimatorGradient (exact)"
        except (ImportError, AttributeError):
            continue
        except Exception as exc:  # found but could not be constructed
            return None, f"{module}.ReverseEstimatorGradient failed: {type(exc).__name__}: {exc}"
    return None, "default gradient of EstimatorQNN (parameter-shift; slow)"


class QiskitMLVQC(nn.Module):
    """Same model as simulator.TorchVQC, but the quantum part runs through qiskit-machine-learning."""

    def __init__(self, n: int, layers: int, topology: str, init_std: float = 0.1):
        super().__init__()
        from qiskit.primitives import StatevectorEstimator
        from qiskit_machine_learning.connectors import TorchConnector
        from qiskit_machine_learning.neural_networks import EstimatorQNN

        self.n = n
        self.gradient, self.gradient_name = exact_gradient()
        qc, x, w = build_circuit(n, layers, topology)
        kwargs = dict(circuit=qc, estimator=StatevectorEstimator(), observables=z_observables(n),
                      input_params=list(x), weight_params=list(w))
        if self.gradient is not None:
            kwargs["gradient"] = self.gradient
        qnn = EstimatorQNN(**kwargs)
        # Same initial distribution as TorchVQC; uses NumPy's global state (seeded by set_global_seed).
        init = np.random.normal(0.0, init_std, size=n_quantum_params(n, layers))
        self.quantum = TorchConnector(qnn, initial_weights=init)
        self.readout = nn.Linear(n, 1, dtype=torch.float64)

    def flat_weights(self) -> torch.Tensor:
        return self.quantum.weight.detach().to(torch.float64)

    def expectations(self, x: torch.Tensor) -> torch.Tensor:
        z = self.quantum(x.to(torch.float64)).to(torch.float64)
        if z.shape != (x.shape[0], self.n):
            raise RuntimeError(f"EstimatorQNN output shape {tuple(z.shape)}, expected {(x.shape[0], self.n)}")
        return z

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.readout(self.expectations(x)).squeeze(-1)
