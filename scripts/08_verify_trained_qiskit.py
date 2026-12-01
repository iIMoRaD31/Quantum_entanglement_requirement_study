#!/usr/bin/env python
"""Step 8 (optional, after training): re-evaluate trained circuits with Qiskit Statevector.

For every saved model in results/models/ (or --limit N of them), it rebuilds the circuit in Qiskit
(the source of truth) with the trained weights, evaluates <Z_i> on the first analysis.verify_samples
test inputs, and compares them, and the resulting logits and predicted labels, with the torch
simulator that was used for training. Expected: agreement to equivalence.tol and identical labels.

Run from the project root:
    python -u scripts/08_verify_trained_qiskit.py 2>&1 | tee results/logs/08_verify_trained.log
    python -u scripts/08_verify_trained_qiskit.py --limit 8
"""
from __future__ import annotations

import argparse
import sys

import numpy as np
import torch

from qnlp_c1.circuits import build_circuit, z_expectations
from qnlp_c1.config import load_config
from qnlp_c1.simulator import TorchVQC
from qnlp_c1.train import prepare_task, run_paths


def main(argv=None) -> int:
    cfg = load_config()
    parser = argparse.ArgumentParser(description="Re-evaluate trained circuits with Qiskit.")
    parser.add_argument("--limit", type=int, default=None, help="only the first N saved models")
    args = parser.parse_args(argv)
    k, layers = int(cfg["compression"]["k"]), int(cfg["circuit"]["layers"])
    n_samples, tol = int(cfg["analysis"]["verify_samples"]), float(cfg["equivalence"]["tol"])
    files = sorted(run_paths(cfg)["models"].glob("*.pt"))[: args.limit]
    if not files:
        print("no saved models in results/models/ yet")
        return 1
    data, worst, failures = {}, 0.0, 0
    for f in files:
        saved = torch.load(f, map_location="cpu")
        meta = saved["meta"]
        task, topology = meta["task"], meta["topology"]
        if task not in data:
            data[task] = prepare_task(cfg, task, k)
        model = TorchVQC(k, layers, topology)
        model.load_state_dict(saved["state_dict"])
        x = data[task]["test"][0][:n_samples]
        with torch.no_grad():
            z_torch = model.expectations(torch.tensor(x)).numpy()
            logit_torch = model(torch.tensor(x)).numpy()
        qc, xp, wp = build_circuit(k, layers, topology)
        w = model.flat_weights().detach().numpy()
        z_qiskit = np.stack([z_expectations(qc, xp, wp, xi, w) for xi in x])
        with torch.no_grad():
            logit_qiskit = model.readout(torch.tensor(z_qiskit)).squeeze(-1).numpy()
        d = float(np.max(np.abs(z_torch - z_qiskit)))
        same_labels = bool(np.array_equal(logit_torch > 0, logit_qiskit > 0))
        worst = max(worst, d)
        ok = d <= tol and same_labels
        failures += not ok
        print(f"  {f.stem:45s} max |dZ| {d:.1e}  max |d logit| {np.max(np.abs(logit_torch - logit_qiskit)):.1e}  "
              f"labels {'identical' if same_labels else 'DIFFER'}  {'ok' if ok else 'FAILED'}", flush=True)
    print(f"\n  {len(files)} models checked on {n_samples} test inputs each; worst |dZ| {worst:.1e}; "
          f"{failures} failed (tolerance {tol})")
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
