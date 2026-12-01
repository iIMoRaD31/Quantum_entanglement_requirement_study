#!/usr/bin/env python
"""Step 5: circuit checks at the chosen k, before any training (CLAUDE.md 3.6, 3.8).

1. Equivalence: the torch simulator used for training vs Qiskit Statevector (the source of truth),
   <Z_i> on random inputs and weights, all four topologies. Must agree to equivalence.tol.
   (scripts/06_run_vqc.py repeats this check at every launch and refuses to train if it fails.)
2. Entangling capability (Meyer-Wallach) of each topology: the ansatz alone (no encoding),
   capability.n_samples random parameter sets uniform in [0, 2pi), Qiskit Statevector.
   Saved to results/tables/05_capability_k{k}.csv; the analysis uses it for "required capability".
Expressibility stays off (capability.expressibility.enabled: false).

Run from the project root:
    python -u scripts/05_circuit_checks.py 2>&1 | tee results/logs/05_circuit_checks.log
"""
from __future__ import annotations

import sys
import time

import pandas as pd

from qnlp_c1.capability import entangling_capability
from qnlp_c1.circuits import edge_list
from qnlp_c1.config import load_config
from qnlp_c1.train import check_equivalence
from qnlp_c1.utils import resolve_path


def main() -> int:
    cfg = load_config()
    k, layers = int(cfg["compression"]["k"]), int(cfg["circuit"]["layers"])
    topologies = list(cfg["circuit"]["topologies"])
    eq, cap = cfg["equivalence"], cfg["capability"]

    print(f"k = {k} qubits, L = {layers} layers, topologies {topologies}")
    print(f"\n1. Torch simulator vs Qiskit Statevector ({eq['samples']} random inputs, random weights):")
    diffs = check_equivalence(k, layers, topologies, int(eq["samples"]), int(eq["seed"]))
    ok = True
    for topology, d in diffs.items():
        good = d <= float(eq["tol"])
        ok &= good
        print(f"   {topology:9s} max |<Z> torch - <Z> Qiskit| = {d:.2e}  {'ok' if good else 'FAILED'}")
    if not ok:
        print(f"   EQUIVALENCE FAILED (tolerance {eq['tol']}): do not train. Paste this output to Claude.")
        return 1

    if cap["expressibility"]["enabled"]:
        print("\n   note: capability.expressibility.enabled is true, but expressibility is not implemented here")
    print(f"\n2. Entangling capability (Meyer-Wallach, ansatz only, {cap['n_samples']} random parameter sets):")
    rows = []
    for topology in topologies:
        start = time.perf_counter()
        r = entangling_capability(k, layers, topology, int(cap["n_samples"]), int(cap["seed"]))
        r["cnots_per_layer"] = len(edge_list(topology, k))
        rows.append(r)
        print(f"   {topology:9s} CNOTs/layer {r['cnots_per_layer']:2d}   capability {r['capability']:.4f} "
              f"(SD {r['sd']:.4f}, SEM {r['sem']:.4f})   {time.perf_counter() - start:.0f}s", flush=True)
    df = pd.DataFrame(rows)
    none_cap = df.loc[df.topology == "none", "capability"]
    if not none_cap.empty and float(none_cap.iloc[0]) != 0.0:
        print(f"   ERROR: 'none' must give exactly 0, got {float(none_cap.iloc[0])}. Paste this output to Claude.")
        return 1
    ordered = df.sort_values("capability")
    print("\n   differences between neighbors in capability (in units of their combined SEM):")
    # Bracket access: a row is a pandas Series, and `row.sem` would be Series.sem (a method), not the column.
    for (_, a), (_, b) in zip(ordered.iloc[:-1].iterrows(), ordered.iloc[1:].iterrows()):
        gap = b["capability"] - a["capability"]
        z = gap / ((a["sem"] ** 2 + b["sem"] ** 2) ** 0.5 or float("nan"))
        print(f"   {a['topology']:9s} -> {b['topology']:9s} +{gap:.4f}  ({z:.1f} SEM)")

    out = resolve_path(cfg["paths"]["results"]) / "tables" / f"05_capability_k{k}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    print(f"\nwrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
