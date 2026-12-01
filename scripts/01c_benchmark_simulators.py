#!/usr/bin/env python
"""Step 1c: benchmark the simulation routes on synthetic data (no real data needed).

For each route (torch simulator, and qiskit-machine-learning if installed), each candidate k
and each topology it:
  1. checks correctness: <Z_i> from the route vs Qiskit Statevector on random inputs and weights;
  2. times training (forward + backward + Adam step, batch size from config) and evaluation.
Then it prints worst-case runtime estimates (every run hits max_epochs) for the quick pass and
the full run, for several per-class train sizes, so sizes and k can be chosen with the cost known.

These timings describe this machine only. They are not results of the study.

Run from the project root:
    python -u scripts/01c_benchmark_simulators.py 2>&1 | tee results/logs/01c_benchmark.log
Torch route only:
    python -u scripts/01c_benchmark_simulators.py --routes torch
Output: results/benchmark/simulators.csv
"""
from __future__ import annotations

import argparse
import platform
import sys
import time
import traceback

import numpy as np
import pandas as pd
import torch
from torch import nn

from qnlp_c1.circuits import build_circuit, edge_list, z_expectations
from qnlp_c1.config import load_config
from qnlp_c1.simulator import TorchVQC
from qnlp_c1.utils import resolve_path, set_global_seed

ROUTES = ("torch", "qiskit_ml")
AGREEMENT_TOL = 1e-6


def make_model(route: str, n: int, layers: int, topology: str, init_std: float) -> nn.Module:
    if route == "torch":
        return TorchVQC(n, layers, topology, init_std)
    from qnlp_c1.qiskit_ml_route import QiskitMLVQC  # needs requirements-qiskit-ml.txt
    return QiskitMLVQC(n, layers, topology, init_std)


def agreement(model: nn.Module, n: int, layers: int, topology: str, n_samples: int,
              rng: np.random.Generator) -> float:
    """Max |<Z_i>_route - <Z_i>_Qiskit Statevector| over random inputs, at the model's weights."""
    qc, xp, wp = build_circuit(n, layers, topology)
    w = model.flat_weights().detach().numpy()
    x = rng.uniform(0, np.pi, size=(n_samples, n))
    with torch.no_grad():
        z_route = model.expectations(torch.tensor(x)).detach().numpy()
    z_ref = np.stack([z_expectations(qc, xp, wp, xi, w) for xi in x])
    return float(np.max(np.abs(z_route - z_ref)))


def time_route(model: nn.Module, x: torch.Tensor, y: torch.Tensor, batch_size: int, lr: float,
               max_batch_seconds: float) -> dict:
    """Seconds per training sample and per evaluation sample. The first batch is a warm-up."""
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.BCEWithLogitsLoss()

    def train_batch(xb, yb):
        opt.zero_grad()
        loss = loss_fn(model(xb), yb)
        loss.backward()
        opt.step()
        if not torch.isfinite(loss):
            raise FloatingPointError(f"non-finite loss {loss.item()}")

    t0 = time.perf_counter()
    train_batch(x[:batch_size], y[:batch_size])  # warm-up, also a slowness probe
    warmup = time.perf_counter() - t0
    if warmup > max_batch_seconds:
        return {"status": f"too slow: one batch took {warmup:.1f}s", "sec_per_train_sample": np.nan,
                "sec_per_eval_sample": np.nan}

    t0 = time.perf_counter()
    for start in range(0, len(x), batch_size):
        train_batch(x[start:start + batch_size], y[start:start + batch_size])
    sec_train = (time.perf_counter() - t0) / len(x)

    t0 = time.perf_counter()
    with torch.no_grad():
        for start in range(0, len(x), 256):
            model(x[start:start + 256])
    sec_eval = (time.perf_counter() - t0) / len(x)
    return {"status": "ok", "sec_per_train_sample": sec_train, "sec_per_eval_sample": sec_eval}


def run_hours(df_k: pd.DataFrame, train_pc: int, val_pc: int, test_pc: int, max_epochs: int,
              n_tasks: int, n_seeds: int) -> float:
    """Worst case: every (task, topology, seed) run trains for max_epochs and evaluates val each epoch."""
    per_topology = (max_epochs * (2 * train_pc * df_k["sec_per_train_sample"]
                                  + 2 * val_pc * df_k["sec_per_eval_sample"])
                    + 2 * test_pc * df_k["sec_per_eval_sample"])
    return float(per_topology.sum() * n_tasks * n_seeds / 3600)


def print_estimates(df: pd.DataFrame, cfg: dict, train_sizes: list[int]) -> None:
    s = cfg["split"]
    val_pc, test_pc = s["val_per_class"], s["test_per_class"]
    n_topologies = len(cfg["circuit"]["topologies"])
    print(f"\nWorst-case runtime estimates (single process, every run reaches max_epochs).")
    print(f"Assumes val = {val_pc} and test = {test_pc} per class (current config); "
          f"{n_topologies} topologies per task.")
    print(f"  quick pass: {len(cfg['quick_tasks'])} tasks x {len(cfg['quick']['seeds'])} seeds x "
          f"{cfg['quick']['max_epochs']} epochs")
    print(f"  full run:   {len(cfg['tasks'])} tasks x {len(cfg['train']['seeds'])} seeds x "
          f"{cfg['train']['max_epochs']} epochs")
    for route, df_route in df.groupby("route"):
        print(f"\n  route = {route}")
        print(f"  {'k':>3} {'train/class':>12} {'quick pass [h]':>15} {'full run [h]':>13}")
        for k, df_k in df_route.groupby("k"):
            if (df_k["status"] != "ok").any() or len(df_k) != n_topologies:
                print(f"  {k:>3} {'-':>12} {'(not timed for every topology)':>30}")
                continue
            for n_train in train_sizes:
                quick = run_hours(df_k, n_train, val_pc, test_pc, cfg["quick"]["max_epochs"],
                                  len(cfg["quick_tasks"]), len(cfg["quick"]["seeds"]))
                full = run_hours(df_k, n_train, val_pc, test_pc, cfg["train"]["max_epochs"],
                                 len(cfg["tasks"]), len(cfg["train"]["seeds"]))
                print(f"  {k:>3} {n_train:>12} {quick:>15.2f} {full:>13.2f}")


def main(argv=None) -> int:
    cfg = load_config()
    bcfg = cfg["benchmark"]
    parser = argparse.ArgumentParser(description="Step 1c: simulator benchmark.")
    parser.add_argument("--routes", nargs="+", choices=ROUTES, default=list(ROUTES))
    parser.add_argument("--ks", nargs="+", type=int, default=cfg["compression"]["candidate_ks"])
    parser.add_argument("--train-sizes", nargs="+", type=int, default=bcfg["candidate_train_per_class"],
                        help="per-class train sizes shown in the runtime table")
    args = parser.parse_args(argv)

    layers = cfg["circuit"]["layers"]
    topologies = cfg["circuit"]["topologies"]
    batch_size = cfg["train"]["batch_size"]
    lr = cfg["train"]["lr"]
    init_std = cfg["circuit"]["init_std"]

    print(f"python {platform.python_version()}, torch {torch.__version__}, "
          f"torch threads {torch.get_num_threads()}")
    try:
        import qiskit
        print(f"qiskit {qiskit.__version__}")
    except ImportError:
        print("qiskit NOT INSTALLED")
    print(f"layers={layers}, batch_size={batch_size}, lr={lr}, ks={args.ks}, topologies={topologies}")

    rows = []
    for route in args.routes:
        print(f"\n=== route: {route}")
        if route == "qiskit_ml":
            try:
                import qiskit_machine_learning
                from qnlp_c1.qiskit_ml_route import exact_gradient
                print(f"qiskit-machine-learning {qiskit_machine_learning.__version__}")
                print(f"gradient: {exact_gradient()[1]}")
            except ImportError as exc:
                print(f"skipped: qiskit-machine-learning not installed ({exc})")
                continue
        n_timing = bcfg["timing_samples"] if route == "torch" else bcfg["qiskit_timing_samples"]
        too_slow = False
        for k in sorted(args.ks):
            for topology in topologies:
                row = {"route": route, "k": k, "topology": topology, "layers": layers,
                       "cnots_per_layer": len(edge_list(topology, k)), "timing_samples": n_timing}
                if too_slow:
                    row.update(status="skipped: smaller k was already too slow",
                               sec_per_train_sample=np.nan, sec_per_eval_sample=np.nan,
                               agreement_max_abs_diff=np.nan)
                    rows.append(row)
                    continue
                try:
                    set_global_seed(0)
                    rng = np.random.default_rng(0)
                    model = make_model(route, k, layers, topology, init_std)
                    diff = agreement(model, k, layers, topology, bcfg["agreement_samples"], rng)
                    row["agreement_max_abs_diff"] = diff
                    x = torch.tensor(rng.uniform(0, np.pi, size=(n_timing, k)))
                    y = torch.tensor(rng.integers(0, 2, size=n_timing), dtype=torch.float64)
                    row.update(time_route(model, x, y, batch_size, lr, bcfg["max_batch_seconds"]))
                    if diff > AGREEMENT_TOL:
                        row["status"] = f"WRONG: differs from Qiskit by {diff:.2e}"
                    if row["status"].startswith("too slow"):
                        too_slow = True
                except Exception as exc:
                    traceback.print_exc(file=sys.stdout)
                    row.update(status=f"error: {type(exc).__name__}: {str(exc)[:150]}",
                               sec_per_train_sample=np.nan, sec_per_eval_sample=np.nan)
                rows.append(row)
                print(f"  k={k:>2} {topology:9s} cnots/layer={row['cnots_per_layer']:>3} "
                      f"agree={row.get('agreement_max_abs_diff', np.nan):.1e} "
                      f"train={row['sec_per_train_sample'] * 1e3:8.3f} ms/sample "
                      f"eval={row['sec_per_eval_sample'] * 1e3:8.3f} ms/sample  {row['status']}")

    if not rows:
        print("nothing was benchmarked")
        return 1
    df = pd.DataFrame(rows)
    out = resolve_path(cfg["paths"]["results"]) / "benchmark" / "simulators.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    print(f"\nwrote {out}")
    print_estimates(df, cfg, args.train_sizes)
    return 0 if (df["status"] == "ok").all() else 1


if __name__ == "__main__":
    sys.exit(main())
