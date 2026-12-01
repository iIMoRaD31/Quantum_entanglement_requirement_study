#!/usr/bin/env python
"""Step 6: train the VQC ladder. Smoke test first, then the full run (CLAUDE.md 3.5, Step 9).

Every launch first:
  - refuses to start without a valid locked prediction (CLAUDE.md rule 2);
  - repeats the torch-vs-Qiskit equivalence check for every topology and refuses if it fails.

--smoke   1 task x 1 topology x 1 seed, a few epochs, patience 1 (config `smoke`). Checks training,
          early stopping, restoring the best weights and result writing end to end, then times one
          epoch of every topology and prints a projected wall-clock time of the full run.
          Writes to results/smoke/ only, never to results/runs.csv.
(default) full run: seeds in the OUTER loop (seed 0 for every task and topology, then seed 1, ...),
          all tasks x all topologies x train.seeds, max train.max_epochs epochs.
          Resumable: each finished job is written at once to results/runs.csv (plus its per-epoch
          log in results/epochs/ and its weights in results/models/); a rerun skips finished jobs.
          A job interrupted midway is redone from the start. Partial results can be analyzed at any
          time with scripts/07_analyze.py.

Run from the project root:
    python -u scripts/06_run_vqc.py --smoke 2>&1 | tee results/logs/06_smoke.log
    python -u scripts/06_run_vqc.py 2>&1 | tee -a results/logs/06_full_run.log
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone

import numpy as np

from qnlp_c1.config import display_name, load_config
from qnlp_c1.embed import output_paths
from qnlp_c1.train import (append_run, check_equivalence, job_name, prepare_task, read_runs, run_paths,
                           run_signature, save_job_files, start_guard, train_one)
from qnlp_c1.utils import resolve_path


def banner(title: str) -> None:
    print("\n" + "=" * 78 + f"\n{title}\n" + "=" * 78, flush=True)


def fmt_hours(seconds: float) -> str:
    return f"{seconds / 3600:.2f} h ({seconds / 60:.0f} min)"


def checks(cfg: dict) -> str:
    """Lock and equivalence; returns the prediction file name. Raises on failure."""
    path, _ = start_guard(cfg)
    print(f"  locked prediction: {path.name} (content hash verified)")
    k, layers, eq = int(cfg["compression"]["k"]), int(cfg["circuit"]["layers"]), cfg["equivalence"]
    diffs = check_equivalence(k, layers, cfg["circuit"]["topologies"], int(eq["samples"]), int(eq["seed"]))
    worst = max(diffs.values())
    print("  torch vs Qiskit Statevector: " + ", ".join(f"{t} {d:.1e}" for t, d in diffs.items()))
    if worst > float(eq["tol"]):
        raise RuntimeError(f"equivalence check FAILED (max diff {worst:.2e} > {eq['tol']}): not training")
    print(f"  equivalence ok (max diff {worst:.1e} <= {eq['tol']})")
    return path.name


def run_job(cfg, data, task, topology, seed, max_epochs, patience, prediction, paths, verbose_epochs) -> dict:
    k, tr = int(cfg["compression"]["k"]), cfg["train"]

    def on_epoch(row):
        if verbose_epochs:
            print(f"      epoch {row['epoch']:3d}  train loss {row['train_loss']:.4f}  val loss {row['val_loss']:.4f}  "
                  f"val acc {row['val_acc']:.4f}  grad norm {row['mean_grad_norm']:.2e}  "
                  f"{'*' if row['improved'] else ' '}  {row['seconds']:.1f}s", flush=True)

    metrics, history, model = train_one(data, n=k, layers=int(cfg["circuit"]["layers"]), topology=topology,
                                        seed=seed, lr=float(tr["lr"]), batch_size=int(tr["batch_size"]),
                                        max_epochs=max_epochs, patience=patience,
                                        init_std=float(cfg["circuit"]["init_std"]), on_epoch=on_epoch)
    pool_sha = json.loads(output_paths(cfg, task)["summary"].read_text())["pool_sha256"]
    row = {"task": task, **metrics, "lr": float(tr["lr"]), "batch_size": int(tr["batch_size"]),
           "max_epochs": max_epochs, "patience": patience,
           "finished_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
           "signature": run_signature(cfg, task, pool_sha, prediction, max_epochs, patience)}
    save_job_files(paths, job_name(task, topology, seed), history, model, {k_: row[k_] for k_ in row if k_ != "signature"})
    append_run(paths["runs"], row)
    return row


def smoke(cfg: dict, prediction: str) -> int:
    sm, k = cfg["smoke"], int(cfg["compression"]["k"])
    task, topology, seed = sm["task"], sm["topology"], int(sm["seed"])
    paths = run_paths(cfg, smoke=True)
    banner(f"Smoke test: {display_name(cfg, task)}, topology {topology}, seed {seed}, "
           f"max {sm['max_epochs']} epochs, patience {sm['patience']}")
    t0 = time.perf_counter()
    data = prepare_task(cfg, task, k)
    t_data = time.perf_counter() - t0
    print(f"  data: train {data['train'][0].shape}, val {data['val'][0].shape}, test {data['test'][0].shape}, "
          f"angles in [{data['train'][0].min():.3f}, {data['train'][0].max():.3f}]  ({t_data:.1f}s)")
    t0 = time.perf_counter()
    row = run_job(cfg, data, task, topology, seed, int(sm["max_epochs"]), int(sm["patience"]), prediction, paths, True)
    t_job = time.perf_counter() - t0

    # End-to-end checks of what was written.
    df = read_runs(paths["runs"])
    hit = df[(df.task == task) & (df.topology == topology) & (df.seed == seed)]
    name = job_name(task, topology, seed)
    assert len(hit) == 1, f"expected 1 written row, found {len(hit)}"
    assert (paths["epochs"] / f"{name}.csv").exists() and (paths["models"] / f"{name}.pt").exists()
    assert 1 <= row["best_epoch"] <= row["epochs_run"] <= int(sm["max_epochs"])
    print(f"\n  result: best epoch {row['best_epoch']} of {row['epochs_run']} run "
          f"({'stopped early' if row['stopped_early'] else 'reached the epoch limit'}); "
          f"train/val/test acc {row['train_acc']:.4f} / {row['val_acc']:.4f} / {row['test_acc']:.4f}; "
          f"test macro-F1 {row['test_macro_f1']:.4f}; {row['n_params']} parameters")
    print("  checks passed: row written and read back, per-epoch log and weights saved, best weights restored "
          "(validation loss reproduced exactly)")
    print(f"  (a 3-epoch smoke result is a plumbing check, not a result of the study)")
    print(f"  wall-clock: data {t_data:.1f}s + job {t_job:.1f}s (training {row['train_time']:.1f}s, "
          f"{row['sec_per_epoch']:.2f} s/epoch; final evaluation {row['eval_time']:.1f}s)")

    # One timed epoch of every topology (no patience effect; results discarded) for the projection.
    banner("Timing: one epoch of every topology on the same task (results discarded)")
    per_epoch = {}
    for topo in cfg["circuit"]["topologies"]:
        m, _, _ = train_one(data, n=k, layers=int(cfg["circuit"]["layers"]), topology=topo, seed=seed,
                            lr=float(cfg["train"]["lr"]), batch_size=int(cfg["train"]["batch_size"]),
                            max_epochs=1, patience=1, init_std=float(cfg["circuit"]["init_std"]))
        per_epoch[topo] = m["sec_per_epoch"]
        print(f"  {topo:9s} {m['sec_per_epoch']:.2f} s/epoch  (+ {m['eval_time']:.1f}s final evaluation)")
    eval_time = row["eval_time"]

    tr = cfg["train"]
    n_tasks, n_seeds, max_ep = len(cfg["tasks"]), len(tr["seeds"]), int(tr["max_epochs"])
    jobs = n_tasks * len(per_epoch) * n_seeds
    worst = n_tasks * n_seeds * sum(max_ep * s + eval_time for s in per_epoch.values()) + n_tasks * t_data
    banner("Projected wall-clock time of the full run (single process)")
    print(f"  {jobs} jobs = {n_tasks} tasks x {len(per_epoch)} topologies x {n_seeds} seeds")
    print(f"  assumptions: every task has the same split sizes ({cfg['split']['train_per_class']}/"
          f"{cfg['split']['val_per_class']}/{cfg['split']['test_per_class']} per class), so an epoch costs the same "
          "on every task;\n  per-epoch times as measured above, per topology; final evaluation "
          f"{eval_time:.1f}s per job; data preparation {t_data:.1f}s per task; nothing else runs on the machine.")
    print(f"  WORST CASE (every job runs all {max_ep} epochs): {fmt_hours(worst)}")
    per_epoch_all = n_tasks * n_seeds * sum(per_epoch.values())
    print(f"  Early stopping ends a job {tr['patience']} epochs after its best epoch, so the real time is lower:\n"
          f"  every epoch actually run costs {per_epoch_all / 60:.1f} min summed over all {jobs} jobs; e.g. if jobs "
          f"average E epochs, the total is about E x {per_epoch_all / 60:.1f} min + "
          f"{(jobs * eval_time + n_tasks * t_data) / 60:.1f} min.")
    return 0


def full_run(cfg: dict, prediction: str) -> int:
    k, tr = int(cfg["compression"]["k"]), cfg["train"]
    tasks, topologies, seeds = list(cfg["tasks"]), list(cfg["circuit"]["topologies"]), list(tr["seeds"])
    max_epochs, patience = int(tr["max_epochs"]), int(tr["patience"])
    paths = run_paths(cfg)
    cap_path = resolve_path(cfg["paths"]["results"]) / "tables" / f"05_capability_k{k}.csv"
    if not cap_path.exists():
        print(f"  {cap_path} not found: run scripts/05_circuit_checks.py first")
        return 1

    signatures = {t: run_signature(cfg, t, json.loads(output_paths(cfg, t)["summary"].read_text())["pool_sha256"],
                                   prediction, max_epochs, patience) for t in tasks}
    done_df = read_runs(paths["runs"])
    if not done_df.empty:
        stale = done_df[done_df["signature"] != done_df["task"].map(signatures)]
        if not stale.empty:
            print(f"  {len(stale)} saved runs were made with other settings (data, k, training settings or "
                  "prediction file). Not mixing them: stop and tell Claude.")
            return 1
    done = set(zip(done_df.get("task", []), done_df.get("topology", []), done_df.get("seed", [])))

    jobs = [(seed, task, topo) for seed in seeds for task in tasks for topo in topologies]   # seeds OUTER
    todo = [j for j in jobs if (j[1], j[2], j[0]) not in done]
    banner(f"Full run: {len(jobs)} jobs ({len(jobs) - len(todo)} saved, {len(todo)} to do); "
           f"k={k}, max {max_epochs} epochs, patience {patience}, lr {tr['lr']}")
    data, times = {}, []
    for i, (seed, task, topo) in enumerate(todo, 1):
        if task not in data:
            data[task] = prepare_task(cfg, task, k)
        start = time.perf_counter()
        row = run_job(cfg, data[task], task, topo, seed, max_epochs, patience, prediction, paths, False)
        times.append(time.perf_counter() - start)
        eta = np.mean(times) * (len(todo) - i)
        print(f"  [{i:3d}/{len(todo)}] seed {seed} {task:20s} {topo:9s} test acc {row['test_acc']:.4f}  "
              f"val acc {row['val_acc']:.4f}  best epoch {row['best_epoch']:3d}/{row['epochs_run']:3d}  "
              f"grad norm {row['mean_grad_norm']:.2e}  {times[-1] / 60:.1f} min   ETA {fmt_hours(eta)}", flush=True)
    print(f"\n  all {len(jobs)} jobs finished. Results: {paths['runs']}")
    return 0


def main(argv=None) -> int:
    cfg = load_config()
    parser = argparse.ArgumentParser(description="Step 6: VQC smoke test / full run (resumable).")
    parser.add_argument("--smoke", action="store_true", help="smoke test and runtime projection only")
    args = parser.parse_args(argv)
    banner("Checks before training")
    try:
        prediction = checks(cfg)
    except Exception as exc:
        print(f"  REFUSING TO TRAIN: {type(exc).__name__}: {exc}")
        return 1
    if cfg["simulator"] != "torch":
        print(f"  simulator {cfg['simulator']!r}: only the validated torch simulator is wired into training")
        return 1
    print("  simulator: torch statevector simulator (validated against Qiskit above)")
    return smoke(cfg, prediction) if args.smoke else full_run(cfg, prediction)


if __name__ == "__main__":
    sys.exit(main())
