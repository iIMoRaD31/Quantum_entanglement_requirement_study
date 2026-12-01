"""VQC training (CLAUDE.md 3.5) and the bookkeeping of the full run.

One job = one (task, topology, seed). Every job sees the same data, k, circuit template, optimizer
and budget (rule 3). The seed changes the parameter initialization and the batch order only.

Training: Adam, batch size 32, BCE-with-logits loss, at most max_epochs epochs. After every epoch
the validation loss is computed; training stops when it has not improved for `patience` epochs,
and the weights of the best epoch are restored (checked: the restored model must reproduce the
best validation loss exactly). Logged per epoch: train loss (mean over the epoch's batches),
validation loss and accuracy, and the mean gradient norm of the quantum parameters (a
trainability check: very small norms would hint at a barren plateau).
"""
from __future__ import annotations

import copy
import json
import os
import time

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score
from sklearn.pipeline import Pipeline
from torch import nn

from qnlp_c1.circuits import build_circuit, edge_list, z_expectations
from qnlp_c1.compress import variant_steps
from qnlp_c1.predict import require_locked_prediction
from qnlp_c1.simulator import RDTYPE, TorchVQC
from qnlp_c1.utils import resolve_path, set_global_seed

VQC_VARIANT = "pca_angle"   # the VQC input: StandardScaler -> PCA(k) -> min-max to [0, pi], clipped


# ----------------------------------------------------------------------------- guard

def start_guard(cfg: dict) -> tuple:
    """Refuse to train without a valid locked prediction (CLAUDE.md rule 2). Returns (path, payload)."""
    path, payload = require_locked_prediction(cfg)
    if int(payload["k"]) != int(cfg["compression"]["k"]):
        raise RuntimeError(f"the locked prediction is for k={payload['k']}, the config has k={cfg['compression']['k']}")
    return path, payload


# ----------------------------------------------------------------------------- data

def compress_splits(cfg: dict, k: int, X_train: np.ndarray, others: dict) -> tuple:
    """Fit the VQC compression on the training split ONLY; transform the other splits with it.

    Returns (Z_train, {name: Z}, fitted pipeline). Held-out rows are clipped to the angle range.
    """
    pipe = Pipeline(variant_steps(cfg, k, VQC_VARIANT)).fit(X_train)
    low, high = (float(v) for v in cfg["compression"]["scale_to"])
    out = {}
    for name, X in [("train", X_train)] + list(others.items()):
        Z = pipe.transform(X)
        assert Z.shape == (len(X), k), f"{name}: compressed shape {Z.shape}"
        assert Z.min() >= low - 1e-9 and Z.max() <= high + 1e-9, f"{name}: angles outside [{low}, {high}]"
        out[name] = Z
    return out.pop("train"), out, pipe


def prepare_task(cfg: dict, task: str, k: int) -> dict:
    """{split: (Z, y)} for train/val/test of one task, compressed leak-free."""
    from qnlp_c1.embed import load_embeddings, load_split

    cached = load_embeddings(cfg, task)
    raw = {split: load_split(cfg, task, split, cached=cached) for split in ("train", "val", "test")}
    Z_train, others, _ = compress_splits(cfg, k, raw["train"][0], {s: raw[s][0] for s in ("val", "test")})
    return {"train": (Z_train, raw["train"][1]), "val": (others["val"], raw["val"][1]),
            "test": (others["test"], raw["test"][1])}


# ----------------------------------------------------------------------------- training

class EarlyStopping:
    """Stop when the validation loss has not improved (strictly) for `patience` epochs."""

    def __init__(self, patience: int):
        assert patience >= 1, f"patience must be >= 1, got {patience}"
        self.patience, self.best, self.wait = patience, float("inf"), 0

    def step(self, val_loss: float) -> tuple[bool, bool]:
        """(improved, stop) after one epoch."""
        if not np.isfinite(val_loss):
            raise FloatingPointError(f"non-finite validation loss {val_loss}")
        if val_loss < self.best:
            self.best, self.wait = val_loss, 0
            return True, False
        self.wait += 1
        return False, self.wait >= self.patience


@torch.no_grad()
def evaluate(model: nn.Module, Z: torch.Tensor, y: torch.Tensor, chunk: int = 1024) -> dict:
    """Mean BCE loss, accuracy and predicted labels (logit > 0 means class 1)."""
    model.eval()
    logits = torch.cat([model(Z[i:i + chunk]) for i in range(0, len(Z), chunk)])
    loss = nn.functional.binary_cross_entropy_with_logits(logits, y).item()
    pred = (logits > 0).to(y.dtype)
    return {"loss": float(loss), "acc": float((pred == y).double().mean().item()), "pred": pred.numpy()}


def train_one(data: dict, *, n: int, layers: int, topology: str, seed: int, lr: float, batch_size: int,
              max_epochs: int, patience: int, init_std: float, on_epoch=None) -> tuple[dict, list, nn.Module]:
    """Train one VQC. data = {split: (Z, y)}. Returns (metrics, per-epoch history, model with best weights)."""
    t = {s: (torch.as_tensor(Z, dtype=RDTYPE), torch.as_tensor(y, dtype=RDTYPE)) for s, (Z, y) in data.items()}
    for s, (Z, y) in t.items():
        assert Z.dim() == 2 and Z.shape[1] == n and len(Z) == len(y), f"{s}: Z {tuple(Z.shape)}, y {tuple(y.shape)}"
        assert set(torch.unique(y).tolist()) <= {0.0, 1.0}, f"{s}: labels must be 0/1"
    Z_tr, y_tr = t["train"]

    set_global_seed(seed)                       # parameter initialization
    model = TorchVQC(n, layers, topology, init_std)
    gen = torch.Generator().manual_seed(seed)   # batch order
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.BCEWithLogitsLoss()
    stopper = EarlyStopping(patience)
    best_state, best_epoch, history = None, 0, []

    start = time.perf_counter()
    for epoch in range(1, max_epochs + 1):
        t_epoch = time.perf_counter()
        model.train()
        order = torch.randperm(len(Z_tr), generator=gen)
        total, norms = 0.0, []
        for i in range(0, len(order), batch_size):
            idx = order[i:i + batch_size]
            opt.zero_grad()
            loss = loss_fn(model(Z_tr[idx]), y_tr[idx])
            if not torch.isfinite(loss):
                raise FloatingPointError(f"non-finite training loss at epoch {epoch}")
            loss.backward()
            norms.append(float(torch.sqrt(sum((p.grad ** 2).sum() for p in model.quantum_parameters()))))
            opt.step()
            total += loss.item() * len(idx)
        val = evaluate(model, *t["val"])
        improved, stop = stopper.step(val["loss"])
        if improved:
            best_state, best_epoch = copy.deepcopy(model.state_dict()), epoch
        row = {"epoch": epoch, "train_loss": total / len(Z_tr), "val_loss": val["loss"], "val_acc": val["acc"],
               "mean_grad_norm": float(np.mean(norms)), "improved": improved,
               "seconds": time.perf_counter() - t_epoch}
        history.append(row)
        if on_epoch is not None:
            on_epoch(row)
        if stop:
            break
    train_time = time.perf_counter() - start

    model.load_state_dict(best_state)
    t_eval = time.perf_counter()
    res = {s: evaluate(model, *t[s]) for s in ("train", "val", "test")}
    assert abs(res["val"]["loss"] - stopper.best) < 1e-9, \
        f"restoring the best weights failed: val loss {res['val']['loss']} != best {stopper.best}"
    y_test = data["test"][1]
    metrics = {
        "n_qubits": n, "layers": layers, "topology": topology, "seed": seed,
        "best_epoch": best_epoch, "epochs_run": len(history), "stopped_early": len(history) < max_epochs,
        "train_acc": res["train"]["acc"], "val_acc": res["val"]["acc"], "test_acc": res["test"]["acc"],
        "test_macro_f1": float(f1_score(y_test, res["test"]["pred"], average="macro")),
        "train_loss": res["train"]["loss"], "val_loss": res["val"]["loss"], "test_loss": res["test"]["loss"],
        "n_params": sum(p.numel() for p in model.parameters()),
        "train_time": train_time, "eval_time": time.perf_counter() - t_eval,
        "sec_per_epoch": train_time / len(history),
        "mean_grad_norm": float(np.mean([h["mean_grad_norm"] for h in history])),
    }
    assert metrics["n_params"] == 2 * n * layers + n + 1, metrics["n_params"]
    return metrics, history, model


# ----------------------------------------------------------------------------- equivalence check

def check_equivalence(n: int, layers: int, topologies, samples: int, seed: int) -> dict:
    """Max |<Z_i> torch - <Z_i> Qiskit Statevector| per topology, at random weights and inputs."""
    rng = np.random.default_rng(seed)
    out = {}
    for topology in topologies:
        model = TorchVQC(n, layers, topology)
        w = rng.uniform(-np.pi, np.pi, 2 * n * layers)
        with torch.no_grad():
            model.theta.copy_(torch.tensor(np.stack([w[2 * n * l:2 * n * l + n] for l in range(layers)])))
            model.phi.copy_(torch.tensor(np.stack([w[2 * n * l + n:2 * n * (l + 1)] for l in range(layers)])))
        assert np.allclose(model.flat_weights().detach().numpy(), w), "weight order mismatch"
        qc, xp, wp = build_circuit(n, layers, topology)
        assert len(edge_list(topology, n)) == sum(inst.operation.name == "cx" for inst in qc.data) // layers
        x = rng.uniform(0, np.pi, size=(samples, n))
        with torch.no_grad():
            z_torch = model.expectations(torch.tensor(x)).numpy()
        z_qiskit = np.stack([z_expectations(qc, xp, wp, xi, w) for xi in x])
        out[topology] = float(np.max(np.abs(z_torch - z_qiskit)))
    return out


# ----------------------------------------------------------------------------- bookkeeping

def run_paths(cfg: dict, smoke: bool = False) -> dict:
    root = resolve_path(cfg["paths"]["results"]) / ("smoke" if smoke else "")
    return {"runs": root / ("runs_smoke.csv" if smoke else "runs.csv"), "epochs": root / "epochs",
            "models": root / "models"}


def job_name(task: str, topology: str, seed: int) -> str:
    return f"{task}__{topology}__s{seed}"


def run_signature(cfg: dict, task: str, pool_sha: str, prediction_name: str, max_epochs: int, patience: int) -> str:
    """Everything a stored run depends on; rows with another signature were made with other settings."""
    tr = cfg["train"]
    return json.dumps({"task": task, "pool_sha256": pool_sha, "embedder": cfg["embedder"]["name"],
                       "split": cfg["split"], "k": cfg["compression"]["k"], "scale_to": cfg["compression"]["scale_to"],
                       "layers": cfg["circuit"]["layers"], "init_std": cfg["circuit"]["init_std"],
                       "simulator": cfg["simulator"], "lr": tr["lr"], "batch_size": tr["batch_size"],
                       "max_epochs": max_epochs, "patience": patience, "prediction": prediction_name},
                      sort_keys=True)


def read_runs(path) -> pd.DataFrame:
    return pd.read_csv(path) if path.exists() else pd.DataFrame()


def append_run(path, row: dict) -> pd.DataFrame:
    """Add one finished job to the runs CSV (atomic rewrite: never a half-written file)."""
    df = read_runs(path)
    if not df.empty:
        same = (df["task"] == row["task"]) & (df["topology"] == row["topology"]) & (df["seed"] == row["seed"])
        df = df[~same]
    df = pd.concat([df, pd.DataFrame([row])], ignore_index=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    df.to_csv(tmp, index=False)
    os.replace(tmp, path)
    return df


def save_job_files(paths: dict, name: str, history: list, model: nn.Module, meta: dict) -> None:
    for key in ("epochs", "models"):
        paths[key].mkdir(parents=True, exist_ok=True)
    pd.DataFrame(history).to_csv(paths["epochs"] / f"{name}.csv", index=False)
    torch.save({"state_dict": model.state_dict(), "meta": meta}, paths["models"] / f"{name}.pt")
