"""Leak-free compression of the 768-d embeddings to k features (CLAUDE.md 3.3).

StandardScaler -> PCA(k), always inside an sklearn Pipeline, so that whatever fits the
pipeline (a CV fold, or the training split) is the only data the scaler and PCA ever see.

Feature variants for the classical measures (Step 3 headroom, Step 4; decided 2026-10-29):
  pca        StandardScaler -> PCA(k)
  pca_angle  pca, then min-max scaling of each feature to compression.scale_to ([0, pi]) with the
             min/max of the data the pipeline is fitted on, and clipping of anything outside.
             These are exactly the rotation angles the VQC receives (one RY angle per qubit).
"""
from __future__ import annotations

from sklearn.decomposition import PCA
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, StandardScaler

VARIANTS = ("pca", "pca_angle")


def compression_steps(k: int, method: str = "pca", angle_range: tuple | None = None) -> list:
    """The (name, transformer) steps that turn embeddings into k features.

    angle_range=(low, high) appends the min-max scaling to angles (the pca_angle variant).
    """
    if method != "pca":
        # NCA is a robustness option only (CLAUDE.md 3.3) and is not implemented yet.
        raise ValueError(f"compression.method {method!r} is not implemented; only 'pca'")
    if isinstance(k, bool) or not isinstance(k, int) or k < 1:
        raise ValueError(f"k must be a positive int, got {k!r}")
    # svd_solver='full' is exact and deterministic, so no random_state is needed.
    steps = [("scale", StandardScaler()), ("pca", PCA(n_components=k, svd_solver="full"))]
    if angle_range is not None:
        low, high = (float(v) for v in angle_range)
        assert low < high, f"angle range must be (low, high) with low < high, got {angle_range}"
        # clip=True: values outside the fitted min/max (held-out rows) are clipped to [low, high],
        # as CLAUDE.md 3.3 prescribes for val/test. (MinMaxScaler's clip exists since sklearn 0.24.)
        steps.append(("angle", MinMaxScaler(feature_range=(low, high), clip=True)))
    return steps


def variant_steps(cfg: dict, k: int, variant: str) -> list:
    """compression_steps for a named feature variant (see the module docstring)."""
    if variant not in VARIANTS:
        raise ValueError(f"feature variant must be one of {VARIANTS}, got {variant!r}")
    comp = cfg["compression"]
    return compression_steps(k, comp["method"], comp["scale_to"] if variant == "pca_angle" else None)


def compression_pipeline(k: int, method: str = "pca") -> Pipeline:
    return Pipeline(compression_steps(k, method))


def variance_retained(X_train, k: int) -> float:
    """Share of the standardized training variance kept by the first k principal components."""
    pipe = compression_pipeline(k).fit(X_train)
    return float(pipe.named_steps["pca"].explained_variance_ratio_.sum())
