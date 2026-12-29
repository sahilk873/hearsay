"""Where provenance variables become decodable, and how their subspaces sit relative to each other."""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def _probe():
    return make_pipeline(StandardScaler(), LogisticRegression(C=0.01, max_iter=2000))


def layerwise_probe(train: np.ndarray, y_train: np.ndarray, test: np.ndarray, y_test: np.ndarray,
                    seed: int = 0) -> pd.DataFrame:
    """Held-out accuracy per layer, next to a probe trained on shuffled labels.

    Arrays are [n, layers, d]. The caller passes test data with unseen items and
    an unseen phrasing, so a probe that keys on wording fails.
    """
    rng = np.random.default_rng(seed)
    shuffled = rng.permutation(y_train)
    rows = []
    for layer in range(train.shape[1]):
        real = _probe().fit(train[:, layer], y_train).score(test[:, layer], y_test)
        control = _probe().fit(train[:, layer], shuffled).score(test[:, layer], y_test)
        rows.append(dict(layer=layer, accuracy=real, control=control))
    return pd.DataFrame(rows)


def emergence_layer(probe: pd.DataFrame, threshold: float = 0.9) -> int | None:
    """First layer from which accuracy stays above threshold."""
    ok = probe.sort_values("layer").accuracy.to_numpy() >= threshold
    sustained = np.logical_and.accumulate(ok[::-1])[::-1]
    return int(probe.layer.min() + np.argmax(sustained)) if sustained.any() else None


def principal_cosines(a: torch.Tensor, b: torch.Tensor) -> np.ndarray:
    """Cosines of the principal angles between two orthonormal bases (1 = shared direction)."""
    return torch.linalg.svdvals(a.double().T @ b.double()).clamp(0, 1).numpy()


def overlap(a: torch.Tensor, b: torch.Tensor) -> float:
    """Mean squared principal cosine, in [0, 1]. Random subspaces give about max(rank) / d."""
    return float(np.mean(principal_cosines(a, b) ** 2))


def overlap_matrix(subspaces: Mapping[str, torch.Tensor]) -> pd.DataFrame:
    names = list(subspaces)
    return pd.DataFrame([[overlap(subspaces[i], subspaces[j]) for j in names] for i in names], names, names)
