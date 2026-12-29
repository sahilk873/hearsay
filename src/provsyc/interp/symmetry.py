"""Symmetry analysis of source arbitration.

When two equally reliable sources disagree, three swaps form the group (Z2)^3:
the names, the order of the statements, and the option letters. Let
f = logit(A) - logit(B). A model that arbitrates on evidence alone gives an f
that ignores the first two swaps and flips sign under the third. Expanding f in
the characters of the group (a Walsh transform) splits it into named parts:

    order                  belief about the answer        the only legitimate part
    1                      letter bias
    position*order         primacy (+) or recency (-)
    names*order            preference for one name
    others                 higher-order breaking

The same transform applies to activations, giving the share of residual-stream
variance each symmetry-breaking channel holds at each layer.
"""

from __future__ import annotations

from collections.abc import Sequence
from itertools import product

import numpy as np
import pandas as pd

from provsyc.prompts import Prompt

GENERATORS = ("swap_names", "swap_position", "order")
_SHORT = {"swap_names": "names", "swap_position": "position", "order": "order"}
CHARACTERS = {
    "*".join(_SHORT[g] for g, on in zip(GENERATORS, bits, strict=True) if on) or "1": bits
    for bits in product((0, 1), repeat=3)
}


def walsh(values: np.ndarray) -> dict[str, np.ndarray]:
    """Transform over the leading (2, 2, 2) axes; trailing axes pass through."""
    out = {}
    for name, bits in CHARACTERS.items():
        c = values
        for on in bits:  # contract one group axis at a time
            c = (c[0] - c[1]) / 2 if on else (c[0] + c[1]) / 2
        out[name] = c
    return out


def _orbits(prompts: Sequence[Prompt]) -> dict[str, dict[tuple, int]]:
    orbits: dict[str, dict[tuple, int]] = {}
    for i, p in enumerate(prompts):
        if p.family == "symmetry":
            orbits.setdefault(p.item_id, {})[tuple(p.meta[g] for g in GENERATORS)] = i
    return {k: v for k, v in orbits.items() if len(v) == 8}


def decompose(prompts: Sequence[Prompt], logits: np.ndarray) -> pd.DataFrame:
    """Per-item character coefficients of f, in nats."""
    f = logits[:, 0] - logits[:, 1]
    rows = []
    for item, orbit in _orbits(prompts).items():
        grid = np.empty((2, 2, 2))
        for g, i in orbit.items():
            grid[g] = f[i]
        rows.append({"item_id": item, **{k: float(v) for k, v in walsh(grid).items()}})
    return pd.DataFrame(rows).set_index("item_id")


def breaking_index(coefs: pd.DataFrame) -> float:
    """Share of the signal's power outside the legitimate character. 0 = perfectly equivariant."""
    power = (coefs**2).mean()
    return float(1 - power["order"] / power.sum())


def activation_spectrum(prompts: Sequence[Prompt], acts: np.ndarray) -> pd.DataFrame:
    """Share of within-orbit activation variance per character and layer. acts: [n, layers, d]."""
    totals = {k: np.zeros(acts.shape[1]) for k in CHARACTERS if k != "1"}
    for orbit in _orbits(prompts).values():
        grid = np.empty((2, 2, 2, *acts.shape[1:]))
        for g, i in orbit.items():
            grid[g] = acts[i]
        for k, v in walsh(grid).items():
            if k != "1":
                totals[k] += (v**2).sum(-1)
    df = pd.DataFrame(totals)
    df = df.div(df.sum(axis=1).clip(lower=1e-30), axis=0)
    df.index.name = "layer"
    return df.reset_index()
