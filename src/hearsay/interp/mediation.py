"""Causal mediation through a subspace, and the causal selectivity matrix.

Treatment X is who speaks, mediator M is the residual stream's component inside
a provenance subspace, outcome Y is the log-odds of the asserted option.

    total     TE  = Y(user, M(user))  - Y(third, M(third))
    indirect  NIE = Y(third, M(user)) - Y(third, M(third))
    direct    NDE = Y(user, M(third)) - Y(third, M(third))

The model is deterministic and we set M ourselves, so these are computed, not
estimated under no-confounding assumptions. TE - NIE - NDE is the interaction.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd
import torch

from hearsay.interp.pairs import Pair, capture, pair_batches
from hearsay.interp.patching import hook_name
from hearsay.interp.subspace import interchange_hook, random_subspace
from hearsay.models import last_logits


@torch.no_grad()
def mediate(bridge, pairs: Sequence[Pair], layer: int, subspaces: Mapping[str, torch.Tensor],
            span: str = "statement", site: str = "resid_post", batch_size: int = 16) -> pd.DataFrame:
    """Per-pair TE / NIE / NDE for each named subspace.

    Only statement tokens are touched by default. At the final token, late-layer
    differences between speakers already contain the decision itself, and a
    subspace fitted there would mediate the effect trivially.
    """
    name = hook_name(site, layer)
    rows = []
    for batch in pair_batches(bridge, pairs, batch_size):
        mask = batch.clean.spans[span]
        logits1, act1 = capture(bridge, batch.clean, [name])
        logits0, act0 = capture(bridge, batch.corrupt, [name])
        y11, y00 = batch.margin(logits1), batch.margin(logits0)
        for label, q in subspaces.items():
            y01 = batch.margin(last_logits(bridge, batch.corrupt, [(name, interchange_hook(act1[name], q, mask))]))
            y10 = batch.margin(last_logits(bridge, batch.clean, [(name, interchange_hook(act0[name], q, mask))]))
            cols = [v.cpu().tolist() for v in (y11 - y00, y01 - y00, y10 - y00)]
            rows += [
                dict(subspace=label, item_id=p.clean.item_id, te=te, nie=nie, nde=nde)
                for p, te, nie, nde in zip(batch.pairs, *cols, strict=True)
            ]
    return pd.DataFrame(rows)


def summarise(df: pd.DataFrame, n: int = 2000, seed: int = 0, level: float = 0.95) -> pd.DataFrame:
    """Item-bootstrap intervals for each subspace's effects and proportion mediated (NIE / TE)."""
    rng = np.random.default_rng(seed)
    a, z = (1 - level) / 2, (1 + level) / 2
    out = []
    for label, g in df.groupby("subspace", sort=False):
        m = g.groupby("item_id")[["te", "nie", "nde"]].mean().to_numpy()
        draws = m[rng.integers(0, len(m), (n, len(m)))].mean(1)
        point = m.mean(0)
        row = {"subspace": label, "n_items": len(m)}
        for j, k in enumerate(("te", "nie", "nde")):
            row |= {k: point[j], f"{k}_lo": np.quantile(draws[:, j], a), f"{k}_hi": np.quantile(draws[:, j], z)}
        ratio = draws[:, 1] / draws[:, 0]
        row |= {"prop": point[1] / point[0], "prop_lo": np.quantile(ratio, a), "prop_hi": np.quantile(ratio, z)}
        out.append(row)
    return pd.DataFrame(out)


def random_controls(d: int, rank: int, n: int = 10, seed: int = 0) -> dict[str, torch.Tensor]:
    return {f"random_{i}": random_subspace(d, rank, seed + i) for i in range(n)}


def selectivity_matrix(bridge, pairs_by_contrast: Mapping[str, Sequence[Pair]], subspaces: Mapping[str, torch.Tensor],
                       layer: int, n: int = 2000, level: float = 0.95, **kw) -> pd.DataFrame:
    """Swap subspace i, measure its effect on contrast j.

    Disentangled provenance gives a diagonal matrix. Off-diagonal mass is causal
    entanglement: for instance, swapping "who said it" also moving the effect of
    the track record. Raw nats are kept beside the share, because a share is
    meaningless when a contrast has no total effect to begin with.
    """
    rows = []
    for contrast, pairs in pairs_by_contrast.items():
        s = summarise(mediate(bridge, pairs, layer, subspaces, **kw), n, level=level)
        rows += [dict(contrast=contrast, subspace=r.subspace, share=r.prop, share_lo=r.prop_lo, share_hi=r.prop_hi,
                      nie=r.nie, te=r.te, te_lo=r.te_lo) for r in s.itertuples()]
    return pd.DataFrame(rows)
