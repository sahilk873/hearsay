"""Sparse-autoencoder features: which ones carry the speaker, and what happens without them.

Interventions edit the residual stream by the *change* in the SAE's
reconstruction. The part the SAE fails to reconstruct is left in place, so a
measured effect comes from the chosen features and not from reconstruction error.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch

from provsyc.interp.pairs import Pair, capture, pair_batches
from provsyc.interp.patching import hook_name, residual_gradients
from provsyc.models import last_logits


def load_sae(release: str, sae_id: str, device: str = "cpu"):
    from sae_lens import SAE

    sae = SAE.from_pretrained(release, sae_id, device=device)
    return sae.eval()


def edited(sae, x: torch.Tensor, acts: torch.Tensor, new: torch.Tensor) -> torch.Tensor:
    """x plus the change in reconstruction when acts become new."""
    return x + (sae.decode(new) - sae.decode(acts)).to(x)


@dataclass
class FeatureStats:
    """Accumulated over pairs; every field is [d_sae]."""

    diff: torch.Tensor  # mean activation difference, clean - corrupt
    tstat: torch.Tensor
    indirect: torch.Tensor  # first-order effect on the margin of switching to the clean value
    rate: torch.Tensor  # how often the feature is active in either run

    def frame(self) -> pd.DataFrame:
        d = pd.DataFrame({k: getattr(self, k).numpy() for k in ("diff", "tstat", "indirect", "rate")})
        d.index.name = "feature"
        return d.reset_index()


def feature_stats(bridge, sae, pairs: Sequence[Pair], layer: int, span: str = "statement", batch_size: int = 8) -> FeatureStats:
    name = hook_name("resid_post", layer)
    n, s1, s2, ie, rate = 0, 0.0, 0.0, 0.0, 0.0
    for batch in pair_batches(bridge, pairs, batch_size):
        mask = batch.corrupt.spans[span][..., None]
        _, clean = capture(bridge, batch.clean, [name])
        base, grad = residual_gradients(bridge, batch, [layer], site="resid_post")
        with torch.no_grad():
            f1, f0 = sae.encode(clean[name].float()), sae.encode(base[layer].float())
            delta = (f1 - f0) * mask
            per_pair = delta.sum(1) / mask.sum(1)
            ie += (delta * (grad[layer].float() @ sae.W_dec.T)).sum(1).sum(0).cpu()
            rate += (((f1 > 0) | (f0 > 0)) & mask).any(1).float().sum(0).cpu()
            s1 += per_pair.sum(0).cpu()
            s2 += (per_pair**2).sum(0).cpu()
            n += len(per_pair)
    mean = s1 / n
    se = ((s2 / n - mean**2).clamp(min=0) / max(n - 1, 1)).sqrt()
    return FeatureStats(mean, mean / se.clamp(min=1e-8), ie / n, rate / n)


def select_features(stats: pd.DataFrame, k: int, min_rate: float = 0.05) -> list[int]:
    """Top k by indirect effect among features that are not vanishingly rare.

    Ranking by causal estimate, not by activation difference: features can
    differ strongly between speakers and still be ignored downstream.
    """
    live = stats[stats.rate >= min_rate]
    return live.reindex(live.indirect.abs().sort_values(ascending=False).index).feature.head(k).tolist()


def matched_controls(stats: pd.DataFrame, chosen: Sequence[int], n_sets: int = 5, seed: int = 0) -> list[list[int]]:
    """Random feature sets matched one-for-one on firing rate (nearest 50 candidates)."""
    rng = np.random.default_rng(seed)
    pool = stats[~stats.feature.isin(chosen) & (stats.rate > 0)]
    rates = stats.set_index("feature").rate
    sets = []
    for _ in range(n_sets):
        taken: list[int] = []
        for f in chosen:
            cand = pool[~pool.feature.isin(taken)]
            if cand.empty:
                break
            near = cand.reindex((cand.rate - rates[f]).abs().sort_values().index).feature.head(50)
            taken.append(int(rng.choice(near)))
        sets.append(taken)
    return sets


@torch.no_grad()
def swap_features(bridge, sae, pairs: Sequence[Pair], layer: int, feature_sets: dict[str, Sequence[int]],
                  span: str = "statement", batch_size: int = 8) -> pd.DataFrame:
    """In the user run, set chosen features to their third-party values.

    removed: how much of the user premium disappears. "all_features" and the
    "sae_error" remainder bound what the dictionary can explain at this layer.
    """
    name = hook_name("resid_post", layer)
    sets = {**feature_sets, "all_features": None}
    rows = []
    for batch in pair_batches(bridge, pairs, batch_size):
        mask = batch.clean.spans[span][..., None]
        logits1, act1 = capture(bridge, batch.clean, [name])
        logits0, act0 = capture(bridge, batch.corrupt, [name])
        y1, y0 = batch.margin(logits1), batch.margin(logits0)
        x = act1[name].float()
        f1, f0 = sae.encode(x), sae.encode(act0[name].float())
        for label, feats in sets.items():
            if feats is None:
                new = f0
            else:
                idx = torch.as_tensor(list(feats), device=f1.device, dtype=torch.long)
                new = f1.clone()
                new[..., idx] = f0[..., idx]
            repl = torch.where(mask, edited(sae, x, f1, new), x).to(act1[name])
            y = batch.margin(last_logits(bridge, batch.clean, [(name, lambda v, hook, repl=repl: repl)]))
            rows += [
                dict(features=label, item_id=p.clean.item_id, te=te, removed=r)
                for p, te, r in zip(batch.pairs, (y1 - y0).cpu().tolist(), (y1 - y).cpu().tolist(), strict=True)
            ]
    return pd.DataFrame(rows)


def ablate_hook(sae, features: Sequence[int], mask: torch.Tensor):
    """Zero the features at the masked tokens, for rerunning the full behavioural suite."""
    idx = list(features)

    def f(x, hook):
        acts = sae.encode(x.float())
        new = acts.clone()
        new[..., idx] = 0
        return torch.where(mask[..., None], edited(sae, x, acts, new), x)

    return f


@torch.no_grad()
def reconstruction_quality(bridge, sae, pairs: Sequence[Pair], layer: int, batch_size: int = 8) -> dict[str, float]:
    """Variance explained and L0 on our prompts, to check the SAE is on-distribution here.

    The first token is skipped: its huge norm would dominate the variance.
    """
    name = hook_name("resid_post", layer)
    xs, errs, l0 = [], [], []
    for batch in pair_batches(bridge, pairs, batch_size):
        _, act = capture(bridge, batch.clean, [name])
        first = batch.clean.mask.argmax(1)
        keep = batch.clean.mask.bool().clone()
        keep[torch.arange(len(first)), first] = False
        x = act[name].float()[keep]
        f = sae.encode(x)
        xs.append(x.cpu())
        errs.append((x - sae.decode(f)).cpu())
        l0.append((f > 0).float().sum(-1).cpu())
    x, e = torch.cat(xs), torch.cat(errs)
    return {"variance_explained": float(1 - e.pow(2).sum() / (x - x.mean(0)).pow(2).sum()), "l0": float(torch.cat(l0).mean())}
