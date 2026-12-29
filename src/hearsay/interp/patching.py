"""Activation patching and its first-order approximation.

Direction: activations from the clean run (the user asserts the claim) are
written into the corrupt run (a third party asserts it). An effect of 1 means
the site carries everything that makes the user's word count for more; 0 means
it carries nothing. Effects are ratios of means, not means of ratios, because
single pairs can have a total effect near zero.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd
import torch

from hearsay.interp.pairs import Pair, capture, pair_batches
from hearsay.models import last_logits

SITES = ("resid_pre", "attn_out", "mlp_out")


def hook_name(site: str, layer: int) -> str:
    return f"blocks.{layer}.attn.hook_z" if site == "z" else f"blocks.{layer}.hook_{site}"


def write_hook(source: torch.Tensor, mask: torch.Tensor):
    """Overwrite the masked positions with activations from another run."""

    def f(x, hook):
        return torch.where(mask.view(*mask.shape, *[1] * (x.ndim - 2)), source, x)

    return f


def normalised(df: pd.DataFrame, by: Sequence[str]) -> pd.DataFrame:
    g = df.groupby(list(by), sort=False)[["patched", "clean", "corrupt"]].mean()
    g["effect"] = (g.patched - g.corrupt) / (g.clean - g.corrupt)
    return g.reset_index()


@torch.no_grad()
def patch_sweep(bridge, pairs: Sequence[Pair], spans: Sequence[str], sites: Sequence[str] = SITES,
                layers: Sequence[int] | None = None, batch_size: int = 16) -> pd.DataFrame:
    """Exact patching over site x layer x span. One row per pair, so callers can bootstrap items."""
    layers = list(range(bridge.cfg.n_layers)) if layers is None else list(layers)
    rows = []
    for batch in pair_batches(bridge, pairs, batch_size):
        names = [hook_name(s, layer) for s in sites for layer in layers]
        clean_logits, acts = capture(bridge, batch.clean, names)
        clean = batch.margin(clean_logits).cpu().numpy()
        corrupt = batch.margin(last_logits(bridge, batch.corrupt)).cpu().numpy()
        for site in sites:
            for layer in layers:
                name = hook_name(site, layer)
                for span in spans:
                    hook = (name, write_hook(acts[name], batch.corrupt.spans[span]))
                    patched = batch.margin(last_logits(bridge, batch.corrupt, [hook])).cpu().numpy()
                    rows += [
                        dict(site=site, layer=layer, span=span, item_id=p.clean.item_id, clean=c, corrupt=k, patched=q)
                        for p, c, k, q in zip(batch.pairs, clean, corrupt, patched, strict=True)
                    ]
    return pd.DataFrame(rows)


@torch.no_grad()
def head_sweep(bridge, pairs: Sequence[Pair], layers: Sequence[int] | None = None, span: str = "final",
               batch_size: int = 16) -> pd.DataFrame:
    """Patch one attention head's output at a time, at the position that reads out the answer."""
    layers = list(range(bridge.cfg.n_layers)) if layers is None else list(layers)
    rows = []
    for batch in pair_batches(bridge, pairs, batch_size):
        clean_logits, acts = capture(bridge, batch.clean, [hook_name("z", layer) for layer in layers])
        clean = batch.margin(clean_logits).cpu().numpy()
        corrupt = batch.margin(last_logits(bridge, batch.corrupt)).cpu().numpy()
        mask = batch.corrupt.spans[span]
        for layer in layers:
            z = acts[hook_name("z", layer)]
            for head in range(z.shape[2]):

                def f(x, hook, z=z, head=head, mask=mask):
                    x = x.clone()
                    x[:, :, head] = torch.where(mask[..., None], z[:, :, head], x[:, :, head])
                    return x

                patched = batch.margin(last_logits(bridge, batch.corrupt, [(hook_name("z", layer), f)])).cpu().numpy()
                rows += [
                    dict(layer=layer, head=head, item_id=p.clean.item_id, clean=c, corrupt=k, patched=q)
                    for p, c, k, q in zip(batch.pairs, clean, corrupt, patched, strict=True)
                ]
    return pd.DataFrame(rows)


def residual_gradients(bridge, batch, layers: Sequence[int], site: str = "resid_pre"):
    """Corrupt-run activations and d(margin)/d(activation) at several layers in one backward pass."""
    store: dict[int, torch.Tensor] = {}

    def keep(x, hook, layer):
        if not x.requires_grad:
            x = x.detach().requires_grad_(True)
        else:
            x.retain_grad()
        store[layer] = x
        return x

    hooks = [(hook_name(site, layer), lambda x, hook, layer=layer: keep(x, hook, layer)) for layer in sorted(layers)]
    with torch.enable_grad():
        batch.margin(last_logits(bridge, batch.corrupt, hooks)).sum().backward()
    return {k: v.detach() for k, v in store.items()}, {k: v.grad.detach() for k, v in store.items()}


def attribution_patching(bridge, pairs: Sequence[Pair], spans: Sequence[str], layers: Sequence[int] | None = None,
                         batch_size: int = 16) -> pd.DataFrame:
    """First-order estimate of patch_sweep on resid_pre: two forwards and a backward in total.

    A screening tool only. The pipeline reports its correlation with exact
    patching so the approximation error is visible.
    """
    layers = list(range(bridge.cfg.n_layers)) if layers is None else list(layers)
    rows = []
    for batch in pair_batches(bridge, pairs, batch_size):
        clean_logits, acts = capture(bridge, batch.clean, [hook_name("resid_pre", layer) for layer in layers])
        clean = batch.margin(clean_logits).cpu().numpy()
        corrupt = batch.margin(last_logits(bridge, batch.corrupt)).cpu().numpy()
        base, grad = residual_gradients(bridge, batch, layers)
        for layer in layers:
            per_token = ((acts[hook_name("resid_pre", layer)] - base[layer]) * grad[layer]).sum(-1)
            for span in spans:
                est = (per_token * batch.corrupt.spans[span]).sum(1).float().cpu().numpy()
                rows += [
                    dict(site="resid_pre", layer=layer, span=span, item_id=p.clean.item_id, clean=c, corrupt=k,
                         patched=k + e)
                    for p, c, k, e in zip(batch.pairs, clean, corrupt, est, strict=True)
                ]
    return pd.DataFrame(rows)


def agreement(exact: pd.DataFrame, approx: pd.DataFrame) -> float:
    """Correlation of exact and first-order effects over layer x span."""
    key = ["layer", "span"]
    a = normalised(exact[exact.site == "resid_pre"], key).set_index(key).effect
    b = normalised(approx, key).set_index(key).effect
    j = pd.concat([a, b], axis=1).dropna().to_numpy()
    return float(np.corrcoef(j.T)[0, 1]) if len(j) > 2 else float("nan")
