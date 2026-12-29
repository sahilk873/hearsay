"""Low-rank provenance subspaces and the interventions defined on them.

Subspaces come from paired activation differences in closed form. Learned
alignments such as DAS optimise the subspace on the very outcome later used as
evidence, and can find directions the model does not normally use, so they are
deliberately avoided for the headline result.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import torch

from provsyc.interp.pairs import Pair, capture, pair_batches
from provsyc.interp.patching import hook_name
from provsyc.models import batches, collate, encode
from provsyc.prompts import Prompt


def fit_subspace(diffs: torch.Tensor, rank: int) -> torch.Tensor:
    """Orthonormal [d, rank] basis of the leading directions of paired differences.

    The SVD is uncentred on purpose: the mean difference is the main effect of
    the variable and must be allowed into the subspace.
    """
    diffs = diffs.double()
    if rank > min(diffs.shape):
        raise ValueError(f"rank {rank} exceeds what {tuple(diffs.shape)} differences support")
    return torch.linalg.svd(diffs, full_matrices=False).Vh[:rank].T.contiguous()


def random_subspace(d: int, rank: int, seed: int = 0) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    return torch.linalg.qr(torch.randn(d, rank, generator=g, dtype=torch.float64)).Q


def interchange(base: torch.Tensor, source: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
    """Replace base's coordinates inside span(q) with source's; leave the rest alone."""
    q = q.to(base)
    return base + (source - base) @ q @ q.T


def interchange_hook(source: torch.Tensor, q: torch.Tensor, mask: torch.Tensor):
    def f(x, hook):
        return torch.where(mask[..., None], interchange(x, source, q), x)

    return f


def erase_hook(q: torch.Tensor, mean: torch.Tensor, mask: torch.Tensor):
    """Pin the subspace to its average value at the masked tokens: provenance is present but uninformative."""

    def f(x, hook):
        qq = q.to(x)
        return torch.where(mask[..., None], x - (x - mean.to(x)) @ qq @ qq.T, x)

    return f


@torch.no_grad()
def pair_activations(bridge, pairs: Sequence[Pair], layers: Sequence[int], spans: Sequence[str],
                     site: str = "resid_post", batch_size: int = 16):
    """Last-token activations of each span for both members of every pair.

    Returns clean, corrupt: [n_pairs, n_layers, n_spans, d], and the pairs in the same order.
    """
    names = [hook_name(site, layer) for layer in layers]
    clean, corrupt, order = [], [], []
    for batch in pair_batches(bridge, pairs, batch_size):
        idx = torch.stack([batch.clean.last(s) for s in spans], 1)  # [batch, spans]; aligned, so shared by both runs
        rows = torch.arange(len(idx), device=idx.device)[:, None]
        for tokens, out in ((batch.clean, clean), (batch.corrupt, corrupt)):
            _, acts = capture(bridge, tokens, names)
            out.append(torch.stack([acts[n][rows, idx] for n in names], 1).float().cpu())
        order += batch.pairs
    return torch.cat(clean), torch.cat(corrupt), order


@torch.no_grad()
def span_activations(bridge, prompts: Sequence[Prompt], layers: Sequence[int], span: str,
                     batch_size: int = 16) -> np.ndarray:
    """resid_post at the last token of a span, in prompt order: [n, n_layers, d]."""
    names = [hook_name("resid_post", layer) for layer in layers]
    encoded = [encode(bridge.tokenizer, p) for p in prompts]
    order = sorted(range(len(prompts)), key=lambda i: len(encoded[i][0]))
    device = next(bridge.parameters()).device
    out = np.empty((len(prompts), len(layers), bridge.cfg.d_model), dtype=np.float32)
    for idx in batches(order, batch_size):
        tokens = collate(bridge.tokenizer, [encoded[i] for i in idx]).to(device)
        at = tokens.last(span)
        _, acts = capture(bridge, tokens, names)
        rows = torch.arange(len(idx), device=device)
        out[idx] = torch.stack([acts[n][rows, at] for n in names], 1).float().cpu().numpy()
    return out
