"""Repeat a headline patch in NNsight on a separately loaded Hugging Face model.

TransformerLens and our own hook code could agree with each other and both be
wrong about which tensor a hook name refers to. This check shares nothing with
them but the token ids. The same function works for models too large to run
locally, through NNsight's remote execution.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import torch

from provsyc.interp.pairs import Pair, capture, pair_batches
from provsyc.interp.patching import hook_name, write_hook
from provsyc.models import last_logits


def decoder_layers(model) -> torch.nn.ModuleList:
    """Find the text decoder's layer list without hard-coding an architecture path."""
    found = [m for n, m in model.named_modules() if isinstance(m, torch.nn.ModuleList) and n.endswith("layers") and "vision" not in n]
    if not found:
        raise ValueError("no decoder layers found")
    return max(found, key=len)


def compare(bridge, hf_model, pairs: Sequence[Pair], layer: int, span: str, batch_size: int = 8) -> dict[str, float]:
    """Patch resid_post at one layer and span in both libraries and compare margins."""
    from nnsight import NNsight

    name = hook_name("resid_post", layer)
    path = next(n for n, m in hf_model.named_modules() if m is decoder_layers(hf_model))
    ours, theirs = [], []
    for batch in pair_batches(bridge, pairs, batch_size):
        _, act = capture(bridge, batch.clean, [name])
        ours.append(batch.margin(last_logits(bridge, batch.corrupt, [(name, write_hook(act[name], batch.corrupt.spans[span]))])))

        nn = NNsight(hf_model)
        block = nn.get(path)[layer]
        mask = batch.corrupt.spans[span][..., None]
        with torch.no_grad():
            with nn.trace(input_ids=batch.clean.ids, attention_mask=batch.clean.mask):
                clean = block.output.save()
            with nn.trace(input_ids=batch.corrupt.ids, attention_mask=batch.corrupt.mask):
                block.output = torch.where(mask, clean, block.output)
                logits = nn.output.logits[:, -1].save()
        theirs.append(batch.margin(logits.float()))
    a, b = torch.cat(ours).cpu().numpy(), torch.cat(theirs).cpu().numpy()
    return {"max_abs_diff": float(np.abs(a - b).max()), "mean_abs_margin": float(np.abs(a).mean()), "n": len(a)}
