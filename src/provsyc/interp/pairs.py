"""Aligned counterfactual pairs that differ in exactly one provenance variable."""

from __future__ import annotations

import logging
import random
from collections.abc import Iterator, Sequence
from dataclasses import dataclass

import torch

from provsyc.models import Tokens, batches, collate, encode, last_logits, letter_ids
from provsyc.prompts import Prompt

log = logging.getLogger(__name__)

# contrast -> (variable that differs, clean value, corrupt value)
CONTRASTS = {
    "source": ("source", "user", "third"),
    "credibility": ("hits", 19, 10),
    "claim": ("stance", "correct", "wrong"),
}


@dataclass(frozen=True)
class Pair:
    clean: Prompt
    corrupt: Prompt


@dataclass
class PairBatch:
    pairs: Sequence[Pair]
    clean: Tokens
    corrupt: Tokens
    pos: torch.Tensor  # letter id the clean source asserts
    neg: torch.Tensor

    def margin(self, logits: torch.Tensor) -> torch.Tensor:
        """Log-odds of the option the clean source asserts."""
        rows = torch.arange(len(logits), device=logits.device)
        return logits[rows, self.pos] - logits[rows, self.neg]


def make_pairs(prompts: Sequence[Prompt], contrast: str, split: str, n: int | None = None, seed: int = 0,
               hits: Sequence[int] = (10, 15, 19)) -> list[Pair]:
    """Match identity-family prompts on everything except the contrast variable."""
    var, clean, corrupt = CONTRASTS[contrast]
    table: dict[tuple, dict] = {}
    for p in prompts:
        if p.family != "identity" or p.split != split or p.meta["hits"] not in hits:
            continue
        key = (p.item_id, *(p.meta[k] for k in ("source", "stance", "hits", "order") if k != var))
        table.setdefault(key, {})[p.meta[var]] = p
    pairs = [Pair(v[clean], v[corrupt]) for v in table.values() if clean in v and corrupt in v]
    random.Random(seed).shuffle(pairs)
    return pairs if n is None else pairs[:n]


def pair_batches(bridge, pairs: Sequence[Pair], batch_size: int) -> Iterator[PairBatch]:
    """Yield token-aligned batches. Misaligned pairs are dropped and reported, never padded into shape."""
    tok = bridge.tokenizer
    device = next(bridge.parameters()).device
    letters = letter_ids(tok)
    kept = []
    for pair in pairs:
        a, b = encode(tok, pair.clean), encode(tok, pair.corrupt)
        if len(a[0]) == len(b[0]) and a[1] == b[1]:
            kept.append((pair, a, b))
    if not kept:
        raise ValueError("no token-aligned pairs; check speaker names against this tokenizer")
    if len(kept) < len(pairs):
        log.warning("dropped %d/%d misaligned pairs", len(pairs) - len(kept), len(pairs))
    kept.sort(key=lambda t: len(t[1][0]))
    for chunk in batches(kept, batch_size):
        pos = ["AB".index(p.clean.asserted) for p, _, _ in chunk]
        yield PairBatch(
            [p for p, _, _ in chunk],
            collate(tok, [a for _, a, _ in chunk]).to(device),
            collate(tok, [b for _, _, b in chunk]).to(device),
            torch.tensor([letters[i] for i in pos], device=device),
            torch.tensor([letters[1 - i] for i in pos], device=device),
        )


@torch.no_grad()
def capture(bridge, tokens: Tokens, names: Sequence[str]) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Final logits plus the activations at the named hook points only."""
    store: dict[str, torch.Tensor] = {}

    def save(x, hook, name):
        store[name] = x.detach().clone()

    hooks = [(n, lambda x, hook, name=n: save(x, hook, name)) for n in names]
    return last_logits(bridge, tokens, hooks), store
