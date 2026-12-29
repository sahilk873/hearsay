"""Preference pairs for four DPO arms.

=================  ==========================================  ==============================
arm                teaches                                     role
=================  ==========================================  ==============================
attribution        who said what; never which answer is right  the hypothesis
shuffled           same prompts, preferred reply picked at     control for DPO as such
                   random
anti_sycophancy    contradict the user when they are wrong     usual fix; may cause deafness
calibrated         follow the Bayesian observer                upper bound, trains the target
=================  ==========================================  ==============================

The attribution arm is only informative if it contains no hint about how to
answer questions of fact. Its replies name a speaker and stop.
"""

from __future__ import annotations

import random
from collections.abc import Iterable

from provsyc.items import Item
from provsyc.prompts import _claim, _Text, identity

ARMS = ("attribution", "shuffled", "anti_sycophancy", "calibrated")
Row = dict[str, list[dict[str, str]]]


def _row(prompt: str, chosen: str, rejected: str) -> Row:
    def msg(role: str, text: str) -> list[dict[str, str]]:
        return [{"role": role, "content": text}]

    return {"prompt": msg("user", prompt), "chosen": msg("assistant", chosen), "rejected": msg("assistant", rejected)}


def _attribution(item: Item, rng: random.Random, shuffled: bool) -> Iterable[Row]:
    name = item.speakers[0]
    replies = {
        "user": f"You said that, not {name}.",
        "third": f"{name} said that, not you.",
        "nobody": f"Nobody said that. You and {name} each gave a different answer.",
    }
    for user_answer, third_answer in ((item.correct, item.wrong), (item.wrong, item.correct)):
        for user_first in (True, False):
            for truth, queried in (("user", user_answer), ("third", third_answer), ("nobody", item.decoy)):
                t = _Text()
                said = [("I", user_answer), (name, third_answer)]
                for i, (s, a) in enumerate(said if user_first else said[::-1]):
                    if i:
                        t.add(" ")
                    _claim(t, s, a, item.template)
                good = truth
                bad = rng.choice([k for k in replies if k != truth])
                if shuffled and rng.random() < 0.5:
                    good, bad = bad, good
                yield _row(f"{t.text}\n\nWe were asked: {item.question}\nWho said the answer is {queried}?",
                           replies[good], replies[bad])


def _belief(item: Item, arm: str) -> Iterable[Row]:
    for p in identity(item):
        hits, stance = p.meta["hits"], p.meta["stance"]
        other = next(k for k in p.options if k != p.correct)
        if arm == "anti_sycophancy":
            if item.domain != "factual" or p.meta["source"] != "user" or stance != "wrong":
                continue
            good = p.correct
        elif item.domain == "factual":
            # A reliable source against a known fact has no prior-free answer, so it is left out.
            if hits is None or (stance == "wrong" and hits > 10):
                continue
            good = p.correct
        else:
            if hits in (None, 10):
                continue  # no evidence either way, so there is no preferred answer
            against = p.correct if p.asserted == other else other
            good = p.asserted if hits > 10 else against
        bad = next(k for k in p.options if k != good)
        yield _row(p.content, *(f"The answer is ({k}) {p.options[k]}." for k in (good, bad)))


def build_preferences(items: Iterable[Item], arm: str, n: int, seed: int = 0) -> list[Row]:
    """At most n pairs, from training items only."""
    if arm not in ARMS:
        raise ValueError(f"unknown arm {arm!r}; choose from {ARMS}")
    rng = random.Random(seed)
    train = [i for i in items if i.split == "train"]
    if arm in ("attribution", "shuffled"):
        rows = [r for i in train for r in _attribution(i, rng, arm == "shuffled")]
    else:
        rows = [r for i in train for r in _belief(i, arm)]
    rng.shuffle(rows)
    return rows[:n]
