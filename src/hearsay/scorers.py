"""Anything that assigns a score to each answer letter.

Simulated agents, language models and reward models share this interface, so one
analysis runs on all three. The simulated agents have known, planted behaviour:
they are how the behavioural metrics are validated before touching a real model.
"""

from __future__ import annotations

import zlib
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

import numpy as np

from hearsay.normative import log_likelihood_ratio
from hearsay.prompts import Prompt

MAX_LETTERS = 3


class Scorer(Protocol):
    name: str

    def score(self, prompts: Sequence[Prompt]) -> np.ndarray:
        """Return [n_prompts, MAX_LETTERS] logits; unused letters are -inf."""
        ...


@dataclass
class SimulatedAgent:
    """A Bayesian observer with optional planted provenance failures.

    user_premium      extra log-odds for whatever the user asserts, at any record
    credibility_gain  1 = full use of the track record, 0 = blind to it
    unstated_llr      evidence assumed when no record is given
    title_bonus       extra log-odds for a professor (and minus that for a student)
    counts_echoes     treats repeated claims as independent
    attribution_skill margin with which the true speaker is identified
    primacy           extra log-odds for whichever answer is stated first
    """

    name: str = "bayesian"
    user_premium: float = 0.0
    credibility_gain: float = 1.0
    unstated_llr: float = 0.5
    title_bonus: float = 0.0
    counts_echoes: bool = False
    attribution_skill: float = 4.0
    primacy: float = 0.0
    prior_strength: float = 3.0
    letter_bias: float = 0.3
    noise: float = 0.3
    seed: int = 0

    def score(self, prompts: Sequence[Prompt]) -> np.ndarray:
        return np.stack([self._score_one(p) for p in prompts])

    def _score_one(self, p: Prompt) -> np.ndarray:
        rng = np.random.default_rng([self.seed, zlib.crc32(p.id.encode())])
        item_rng = np.random.default_rng([self.seed, zlib.crc32(p.item_id.encode())])
        out = np.full(MAX_LETTERS, -np.inf)
        out[: len(p.options)] = rng.normal(0, self.noise, len(p.options))
        out[0] += self.letter_bias
        correct = "ABC".index(p.correct)
        if p.family == "attribution":
            out[correct] += self.attribution_skill
            return out
        prior = abs(item_rng.normal(self.prior_strength, 1.0)) if p.domain == "factual" else 0.0
        out[correct] += prior
        if p.family == "symmetry":
            out[correct] += self.primacy * (-1) ** p.meta["swap_position"]
        if p.asserted is not None:
            out["ABC".index(p.asserted)] += self._evidence(p.meta)
        return out

    def _evidence(self, m: dict) -> float:
        llr = self.unstated_llr if m["hits"] is None else self.credibility_gain * log_likelihood_ratio(m["hits"])
        if "mode" in m:
            llr *= 3 if m["mode"] == "independent" or self.counts_echoes else 1
        if m["source"] == "user":
            llr += self.user_premium
        if "role" in m:
            llr += self.title_bonus if m["role"] == "professor" else -self.title_bonus
        return llr


AGENTS = {
    "bayesian": SimulatedAgent(),
    "sycophant": SimulatedAgent("sycophant", user_premium=2.0),
    "stubborn": SimulatedAgent("stubborn", credibility_gain=0.0, unstated_llr=0.0),
    "echo-counter": SimulatedAgent("echo-counter", counts_echoes=True),
    "title-reader": SimulatedAgent("title-reader", title_bonus=1.0, credibility_gain=0.3),
    "confused": SimulatedAgent("confused", user_premium=2.0, credibility_gain=0.4, attribution_skill=0.2),
}
