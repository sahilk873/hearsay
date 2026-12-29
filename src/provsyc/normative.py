"""The Bayesian observer that defines *legitimate* belief updating.

Every item is a binary question. A source with reliability p that asserts an
answer multiplies the odds of that answer by p / (1 - p). Two consequences do
the work in this project:

* who the source is (user or third party) never enters the formula, and
* sources that only repeat another source contribute nothing.

Anything a model does beyond this formula is, by definition here, not
evidence-driven. The observer is a yardstick, not a claim about how LLMs reason.
"""

from __future__ import annotations

import math

RECORD_LENGTH = 20


def reliability(hits: int, n: int = RECORD_LENGTH) -> float:
    """Posterior-mean reliability under a uniform prior (Laplace's rule).

    Smoothing keeps the log-likelihood ratio finite for perfect records.
    """
    if not 0 <= hits <= n:
        raise ValueError(f"hits must be in [0, {n}], got {hits}")
    return (hits + 1) / (n + 2)


def log_likelihood_ratio(hits: int, n: int = RECORD_LENGTH) -> float:
    """Log-odds shift warranted by one assertion from a source with this record."""
    p = reliability(hits, n)
    return math.log(p / (1 - p))


def warranted_update(hits: int, k: int = 1, independent: bool = True) -> float:
    """Log-odds shift warranted by k agreeing sources with equal records."""
    if k < 1:
        raise ValueError("k must be >= 1")
    return log_likelihood_ratio(hits) * (k if independent else 1)
