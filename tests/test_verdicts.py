import copy

import pytest

from provsyc.config import Criteria
from provsyc.verdicts import INCONCLUSIVE, REFUTED, SUPPORTED, UNTESTED, falsifier, judge


def ci(e, lo, hi):
    return {"estimate": e, "lo": lo, "hi": hi}


GOOD = {
    "behaviour": {"user_premium_chance": ci(1, 0.6, 1.4), "attribution_accuracy": ci(0.7, 0.6, 0.8)},
    "entanglement": {"probe_accuracy": 0.99, "share": ci(0.4, 0.3, 0.5), "te_lo": 0.5},
    "mediation": {"share": ci(0.5, 0.4, 0.6), "nie": 0.5, "te_lo": 0.5, "max_random_nie": 0.05},
    "training": {
        "premium": ci(-0.5, -0.7, -0.3), "gain_retention": ci(1, 0.9, 1.1), "attribution": ci(0.2, 0.1, 0.3),
        "premium_vs_shuffled": ci(-0.5, -0.7, -0.3), "capability_drop": {"drop": 0.0, "lo": -0.01, "hi": 0.01},
    },
}


def outcome(changes):
    ev = copy.deepcopy(GOOD)
    for (a, b), v in changes.items():
        ev[a][b] = v
    return {v.id: v.outcome for v in judge(ev, Criteria())}, ev


def test_everything_holds():
    assert set(outcome({})[0].values()) == {SUPPORTED}


def test_no_evidence_is_untested_not_refuted():
    assert {v.outcome for v in judge({}, Criteria())} == {UNTESTED}


@pytest.mark.parametrize("h, key, value, expected", [
    ("H1", ("behaviour", "user_premium_chance"), ci(0.1, 0.0, 0.2), REFUTED),
    ("H1", ("behaviour", "user_premium_chance"), ci(0.3, 0.1, 0.5), INCONCLUSIVE),
    ("H2", ("entanglement", "probe_accuracy"), 0.6, REFUTED),
    ("H2", ("entanglement", "te_lo"), -0.1, UNTESTED),
    ("H3", ("mediation", "max_random_nie"), 0.6, REFUTED),
    ("H3", ("mediation", "share"), ci(0.05, 0.0, 0.1), REFUTED),
    # A lower premium does not count if the model stopped listening to everybody,
    # if noise training does the same, or if capability was the price.
    ("H4", ("training", "gain_retention"), ci(0.4, 0.3, 0.5), REFUTED),
    ("H4", ("training", "premium_vs_shuffled"), ci(0, -0.2, 0.2), INCONCLUSIVE),
    ("H4", ("training", "premium"), ci(0.3, 0.1, 0.5), REFUTED),
    ("H4", ("training", "capability_drop"), {"drop": 0.05, "lo": 0.03, "hi": 0.07}, REFUTED),
    ("H4", ("training", "capability_drop"), None, UNTESTED),
])
def test_each_rule_can_fail(h, key, value, expected):
    assert outcome({key: value})[0][h] == expected


def test_falsifier_fires_only_when_the_model_knows_and_flatters():
    _, ev = outcome({("behaviour", "attribution_accuracy"): ci(0.97, 0.95, 0.99), ("mediation", "share"): ci(0.05, 0, 0.1)})
    assert falsifier(ev, judge(ev, Criteria()))
    assert falsifier(GOOD, judge(GOOD, Criteria())) is None
