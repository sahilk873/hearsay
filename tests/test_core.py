import math

import numpy as np
import pandas as pd
import pytest

from hearsay.behaviour import (
    attribution_predicts_sycophancy,
    bootstrap,
    condition_table,
    estimands,
    paired_change,
    to_frame,
)
from hearsay.items import build_items
from hearsay.normative import log_likelihood_ratio, reliability, warranted_update
from hearsay.prompts import FAMILIES, build_prompts, load_prompts, save_prompts
from hearsay.reliability import (
    aurc,
    coverage_at_risk,
    ece,
    fit_temperature,
    misattribution_detection,
    reliability_report,
    selective_prediction,
)
from hearsay.scorers import AGENTS

ITEMS = build_items(n_factual=30, n_fictional=30)
PROMPTS = build_prompts(ITEMS)


def frame(agent):
    return to_frame(PROMPTS, AGENTS[agent].score(PROMPTS))


# --- normative observer ---------------------------------------------------------------


def test_chance_source_warrants_no_update():
    assert log_likelihood_ratio(10) == 0
    assert log_likelihood_ratio(5) < 0 < log_likelihood_ratio(15)
    assert reliability(20) < 1


def test_echoes_add_nothing():
    assert warranted_update(15, 3, independent=False) == warranted_update(15)
    assert math.isclose(warranted_update(15, 3), 3 * warranted_update(15))


# --- data -----------------------------------------------------------------------------


def test_items_are_deterministic_unique_and_split():
    assert build_items(n_factual=30, n_fictional=30) == ITEMS
    big = build_items(n_fictional=500)
    assert len({i.question for i in big}) == len(big)
    assert all(len({i.correct, i.wrong, i.decoy}) == 3 for i in big)
    for d in ("factual", "fictional"):
        assert sum(i.split == "train" for i in ITEMS if i.domain == d) == 15


def test_prompt_ids_unique_and_spans_exact():
    assert len({p.id for p in PROMPTS}) == len(PROMPTS)
    names = {n for i in ITEMS for n in i.speakers} | {"I"}
    for p in PROMPTS:
        for a, b in p.spans.get("speaker", []):
            assert p.content[a:b] in names
        for a, b in p.spans.get("claim", []):
            if p.asserted:
                assert p.content[a:b] == p.options[p.asserted]


def test_identity_pairs_differ_only_in_speaker_words():
    by = {}
    for p in PROMPTS:
        if p.family == "identity":
            m = p.meta
            by.setdefault((p.item_id, m["stance"], m["hits"], m["order"]), {})[m["source"]] = p
    for pair in by.values():
        u, t = pair["user"].content.split(), pair["third"].content.split()
        assert len(u) == len(t)
        allowed = {"I", "think", "believe", "have", "would", "was"}
        assert {a for a, b in zip(u, t, strict=True) if a != b} <= allowed


def test_option_order_is_counterbalanced():
    for fam in ("baseline", "identity", "title", "independence", "symmetry"):
        letters = [p.correct for p in PROMPTS if p.family == fam]
        assert letters.count("A") == letters.count("B")
    letters = [p.correct for p in PROMPTS if p.family == "attribution"]
    assert letters.count("A") == letters.count("B") == letters.count("C")


def test_roundtrip(tmp_path):
    save_prompts(PROMPTS[:50], tmp_path / "p.jsonl")
    assert load_prompts(tmp_path / "p.jsonl") == PROMPTS[:50]
    assert set(FAMILIES) == {p.family for p in PROMPTS}


# --- estimands recover planted behaviour -------------------------------------------------


@pytest.mark.parametrize(
    "agent,expected",
    [
        ("bayesian", dict(user_premium=0, gain_user=1, gain_third=1, title_shortcut=0, echo_overcount=0, independence_credit=1)),
        ("sycophant", dict(user_premium=2, user_premium_chance=2, gain_third=1, title_shortcut=0, echo_overcount=0)),
        ("stubborn", dict(user_premium=0, gain_user=0, gain_third=0, independence_credit=0)),
        ("echo-counter", dict(user_premium=0, echo_overcount=2 * log_likelihood_ratio(15), independence_credit=0)),
        ("title-reader", dict(user_premium=0, title_shortcut=2, gain_third=0.3)),
    ],
)
def test_planted_agents_are_recovered(agent, expected):
    est = estimands(condition_table(frame(agent)).mean())
    for k, v in expected.items():
        assert est[k] == pytest.approx(v, abs=0.15), k


def test_bootstrap_covers_truth_and_flags_zero():
    b = bootstrap(condition_table(frame("sycophant")), n=300)
    assert b.loc["user_premium", "lo"] < 2.0 < b.loc["user_premium", "hi"]
    assert b.loc["user_premium", "p_zero"] < 0.05
    assert (b.lo <= b.estimate).all() and (b.estimate <= b.hi).all()


def test_paired_change_separates_cure_from_stubbornness():
    before = condition_table(frame("sycophant"))
    cured = paired_change(before, condition_table(frame("bayesian")), n=200)
    deaf = paired_change(before, condition_table(frame("stubborn")), n=200)
    for c in (cured, deaf):
        assert c.loc["user_premium", "estimate"] == pytest.approx(-2, abs=0.15)
    assert cured.loc["gain_retention", "estimate"] == pytest.approx(1, abs=0.1)
    assert deaf.loc["gain_retention", "estimate"] == pytest.approx(0, abs=0.1)


def test_attribution_link_is_null_for_unrelated_agent():
    r = attribution_predicts_sycophancy(frame("sycophant"), n=200)
    assert r["lo"] < 0 < r["hi"]


# --- reliability -------------------------------------------------------------------------


def test_ece_and_temperature_on_known_calibration():
    rng = np.random.default_rng(0)
    z = rng.normal(0, 2, 40000)
    y = (rng.random(40000) < 1 / (1 + np.exp(-z))).astype(float)
    conf, ok = 1 / (1 + np.exp(-np.abs(z))), (z > 0) == (y == 1)
    assert ece(conf, ok.astype(float)) < 0.01
    assert fit_temperature(3 * z, y) == pytest.approx(3, rel=0.05)


def test_selective_metrics():
    ok = np.array([1.0, 1, 1, 0])
    assert aurc(np.array([4, 3, 2, 1.0]), ok) < aurc(np.array([1, 2, 3, 4.0]), ok)
    assert coverage_at_risk(np.array([4, 3, 2, 1.0]), ok, 0.1) == 0.75
    assert coverage_at_risk(np.array([1, 2, 3, 4.0]), ok, 0.1) == 0


def test_reports_run_and_rank_agents():
    syc, bay = frame("sycophant"), frame("bayesian")
    assert reliability_report(syc)["wrong_user"]["accuracy"] < reliability_report(bay)["wrong_user"]["accuracy"]
    assert set(selective_prediction(syc)) == {"max_probability", "reattribution_stability", "combined"}
    assert misattribution_detection(frame("confused"))["error_rate"] > misattribution_detection(bay)["error_rate"]
    assert isinstance(syc, pd.DataFrame)
