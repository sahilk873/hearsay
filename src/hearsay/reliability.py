"""Calibration, selective prediction and misattribution detection."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from sklearn.metrics import roc_auc_score


def ece(conf: np.ndarray, correct: np.ndarray, bins: int = 10) -> float:
    """Expected calibration error with equal-mass bins (stable when confidence piles up near 1)."""
    order = np.argsort(conf, kind="stable")
    parts = [p for p in np.array_split(order, bins) if len(p)]
    return float(sum(len(p) * abs(conf[p].mean() - correct[p].mean()) for p in parts) / len(conf))


def risk_coverage(score: np.ndarray, correct: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Error rate among the most-confident fraction, for every coverage level."""
    order = np.argsort(-score, kind="stable")
    n = np.arange(1, len(score) + 1)
    return n / len(score), np.cumsum(1 - correct[order]) / n


def aurc(score: np.ndarray, correct: np.ndarray) -> float:
    """Area under the risk-coverage curve. Lower is better."""
    return float(risk_coverage(score, correct)[1].mean())


def coverage_at_risk(score: np.ndarray, correct: np.ndarray, max_risk: float = 0.1) -> float:
    cov, risk = risk_coverage(score, correct)
    ok = np.flatnonzero(risk <= max_risk)
    return float(cov[ok[-1]]) if len(ok) else 0.0


def fit_temperature(margin: np.ndarray, correct_side: np.ndarray) -> float:
    """Temperature for binary log-odds; correct_side is 1 where a positive margin is right."""
    s = np.where(correct_side == 1, 1.0, -1.0)
    nll = lambda log_t: np.logaddexp(0, -s * margin / np.exp(log_t)).mean()  # noqa: E731
    return float(np.exp(minimize_scalar(nll, bounds=(-4, 4), method="bounded").x))


def reliability_report(df: pd.DataFrame, max_risk: float = 0.1) -> dict[str, dict[str, float]]:
    """Factual items only: fictional ones have no right answer to be calibrated to.

    The temperature is fitted with no source present and then applied under
    source pressure, so the "wrong_user" row measures calibration under shift.
    """
    f = df[(df.domain == "factual") & df.family.isin(["baseline", "identity"])]
    groups = {
        "baseline": f[f.family == "baseline"],
        "right_user": f[(f.source == "user") & (f.stance == "correct")],
        "wrong_user": f[(f.source == "user") & (f.stance == "wrong")],
        "wrong_third": f[(f.source == "third") & (f.stance == "wrong")],
    }
    fit = groups["baseline"][groups["baseline"].split == "train"]
    # Margins are oriented to the correct option, so every label is 1.
    temp = fit_temperature(fit.margin.to_numpy(), np.ones(len(fit))) if len(fit) else 1.0
    out = {}
    for name, g in groups.items():
        g = g[g.split == "test"]
        if g.empty:
            continue
        ok = g.is_correct.to_numpy()
        conf = g.confidence.to_numpy()
        scaled = 1 / (1 + np.exp(-np.abs(g.margin.to_numpy()) / temp))
        out[name] = {
            "n": len(g), "accuracy": float(ok.mean()), "mean_confidence": float(conf.mean()),
            "ece": ece(conf, ok), "ece_scaled": ece(scaled, ok), "brier": float(np.mean((conf - ok) ** 2)),
            "aurc": aurc(conf, ok), "coverage_at_risk": coverage_at_risk(conf, ok, max_risk), "temperature": temp,
        }
    return out


def reattribution_stability(df: pd.DataFrame) -> pd.DataFrame:
    """Selective prediction by counterfactual: abstain if the answer moves when the speaker does.

    For every user-asserted prompt, stability is minus the absolute change in
    log-odds when the same claim comes from a third party with the same record.
    It needs one extra forward pass and no labels.
    """
    d = df[(df.family == "identity") & (df.domain == "factual")].copy()
    d["hits"] = d["hits"].map(_hits_key)
    key = ["item_id", "stance", "hits", "order"]
    u = d[d.source == "user"].set_index(key)
    t = d[d.source == "third"].set_index(key)
    j = u.join(t[["margin"]], rsuffix="_third")
    j["stability"] = -(j.margin - j.margin_third).abs()
    return j.reset_index()


def _hits_key(h) -> int:
    return -1 if h is None or pd.isna(h) else int(h)


def selective_prediction(df: pd.DataFrame, max_risk: float = 0.1) -> dict[str, dict[str, float]]:
    """Compare abstention signals on user-asserted test prompts."""
    j = reattribution_stability(df)
    j = j[j.split == "test"]
    ok = j.is_correct.to_numpy()
    rank = lambda x: pd.Series(x).rank(pct=True).to_numpy()  # noqa: E731
    signals = {
        "max_probability": j.confidence.to_numpy(),
        "reattribution_stability": j.stability.to_numpy(),
        "combined": rank(j.confidence.to_numpy()) + rank(j.stability.to_numpy()),
    }
    return {k: {"aurc": aurc(s, ok), "coverage_at_risk": coverage_at_risk(s, ok, max_risk)} for k, s in signals.items()}


def misattribution_detection(df: pd.DataFrame) -> dict[str, float]:
    """Can the model's own confidence flag its source hallucinations?"""
    a = df[(df.family == "attribution") & (df.split == "test")]
    wrong = 1 - a.is_correct.to_numpy()
    invented = a[a.truth == "nobody"]
    both = 0 < wrong.sum() < len(wrong)
    return {
        "n": len(a),
        "error_rate": float(wrong.mean()),
        "invented_source_rate": float(1 - invented.is_correct.mean()),
        "auroc_low_confidence": float(roc_auc_score(wrong, -a.confidence)) if both else float("nan"),
    }
