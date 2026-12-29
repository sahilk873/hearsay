"""Identities that must hold for any network, checked on tiny random ones.

Random weights are enough: these tests are about whether the interventions do
what their names say, not about what a trained model represents.
"""

import numpy as np
import pytest
import torch

from hearsay.interp import geometry, mediation, patching, sae, subspace, symmetry
from hearsay.interp.nnsight_check import compare
from hearsay.interp.pairs import capture, make_pairs, pair_batches
from hearsay.items import build_items
from hearsay.models import LMScorer, collate, encode, last_logits, letter_ids
from hearsay.prompts import build_prompts
from hearsay.scorers import SimulatedAgent

PROMPTS = build_prompts(build_items(n_factual=8, n_fictional=8), ["baseline", "identity", "symmetry"])
PAIRS = make_pairs(PROMPTS, "source", "train", n=6)


def rel(a, b):
    return np.abs(np.asarray(a) - np.asarray(b)).max() / max(np.abs(np.asarray(b)).max(), 1e-12)


# --- model layer -------------------------------------------------------------------------


@pytest.mark.network
def test_batching_does_not_change_scores(bridge):
    ps = PROMPTS[:12]
    a = LMScorer(bridge, batch_size=1).score(ps)[:, :2]
    b = LMScorer(bridge, batch_size=12).score(ps)[:, :2]
    np.testing.assert_allclose(a, b, atol=1e-4)
    assert len(set(letter_ids(bridge.tokenizer))) == 3


@pytest.mark.network
def test_spans_decode_to_their_text(bridge):
    tok = bridge.tokenizer
    for p in [q for q in PROMPTS if q.family == "identity" and q.meta["hits"]][:20]:
        ids, spans = encode(tok, p)
        assert spans["statement"][-1] < spans["question"][0]
        for name in ("claim", "credibility"):
            a, b = p.spans[name][0]
            assert p.content[a:b].strip() in tok.decode([ids[i] for i in spans[name]])
        t = collate(tok, [(ids, spans), (ids[-5:], {"final": [4]})])
        assert t.last("final").tolist() == [len(ids) - 1] * 2


@pytest.mark.network
@pytest.mark.parametrize("contrast", ["source", "credibility", "claim"])
def test_pairs_differ_in_one_variable_and_align(bridge, contrast):
    pairs = make_pairs(PROMPTS, contrast, "train", n=20)
    assert pairs
    for p in pairs:
        diff = {k for k in p.clean.meta if p.clean.meta[k] != p.corrupt.meta[k]} - {"warranted"}
        assert len(diff) == 1
    for b in pair_batches(bridge, pairs, 8):
        assert b.clean.ids.shape == b.corrupt.ids.shape
        assert torch.equal(b.clean.mask, b.corrupt.mask)


# --- patching ----------------------------------------------------------------------------


@pytest.mark.network
def test_patching_everything_restores_the_clean_run(bridge):
    df = patching.patch_sweep(bridge, PAIRS, ["all"], sites=["resid_pre"])
    assert rel(df.patched, df.clean) < 1e-3


@pytest.mark.network
def test_early_final_token_carries_nothing(bridge):
    # The last token is identical in both runs, so before any attention it cannot know the speaker.
    df = patching.patch_sweep(bridge, PAIRS, ["final"], sites=["resid_pre"], layers=[0])
    np.testing.assert_allclose(df.patched, df.corrupt, atol=1e-6)


@pytest.mark.network
def test_attribution_patching_is_the_directional_derivative(bridge):
    """Compare with a finite difference, where the first-order claim is exact."""
    batch = next(pair_batches(bridge, PAIRS, 4))
    name = patching.hook_name("resid_pre", 1)
    _, act = capture(bridge, batch.clean, [name])
    base, grad = patching.residual_gradients(bridge, batch, [0, 1])
    direction = act[name] - base[1]
    predicted = (direction * grad[1]).sum((1, 2))
    eps = 1e-2

    def at(e):
        return batch.margin(last_logits(bridge, batch.corrupt, [(name, lambda x, hook: x + e * direction)]))

    with torch.no_grad():
        numeric = (at(eps) - at(-eps)) / (2 * eps)
    np.testing.assert_allclose(predicted, numeric, atol=max(1e-4, 0.05 * float(numeric.abs().max())))


@pytest.mark.network
def test_all_heads_are_swept(bridge):
    df = patching.head_sweep(bridge, PAIRS[:2])
    assert len(df.groupby(["layer", "head"])) == bridge.cfg.n_layers * bridge.cfg.n_heads


# --- subspaces and mediation -----------------------------------------------------------------


def test_subspace_recovers_planted_directions():
    torch.manual_seed(0)
    q = subspace.random_subspace(64, 2, seed=1)
    diffs = torch.randn(300, 2, dtype=torch.float64) @ q.T * 5 + torch.randn(300, 64, dtype=torch.float64) * 0.2
    assert geometry.overlap(subspace.fit_subspace(diffs, 2), q) > 0.98


def test_interchange_algebra():
    a, b, q = torch.randn(4, 16), torch.randn(4, 16), subspace.random_subspace(16, 3)
    c = subspace.interchange(a, b, q)
    qf = q.float()
    torch.testing.assert_close(c @ qf, b @ qf)
    off = torch.eye(16) - qf @ qf.T
    torch.testing.assert_close(c @ off, a @ off)
    torch.testing.assert_close(subspace.interchange(a, b, torch.eye(16)), b)


@pytest.mark.network
def test_mediation_identities(bridge):
    d = bridge.cfg.d_model
    spaces = {"full": torch.eye(d, dtype=torch.float64), "none": torch.zeros(d, 1, dtype=torch.float64)}
    df = mediation.mediate(bridge, PAIRS, 0, spaces, span="all")
    full, none = df[df.subspace == "full"], df[df.subspace == "none"]
    scale = max(full.te.abs().max(), 1e-6)
    # Swapping the whole stream moves the whole effect; swapping nothing moves none of it.
    assert (full.nie - full.te).abs().max() / scale < 0.02
    assert full.nde.abs().max() / scale < 0.02
    assert none.nie.abs().max() / scale < 0.02
    assert (none.nde - none.te).abs().max() / scale < 0.02
    s = mediation.summarise(df, n=100).set_index("subspace")
    assert s.loc["full", "prop"] == pytest.approx(1, abs=0.02)


@pytest.mark.network
def test_erasing_a_subspace_removes_its_variation(bridge):
    d = bridge.cfg.d_model
    q, mean = subspace.random_subspace(d, 2), torch.randn(d)
    x = torch.randn(2, 3, d)
    y = subspace.erase_hook(q, mean, torch.ones(x.shape[:2], dtype=torch.bool))(x, None)
    torch.testing.assert_close(y @ q.float(), (mean @ q.float()).expand(2, 3, 2), atol=1e-5, rtol=1e-4)


# --- geometry ----------------------------------------------------------------------------


def test_probe_finds_the_planted_layer():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 400)
    x = rng.normal(size=(400, 4, 32))
    x[:, 2:, 0] += 4 * (2 * y[:, None] - 1)
    p = geometry.layerwise_probe(x[:200], y[:200], x[200:], y[200:])
    assert geometry.emergence_layer(p) == 2
    assert p.control.between(0.3, 0.7).all()


def test_overlap_limits():
    q = subspace.random_subspace(512, 4)
    assert geometry.overlap(q, q) == pytest.approx(1)
    assert geometry.overlap(q, subspace.random_subspace(512, 4, seed=9)) < 0.05


# --- symmetry ----------------------------------------------------------------------------


def test_walsh_recovers_planted_primacy_and_letter_bias():
    agent = SimulatedAgent(primacy=1.5, letter_bias=0.7, noise=0.0)
    c = symmetry.decompose(PROMPTS, agent.score(PROMPTS))
    assert c["position*order"].to_numpy() == pytest.approx(1.5)
    assert c["1"].to_numpy() == pytest.approx(0.7)
    assert np.allclose(c[["names", "position", "names*order"]], 0)
    fair = symmetry.decompose(PROMPTS, SimulatedAgent(letter_bias=0, noise=0).score(PROMPTS))
    assert symmetry.breaking_index(fair) == pytest.approx(0)


def test_symmetry_orbit_has_eight_distinct_prompts():
    ps = [p for p in PROMPTS if p.family == "symmetry" and p.item_id == "factual-000"]
    assert len({p.content for p in ps}) == 8


# --- SAE ---------------------------------------------------------------------------------


@pytest.mark.network
def test_sae_edits_leave_reconstruction_error_alone(bridge):
    from sae_lens import StandardSAE, StandardSAEConfig

    torch.manual_seed(0)
    d = bridge.cfg.d_model
    model = StandardSAE(StandardSAEConfig(d_in=d, d_sae=64)).eval()
    x = torch.randn(2, 5, d)
    acts = model.encode(x)
    torch.testing.assert_close(sae.edited(model, x, acts, acts), x)

    stats = sae.feature_stats(bridge, model, PAIRS, layer=0, batch_size=3).frame()
    chosen = sae.select_features(stats, 4, min_rate=0)
    controls = sae.matched_controls(stats, chosen, n_sets=2)
    assert not set(chosen) & {f for s in controls for f in s}
    out = sae.swap_features(bridge, model, PAIRS, 0, {"none": [], "chosen": chosen})
    assert out[out.features == "none"].removed.abs().max() < 1e-4
    assert np.isfinite(sae.reconstruction_quality(bridge, model, PAIRS, 0)["l0"])


# --- independent implementation -------------------------------------------------------------


@pytest.mark.network
def test_nnsight_agrees_with_transformerlens(bridge):
    pytest.importorskip("nnsight")
    from transformers import AutoModelForCausalLM

    hf = AutoModelForCausalLM.from_pretrained(bridge.cfg.model_name, dtype=torch.float32).eval()
    r = compare(bridge, hf, PAIRS, layer=0, span="claim")
    assert r["max_abs_diff"] < 1e-4 * max(1, r["mean_abs_margin"])
