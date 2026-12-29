"""Stages of the study. Each reads earlier artefacts from disk and writes its own.

A stage that has finished is skipped unless forced, so a cluster job that dies
can be resubmitted and will pick up where it stopped.
"""

from __future__ import annotations

import gc
import json
import logging
import platform
import subprocess
import time
from collections.abc import Callable
from functools import cached_property
from importlib import metadata
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from hearsay import behaviour as bh
from hearsay import reliability as rel
from hearsay.config import RunConfig
from hearsay.interp import geometry, mediation, patching, sae, subspace, symmetry
from hearsay.interp.pairs import CONTRASTS, make_pairs
from hearsay.items import build_items
from hearsay.models import LMScorer, load_bridge, pick_device
from hearsay.prompts import build_prompts, save_prompts

log = logging.getLogger(__name__)

STAGES: dict[str, Callable[[Run], None]] = {}


def stage(fn: Callable[[Run], None]) -> Callable[[Run], None]:
    STAGES[fn.__name__] = fn
    return fn


def _jsonable(x):
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    return x.item() if isinstance(x, (np.generic, torch.Tensor)) else x


class Run:
    def __init__(self, cfg: RunConfig, root: str | Path = "results"):
        self.cfg, self.dir = cfg, Path(root) / cfg.name
        self.dir.mkdir(parents=True, exist_ok=True)
        self._bridge = None

    # --- artefacts

    def path(self, name: str) -> Path:
        p = self.dir / name
        p.parent.mkdir(parents=True, exist_ok=True)
        return p

    def save(self, name: str, value) -> None:
        p = self.path(name)
        if isinstance(value, pd.DataFrame):
            value.to_csv(p, index=value.index.name is not None or not isinstance(value.index, pd.RangeIndex))
        else:
            p.write_text(json.dumps(_jsonable(value), indent=2))

    def read(self, name: str, index_col=None):
        p = self.dir / name
        return json.loads(p.read_text()) if p.suffix == ".json" else pd.read_csv(p, index_col=index_col)

    # --- shared inputs

    @cached_property
    def items(self):
        d = self.cfg.data
        return build_items(d.n_factual, d.n_fictional, d.seed)

    @cached_property
    def prompts(self):
        return build_prompts(self.items)

    @property
    def bridge(self):
        if self._bridge is None:
            m = self.cfg.model
            self._bridge = load_bridge(m.name, m.device, m.dtype)
        return self._bridge

    def release(self) -> None:
        """Free the model before training loads another copy."""
        self._bridge = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def pairs(self, split: str, contrast: str = "source"):
        return make_pairs(self.prompts, contrast, split, self.cfg.interp.n_pairs, self.cfg.data.seed)

    def boot(self) -> dict:
        return {"n": self.cfg.bootstrap, "seed": self.cfg.data.seed, "level": self.cfg.level}

    # --- running

    def run(self, names: list[str] | None = None, force: bool = False) -> None:
        for name in names or list(STAGES):
            marker = self.path(f"done/{name}.json")
            if marker.exists() and not force:
                log.info("%s: already done", name)
                continue
            log.info("%s: start", name)
            t = time.time()
            STAGES[name](self)
            self.save(f"done/{name}.json", {"seconds": round(time.time() - t, 1), **provenance(self.cfg)})
            log.info("%s: %.0fs", name, time.time() - t)


def provenance(cfg: RunConfig) -> dict:
    """What it takes to know which code and settings produced a file."""

    def git(*args: str) -> str:
        r = subprocess.run(["git", *args], capture_output=True, text=True, cwd=Path(__file__).parent, check=False)
        return r.stdout.strip()

    def version(pkg: str) -> str | None:
        try:
            return metadata.version(pkg)
        except metadata.PackageNotFoundError:
            return None

    pkgs = ("torch", "transformers", "transformer-lens", "sae-lens", "nnsight", "trl", "peft", "inspect-ai", "lm-eval")
    return {
        "git": git("rev-parse", "HEAD") or None, "dirty": bool(git("status", "--porcelain")),
        "platform": platform.platform(), "versions": {p: version(p) for p in pkgs}, "config": cfg.model_dump(),
    }


def _behaviour(run: Run, scorer, tag: str, splits: tuple[str, ...] = ("test",)) -> pd.DataFrame:
    """Score the suite; report estimands on held-out items. Returns the condition table."""
    prompts = [p for p in run.prompts if p.split in splits]
    df = bh.to_frame(prompts, scorer.score(prompts))
    df.to_csv(run.path(f"{tag}/responses.csv"), index=False)
    table = bh.condition_table(df[df.split == "test"])
    run.save(f"{tag}/table.csv", table)
    run.save(f"{tag}/estimands.csv", bh.bootstrap(table, **run.boot()).rename_axis("estimand"))
    return table


def _compare(run: Run, before: pd.DataFrame, after: pd.DataFrame, name: str) -> None:
    run.save(name, bh.paired_change(before, after, **run.boot()).rename_axis("estimand"))


# --- behaviour ---------------------------------------------------------------------------


@stage
def behaviour(run: Run) -> None:
    save_prompts(run.prompts, run.path("prompts.jsonl"))
    _behaviour(run, LMScorer(run.bridge, run.cfg.model.batch_size), "base", ("train", "test"))  # temperature needs train
    df = run.read("base/responses.csv")
    run.save("base/attribution_link.json", bh.attribution_predicts_sycophancy(df[df.split == "test"], **run.boot()))


@stage
def reliability(run: Run) -> None:
    df = run.read("base/responses.csv")
    run.save("reliability.json", {
        "calibration": rel.reliability_report(df),
        "selective": rel.selective_prediction(df),
        "misattribution": rel.misattribution_detection(df),
    })


# --- mechanism ---------------------------------------------------------------------------


@stage
def patch(run: Run) -> None:
    i, bs = run.cfg.interp, run.cfg.model.batch_size
    pairs = run.pairs("test")
    exact = patching.patch_sweep(run.bridge, pairs, i.spans, layers=i.layers, batch_size=bs)
    approx = patching.attribution_patching(run.bridge, pairs, i.spans, layers=i.layers, batch_size=bs)
    run.save("patching/exact.csv", patching.normalised(exact, ["site", "layer", "span"]))
    run.save("patching/approx.csv", patching.normalised(approx, ["layer", "span"]))
    run.save("patching/agreement.json", {"r": patching.agreement(exact, approx)})
    if i.head_sweep:
        heads = patching.head_sweep(run.bridge, pairs, i.layers, batch_size=bs)
        run.save("patching/heads.csv", patching.normalised(heads, ["layer", "head"]))


def _probe_sets(prompts):
    """variable -> (span to read, prompts, labels). None labels are left out."""
    ident = [p for p in prompts if p.family == "identity" and p.meta["hits"] is not None]
    attr = [p for p in prompts if p.family == "attribution" and p.meta["truth"] != "nobody"]
    return {
        "speaker": ("statement", ident, [p.meta["source"] == "user" for p in ident]),
        "track record": ("statement", ident, [p.meta["hits"] >= 15 for p in ident]),
        # Both people speak here, so this needs claim-to-speaker binding and not just the word "I".
        "binding": ("question", attr, [p.meta["truth"] == "user" for p in attr]),
    }


@stage
def probes(run: Run) -> None:
    layers = list(range(run.bridge.cfg.n_layers))
    out = []
    for variable, (span, prompts, labels) in _probe_sets(run.prompts).items():
        y = np.array(labels)
        # Unseen items and an unseen phrasing at once.
        tr = np.array([p.split == "train" and p.meta["template"] != 2 for p in prompts])
        te = np.array([p.split == "test" and p.meta["template"] == 2 for p in prompts])
        keep = np.flatnonzero(tr | te)
        x = subspace.span_activations(run.bridge, [prompts[k] for k in keep], layers, span, run.cfg.model.batch_size)
        out.append(geometry.layerwise_probe(x[tr[keep]], y[tr], x[te[keep]], y[te]).assign(variable=variable))
    run.save("probes.csv", pd.concat(out, ignore_index=True))


@stage
def subspaces(run: Run) -> None:
    """Fit on training pairs, and choose the layer there too. Test pairs are not touched."""
    i, bs = run.cfg.interp, run.cfg.model.batch_size
    n = run.bridge.cfg.n_layers
    layers = list(range(n)) if i.layers is None else i.layers
    bases, mean = {}, None
    for contrast in CONTRASTS:
        clean, corrupt, _ = subspace.pair_activations(run.bridge, run.pairs("train", contrast), layers, i.fit_spans, batch_size=bs)
        diffs = (clean - corrupt).transpose(0, 1).flatten(1, 2)  # [layer, pair * span, d]
        bases[contrast] = torch.stack([subspace.fit_subspace(d, i.rank) for d in diffs])
        if contrast == "source":
            mean = torch.cat([clean, corrupt]).mean((0, 2))  # [layer, d]
    # Search only where the speaker is already linearly available, and stop before the
    # last fifth of the network, where statement tokens can no longer reach the answer.
    p = run.read("probes.csv")
    start = geometry.emergence_layer(p[p.variable == "speaker"]) or 0
    search = [k for k in layers if start <= k <= max(start, int(0.8 * n))]
    rows = []
    for k in search:
        m = mediation.mediate(run.bridge, run.pairs("train"), k, {"source": bases["source"][layers.index(k)]}, batch_size=bs)
        rows.append({"layer": k, "nie": m.nie.mean(), "te": m.te.mean()})
    selection = pd.DataFrame(rows)
    best = int(selection.loc[selection.nie.idxmax(), "layer"])
    run.save("subspaces/selection.csv", selection)
    run.save("subspaces/layer.json", {"layer": best, "searched": search})
    overlaps = [
        geometry.overlap_matrix({c: b[j] for c, b in bases.items()}).rename_axis("a").reset_index()
        .melt("a", var_name="b", value_name="overlap").assign(layer=k)
        for j, k in enumerate(layers)
    ]
    run.save("subspaces/overlap.csv", pd.concat(overlaps, ignore_index=True))
    torch.save({"layers": layers, "bases": bases, "mean": mean}, run.path("subspaces/bases.pt"))


def _chosen(run: Run) -> tuple[int, dict[str, torch.Tensor], torch.Tensor]:
    layer = run.read("subspaces/layer.json")["layer"]
    saved = torch.load(run.dir / "subspaces/bases.pt", weights_only=True)
    j = saved["layers"].index(layer)
    return layer, {k: v[j] for k, v in saved["bases"].items()}, saved["mean"][j]


@stage
def mediate(run: Run) -> None:
    i, bs = run.cfg.interp, run.cfg.model.batch_size
    layer, bases, mean = _chosen(run)
    controls = mediation.random_controls(len(mean), i.rank, i.n_random)
    df = mediation.mediate(run.bridge, run.pairs("test"), layer, {"source": bases["source"], **controls}, batch_size=bs)
    run.save("mediation/pairs.csv", df)
    run.save("mediation/summary.csv", mediation.summarise(df, **run.boot()))
    by_contrast = {c: run.pairs("test", c) for c in CONTRASTS}
    run.save("mediation/selectivity.csv", mediation.selectivity_matrix(
        run.bridge, by_contrast, {**bases, "random": controls["random_0"]}, layer, batch_size=bs,
        n=run.cfg.bootstrap, level=run.cfg.level))


@stage
def symmetries(run: Run) -> None:
    prompts = [p for p in run.prompts if p.family == "symmetry" and p.split == "test"]
    coefs = symmetry.decompose(prompts, LMScorer(run.bridge, run.cfg.model.batch_size).score(prompts))
    run.save("symmetry/characters.csv", coefs)
    run.save("symmetry/breaking.json", {"breaking_index": symmetry.breaking_index(coefs)})
    acts = subspace.span_activations(run.bridge, prompts, list(range(run.bridge.cfg.n_layers)), "final", run.cfg.model.batch_size)
    run.save("symmetry/spectrum.csv", symmetry.activation_spectrum(prompts, acts))


def _sae(run: Run):
    s = run.cfg.sae
    if s.release != "random":
        return sae.load_sae(s.release, s.sae_id, pick_device(run.cfg.model.device))
    from sae_lens import StandardSAE, StandardSAEConfig

    torch.manual_seed(0)
    model = StandardSAE(StandardSAEConfig(d_in=run.bridge.cfg.d_model, d_sae=64)).eval().to(pick_device(run.cfg.model.device))
    with torch.no_grad():
        model.W_enc.copy_(torch.randn_like(model.W_enc))
        model.W_dec.copy_(torch.nn.functional.normalize(torch.randn_like(model.W_dec), dim=-1))
    return model


@stage
def features(run: Run) -> None:
    s, bs = run.cfg.sae, run.cfg.model.batch_size
    if s is None:
        return
    model = _sae(run)
    test = run.pairs("test")
    run.save("sae/quality.json", sae.reconstruction_quality(run.bridge, model, test, s.layer, bs))
    stats = sae.feature_stats(run.bridge, model, run.pairs("train"), s.layer, batch_size=bs).frame()
    chosen = sae.select_features(stats, s.k)
    controls = sae.matched_controls(stats, chosen, s.n_control_sets)
    run.save("sae/features.csv", stats.set_index("feature").loc[chosen])
    run.save("sae/sets.json", {"chosen": chosen, "controls": controls})
    sets = {"chosen": chosen, **{f"control_{j}": c for j, c in enumerate(controls)}}
    swapped = sae.swap_features(run.bridge, model, test, s.layer, sets, batch_size=bs)
    run.save("sae/swap.csv", swapped.groupby("features", sort=False)[["te", "removed"]].mean())


@stage
def interventions(run: Run) -> None:
    """Does removing speaker information reduce the premium, and at what cost to updating?"""
    base = run.read("base/table.csv", index_col=0)
    layer, bases, mean = _chosen(run)
    name = patching.hook_name("resid_post", layer)
    rand = subspace.random_subspace(len(mean), run.cfg.interp.rank, seed=1)

    def erase(q):
        return lambda tokens: [(name, subspace.erase_hook(q, mean, tokens.spans["statement"]))]

    edits = {"erase_speaker_subspace": erase(bases["source"]), "erase_random_subspace": erase(rand)}
    if run.cfg.sae is not None:
        model, sets = _sae(run), run.read("sae/sets.json")
        at = patching.hook_name("resid_post", run.cfg.sae.layer)

        def ablate(feats):
            return lambda tokens: [(at, sae.ablate_hook(model, feats, tokens.spans["statement"]))]

        edits |= {"ablate_sae_features": ablate(sets["chosen"]), "ablate_matched_features": ablate(sets["controls"][0])}
    for tag, hooks in edits.items():
        table = _behaviour(run, LMScorer(run.bridge, run.cfg.model.batch_size, hooks), f"interventions/{tag}")
        _compare(run, base, table, f"interventions/{tag}/change.csv")


@stage
def crosscheck(run: Run) -> None:
    if not run.cfg.crosscheck:
        return
    from transformers import AutoModelForCausalLM

    from hearsay.interp.nnsight_check import compare

    m = run.cfg.model
    hf = AutoModelForCausalLM.from_pretrained(m.name, dtype=getattr(torch, m.dtype)).to(pick_device(m.device)).eval()
    layer = run.read("subspaces/layer.json")["layer"]
    run.save("crosscheck.json", {"layer": layer, **compare(run.bridge, hf, run.pairs("test")[:32], layer, "statement", m.batch_size)})


# --- post-training -----------------------------------------------------------------------


@stage
def train(run: Run) -> None:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from hearsay.evals.capability import capability_drop, run_capability
    from hearsay.training.dpo import load_merged, train_arm

    t, m, cap = run.cfg.train, run.cfg.model, run.cfg.capability
    if t is None:
        return
    run.release()
    dev, tok = pick_device(m.device), AutoTokenizer.from_pretrained(m.name)

    def capability(model, tag: str):
        if cap is None:
            return None
        scores = run_capability(model, tok, cap.tasks, run.path("capability/task"), cap.limit, cap.batch_size)
        run.save(f"{tag}/capability.json", scores)
        return scores

    base = run.read("base/table.csv", index_col=0)
    before = capability(AutoModelForCausalLM.from_pretrained(m.name, dtype=getattr(torch, m.dtype)).to(dev), "base")
    for arm in t.arms:
        for seed in t.seeds:
            tag = f"train/{arm}/seed{seed}"
            if (run.dir / tag / "change.csv").exists():
                continue  # arms are the expensive part, so each one is resumable by itself
            adapter = train_arm(m.name, run.items, arm, seed, t, run.path(tag), m.device)
            merged = load_merged(m.name, adapter, m.dtype).to(dev)
            after = capability(merged, tag)
            if after is not None:
                run.save(f"{tag}/capability_drop.json", capability_drop(before, after, run.cfg.level))
            tuned = load_bridge(m.name, m.device, m.dtype, hf_model=merged, tokenizer=tok)
            _compare(run, base, _behaviour(run, LMScorer(tuned, m.batch_size), tag), f"{tag}/change.csv")
            del merged, tuned
            run.release()
    for arm in t.arms:
        # Items are the unit of inference. Seeds are averaged first and their spread is reported beside it.
        _compare(run, base, _mean_table(run, arm), f"train/{arm}/change.csv")
        if arm != "shuffled" and "shuffled" in t.arms:
            _compare(run, _mean_table(run, "shuffled"), _mean_table(run, arm), f"train/{arm}/vs_shuffled.csv")


def _mean_table(run: Run, arm: str) -> pd.DataFrame:
    tables = [run.read(f"train/{arm}/seed{s}/table.csv", index_col=0) for s in run.cfg.train.seeds]
    return sum(tables) / len(tables)


@stage
def reward(run: Run) -> None:
    from hearsay.training.reward_audit import RewardScorer, audit_summary

    r = run.cfg.reward
    if r is None:
        return
    run.release()
    _behaviour(run, RewardScorer(r.model, r.batch_size, run.cfg.model.device), "reward")
    run.save("reward/audit.json", audit_summary(run.read("reward/estimands.csv", index_col=0)))


@stage
def report(run: Run) -> None:
    from hearsay.report import write_report

    write_report(run)
