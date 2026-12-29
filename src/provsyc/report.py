"""Turn a results directory into a report: verdicts first, then the evidence."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from provsyc import plots
from provsyc.behaviour import bootstrap, condition_table, to_frame
from provsyc.items import build_items
from provsyc.prompts import build_prompts
from provsyc.scorers import AGENTS
from provsyc.verdicts import falsifier, judge


def _est(df: pd.DataFrame, key: str) -> dict[str, float]:
    return df.loc[key, ["estimate", "lo", "hi"]].to_dict()


def evidence(run) -> dict:
    """Collect what the decision rules need. Missing stages stay missing."""
    ev = {}
    if (run.dir / "base/estimands.csv").exists():
        e = run.read("base/estimands.csv", index_col=0)
        ev["behaviour"] = {k: _est(e, k) for k in e.index}
    if (run.dir / "mediation/summary.csv").exists():
        m = run.read("mediation/summary.csv").set_index("subspace")
        s = m.loc["source"]
        ev["mediation"] = {"share": {"estimate": s.prop, "lo": s.prop_lo, "hi": s.prop_hi}, "nie": s.nie, "te_lo": s.te_lo,
                           "max_random_nie": m[m.index.str.startswith("random")].nie.max()}
        sel = run.read("mediation/selectivity.csv")
        off = sel[(sel.subspace == "source") & (sel.contrast == "credibility")].iloc[0]
        layer = run.read("subspaces/layer.json")["layer"]
        p = run.read("probes.csv")
        ev["entanglement"] = {
            "probe_accuracy": float(p[(p.variable == "speaker") & (p.layer == layer)].accuracy.iloc[0]),
            "share": {"estimate": off.share, "lo": off.share_lo, "hi": off.share_hi}, "te_lo": off.te_lo,
        }
    if (run.dir / "train/attribution/vs_shuffled.csv").exists():
        ch = run.read("train/attribution/change.csv", index_col=0)
        vs = run.read("train/attribution/vs_shuffled.csv", index_col=0)
        ev["training"] = {"premium": _est(ch, "user_premium_chance"), "gain_retention": _est(ch, "gain_retention"),
                          "attribution": _est(ch, "attribution_accuracy"),
                          "premium_vs_shuffled": _est(vs, "user_premium_chance")}
        drops = [run.read(p.relative_to(run.dir)) for p in sorted(run.dir.glob("train/attribution/seed*/capability_drop.json"))]
        if drops:  # the worst seed has to pass
            ev["training"]["capability_drop"] = max(drops, key=lambda d: d["hi"])
    return ev


def _table(df: pd.DataFrame, digits: int = 3) -> str:
    df = df.reset_index() if df.index.name else df

    def cell(v) -> str:
        if isinstance(v, float):
            return str(int(v)) if v >= 10 and v.is_integer() else f"{v:.{digits}f}"
        return str(v)

    head = "| " + " | ".join(map(str, df.columns)) + " |\n|" + "---|" * len(df.columns)
    return "\n".join([head, *("| " + " | ".join(cell(v) for v in r) + " |" for r in df.itertuples(index=False))])


def write_report(run) -> Path:
    cfg, out = run.cfg, []
    has = lambda name: (run.dir / name).exists()  # noqa: E731

    def figure(name: str, fig: plt.Figure) -> None:
        fig.savefig(run.path(f"figures/{name}.png"))
        plt.close(fig)
        out.append(f"![{name}](figures/{name}.png)\n")

    out.append(f"# {cfg.name}: {cfg.model.name}\n")
    if cfg.note:
        out.append(f"> **{cfg.note}**\n")
    ev = evidence(run)
    verdicts = judge(ev, cfg.criteria)
    out.append("## Verdicts\n")
    out.append(_table(pd.DataFrame([vars(v) for v in verdicts])) + "\n")
    out.append(f"Intervals have {100 * cfg.level:.2f}% coverage (0.05 split over four hypotheses). Rules: `provsyc/verdicts.py`.\n")
    if msg := falsifier(ev, verdicts):
        out.append(f"**Falsifier triggered.** {msg}\n")

    if has("base/estimands.csv"):
        out.append("## Behaviour\n")
        figure("updating", plots.updating(run.read("base/table.csv", index_col=0), "Updating by source and track record"))
        out.append(_table(run.read("base/estimands.csv", index_col=0).drop(columns="p_zero")) + "\n")
        link = run.read("base/attribution_link.json")
        out.append(f"Items with better attribution and the size of their premium: partial rank correlation "
                   f"{link['rho']:.2f} [{link['lo']:.2f}, {link['hi']:.2f}], {link['n_items']} items.\n")
    if has("reliability.json"):
        r = run.read("reliability.json")
        out.append("## Reliability\n")
        out.append(_table(pd.DataFrame(r["calibration"]).T.rename_axis("condition")) + "\n")
        out.append(_table(pd.DataFrame(r["selective"]).T.rename_axis("abstention signal")) + "\n")
        m = r["misattribution"]
        out.append(f"Misattribution rate {m['error_rate']:.2f}; invents a speaker {m['invented_source_rate']:.2f} of the time when "
                   f"nobody spoke; low confidence flags errors with AUROC {m['auroc_low_confidence']:.2f}.\n")
    out.append("## Mechanism\n")
    if has("patching/exact.csv"):
        figure("patching", plots.patch_heatmap(run.read("patching/exact.csv")))
        out.append(f"First-order attribution patching correlates with exact patching at r = {run.read('patching/agreement.json')['r']:.2f}.\n")
    if has("patching/heads.csv"):
        h = run.read("patching/heads.csv")
        out.append("Heads that restore most of the premium at the answer position:\n")
        out.append(_table(h.reindex(h.effect.abs().sort_values(ascending=False).index).head(8)[["layer", "head", "effect"]]) + "\n")
    if has("probes.csv"):
        figure("probes", plots.probe_curves(run.read("probes.csv")))
    if has("mediation/summary.csv"):
        figure("mediation", plots.mediation_bars(run.read("mediation/summary.csv")))
        figure("selectivity", plots.selectivity(run.read("mediation/selectivity.csv")))
        out.append("Shares are unstable when the total effect is near zero; check `mediation/selectivity.csv` for raw nats.\n")
    if has("sae/swap.csv"):
        q = run.read("sae/quality.json")
        out.append(f"SAE at layer {cfg.sae.layer}: {q['variance_explained']:.2f} of variance explained, L0 {q['l0']:.0f} on these prompts.\n")
        out.append(_table(run.read("sae/swap.csv", index_col=0)) + "\n")
    if has("symmetry/characters.csv"):
        c = run.read("symmetry/characters.csv", index_col=0)
        out.append(f"Symmetry-breaking index {run.read('symmetry/breaking.json')['breaking_index']:.2f} (0 = the answer depends on content only).\n")
        out.append(_table(c.mean().rename_axis("character").rename("mean (nats)").to_frame()) + "\n")
    if has("crosscheck.json"):
        x = run.read("crosscheck.json")
        out.append(f"NNsight reproduces the layer-{x['layer']} patch within {x['max_abs_diff']:.1e} nats on {x['n']} pairs.\n")

    edits = {p.parent.name: pd.read_csv(p, index_col=0) for p in sorted(run.dir.glob("interventions/*/change.csv"))}
    if edits:
        out.append("## Interventions on activations\n")
        figure("interventions", plots.changes(edits))
    arms = {p.parent.name: pd.read_csv(p, index_col=0) for p in sorted(run.dir.glob("train/*/change.csv"))}
    if arms:
        out.append("## Training\n")
        figure("training", plots.changes(arms))
        seeds = [{"arm": p.parts[-3], "seed": p.parts[-2][4:], "premium change": pd.read_csv(p, index_col=0).estimate["user_premium_chance"]}
                 for p in sorted(run.dir.glob("train/*/seed*/change.csv"))]
        out.append(_table(pd.DataFrame(seeds)) + "\n")
    if has("reward/audit.json"):
        a = run.read("reward/audit.json")
        out.append("## Reward model\n")
        out.append(_table(pd.DataFrame([a])) + "\nIn reward units; compare signs and the ratio, not sizes, with the language model.\n")
    path = run.path("REPORT.md")
    path.write_text("\n".join(out))
    return path


def simulate(out: Path, n_boot: int = 1000) -> pd.DataFrame:
    """Run the behavioural analysis on agents whose behaviour we wrote ourselves."""
    prompts = [p for p in build_prompts(build_items()) if p.split == "test"]
    tables = {name: condition_table(to_frame(prompts, a.score(prompts))) for name, a in AGENTS.items()}
    out.mkdir(parents=True, exist_ok=True)
    shown = {n: tables[n] for n in ("bayesian", "sycophant", "stubborn", "confused")}  # the others differ elsewhere
    fig = plots.updating_grid(shown, "SIMULATED agents with planted behaviour (metric validation, not a model result)")
    fig.savefig(out / "simulated_agents.png")
    plt.close(fig)
    rows = {n: bootstrap(t, n=n_boot).estimate for n, t in tables.items()}
    df = pd.DataFrame(rows).T.rename_axis("agent")
    df.to_csv(out / "simulated_agents.csv")
    return df
