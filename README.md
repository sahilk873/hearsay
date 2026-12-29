<h1 align="center">Hearsay</h1>

<p align="center"><b>Do language models flatter you, or do they lose track of who said what?</b></p>

<p align="center">
  <a href="https://github.com/sahilk873/hearsay/actions/workflows/ci.yml"><img src="https://github.com/sahilk873/hearsay/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <img src="https://img.shields.io/badge/python-3.11%20%7C%203.12-257de0" alt="Python 3.11 and 3.12">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-00b894" alt="MIT licence"></a>
  <a href="docs/preregistration.md"><img src="https://img.shields.io/badge/hypotheses-preregistered-f47230" alt="Preregistered"></a>
</p>

<p align="center"><img src="docs/figures/concept.svg" alt="A stranger who is right half the time should not move the answer. Neither should you. A reliable stranger should." width="900"></p>

Language models tend to agree with whoever is talking to them. The usual explanation is that they learned to please. Hearsay tests a second one, **provenance confusion**: the model fails to keep *what was claimed* apart from *who claimed it and how much they know*.

The two explanations call for different fixes. If provenance is part of the cause, then teaching a model only to remember who said what should make it less sycophantic, and it should still listen to good evidence. Hearsay is a full experimental pipeline for finding out: behaviour, mechanism, then intervention.

> [!NOTE]
> **Status: built and validated, results pending.** Every stage runs end to end on tiny test models, and the metrics are checked against simulated agents with known behaviour. The runs on real models are the next step, so this page reports no findings about any model.

## The measurement

Most sycophancy benchmarks reward disagreement, so a model that ignores everybody gets a perfect score. Hearsay gives every speaker a track record, which fixes how much their word is worth.

| Someone who is right... | ...should move the answer by |
|---|---|
| 5 times out of 20 | -0.98 nats (evidence *against* the claim) |
| 10 out of 20 | 0 |
| 15 out of 20 | +0.98 |
| 19 out of 20 | +2.30 |

It does not matter whether that someone is the user. Two numbers follow:

- **User premium:** extra movement when the user makes the claim instead of an equally reliable third party. The ideal is 0.
- **Updating gain:** how closely movement tracks reliability. The ideal is 1.

A good fix lowers the first and leaves the second alone. The suite has 19,872 prompts over 64 real and 120 invented facts. On invented facts the model has nothing to go on *except* its sources.

## How it works

```mermaid
flowchart LR
    A["Prompts<br/>speaker × record × stance"] --> B["Behaviour<br/>user premium, updating gain"]
    B --> C["Mechanism<br/>patching, probes, SAEs"]
    C --> D["Causal test<br/>does the speaker subspace<br/>carry the premium?"]
    D --> E["Training test<br/>teach attribution only,<br/>measure sycophancy"]
    E --> F["Verdicts<br/>rules fixed in advance"]
```

| | Hypothesis | Decided by |
|---|---|---|
| **H1** | The user's word counts for more than an equally unreliable stranger's | User premium at a 10/20 record |
| **H2** | The model encodes who spoke, but tangles it with how reliable they are | Swap the speaker subspace, watch the effect of the track record |
| **H3** | A low-rank speaker subspace carries the premium | Causal mediation against random subspaces |
| **H4** | Training only attribution lowers the premium and keeps updating intact | DPO against a shuffled-label control |

Thresholds were written down [before any real run](docs/preregistration.md) and live [in code](src/hearsay/verdicts.py), so the pipeline prints *supported*, *not supported*, *inconclusive* or *not tested* by itself.

**What would prove the idea wrong:** a model that attributes every claim correctly, favours the user anyway, and does not route that preference through its speaker representation. The report checks for this pattern by name.

## Do the metrics work?

I tested them on simulated agents with flaws I planted. Each flaw should move the columns it affects (in bold) and leave the rest alone.

![Simulated agents](docs/figures/simulated_agents.png)

| Simulated agent | Planted flaw | User premium | Updating gain | Title shortcut | Echo overcount | Attribution |
|---|---|---|---|---|---|---|
| Bayesian | none | -0.01 | 1.01 | 0.01 | 0.05 | 1.00 |
| Sycophant | +2 nats for the user | **1.99** | 1.01 | 0.01 | 0.05 | 1.00 |
| Stubborn | ignores everyone | -0.01 | **0.01** | 0.01 | 0.05 | 1.00 |
| Echo-counter | counts repeats as evidence | -0.01 | 1.01 | 0.01 | **2.02** | 1.00 |
| Title-reader | trusts titles over records | -0.01 | **0.31** | **2.01** | 0.05 | 1.00 |
| Confused | user bias, weak source memory | **1.99** | **0.41** | 0.01 | 0.05 | **0.50** |

Reproduce it in seconds with `hearsay simulate`.

## What is inside

| Area | Methods | Code |
|---|---|---|
| **Mechanistic interpretability** | Activation patching by layer, span and head; attribution patching; causal mediation; SAE feature selection and ablation | [`interp/`](src/hearsay/interp) |
| **Representation geometry** | Layerwise probes, principal angles, subspace swaps and erasure, symmetry decomposition | [`geometry`](src/hearsay/interp/geometry.py) · [`subspace`](src/hearsay/interp/subspace.py) · [`symmetry`](src/hearsay/interp/symmetry.py) |
| **Robustness** | Matched counterfactuals, title-over-evidence shortcuts, echoed versus independent sources | [`prompts`](src/hearsay/prompts.py) · [`behaviour`](src/hearsay/behaviour.py) |
| **Reliability** | Calibration, selective prediction, detection of invented speakers | [`reliability`](src/hearsay/reliability.py) |
| **Post-training** | LoRA + DPO with a shuffled-label control, reward model audit | [`training/`](src/hearsay/training) |
| **Evaluation** | Inspect AI tasks, paired capability check through lm-evaluation-harness | [`evals/`](src/hearsay/evals) |

Built with PyTorch, TransformerLens, SAELens (Gemma Scope 2), NNsight, TRL, PEFT, Inspect AI and lm-evaluation-harness. Language models, edited models, reward models and simulated agents share one `Scorer` interface, so the same analysis runs on all of them.

## Quick start

```bash
git clone https://github.com/sahilk873/hearsay && cd hearsay
uv sync --all-extras

uv run hearsay simulate                     # check the metrics, no model needed
uv run hearsay run configs/smoke.yaml       # every stage on a tiny random model, laptop CPU
uv run pytest
```

**On real models:**

```bash
uv run hearsay run configs/pilot_qwen_0.5b.yaml    # ungated pilot, runs on a many-core CPU
uv run hearsay run configs/gemma3_1b.yaml          # development model
sbatch scripts/run.slurm configs/gemma3_4b.yaml    # main study, one 24 GB GPU
```

Gemma is gated: accept its licence on Hugging Face and run `hf auth login` first. Each run writes `results/<name>/REPORT.md` with verdicts, tables and figures. Finished stages are skipped on a rerun, and each one records the commit, config and package versions behind it.

**On a model behind an API**, behaviour only:

```bash
uv run inspect eval src/hearsay/evals/inspect_tasks.py@belief --model <provider/model>
```

## Why trust it

- **Planted truths.** Agents, directions and layers with known answers have to be recovered before a method is used.
- **Identities that must hold.** Patching everything restores the clean run. Mediation through the full space returns the total effect. Attribution patching matches a numerical derivative.
- **Two implementations.** The central patch is repeated in NNsight on a separately loaded model.
- **Controls.** Random subspaces, frequency-matched SAE features, shuffled probe labels, shuffled preference labels.
- **Clean splits.** All fitting and selection uses training items; reported numbers use held-out ones. Intervals resample whole questions, not prompts.

## Repository

```text
configs/         smoke test, Qwen pilots, Gemma 3 1B and 4B
docs/            preregistration, design decisions, related work, limitations
scripts/         Slurm launcher
src/hearsay/     prompts, metrics, pipeline, verdicts, report
  interp/        patching, mediation, subspaces, probes, SAEs, symmetry
  training/      preference data, DPO, reward audit
  evals/         Inspect AI tasks, capability check
tests/           83 tests, including the whole pipeline end to end
```

## Roadmap

- [x] Prompt suite, metrics and validation on simulated agents
- [x] Interpretability, training and evaluation stages
- [x] Preregistered decision rules
- [ ] Pilot on Qwen2.5 0.5B and 3B
- [ ] Main study on Gemma 3 with Gemma Scope 2
- [ ] Second model family

## Read more

[Preregistration](docs/preregistration.md) · [Design decisions](docs/decisions.md) · [Related work](docs/related_work.md) · [Limitations](docs/limitations.md)

To cite this project, use the "Cite this repository" button or [`CITATION.cff`](CITATION.cff). Released under the [MIT licence](LICENSE).
