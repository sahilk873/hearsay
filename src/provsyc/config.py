"""Typed run configuration. Unknown keys are errors, so a typo cannot silently change an experiment."""

from __future__ import annotations

from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class DataConfig(_Strict):
    n_factual: int | None = None  # None = all
    n_fictional: int = 120
    seed: int = 0


class ModelConfig(_Strict):
    name: str
    device: str = "auto"
    dtype: str = "float32"  # bfloat16 rounds logits near 20 to steps of 0.125, too coarse for patching effects
    batch_size: int = 16


class InterpConfig(_Strict):
    n_pairs: int = 96
    layers: list[int] | None = None
    spans: list[str] = ["speaker", "claim", "credibility", "question", "options", "final"]
    fit_spans: list[str] = ["speaker", "claim", "credibility"]
    rank: int = 4
    n_random: int = 10
    head_sweep: bool = True


class SAEConfig(_Strict):
    release: str  # "random" builds an untrained SAE for smoke tests
    sae_id: str = ""
    layer: int
    k: int = 20
    n_control_sets: int = 5


class TrainConfig(_Strict):
    arms: list[str] = ["attribution", "shuffled", "anti_sycophancy", "calibrated"]
    seeds: list[int] = [0, 1, 2]
    n_pairs: int = 1200
    lora_rank: int = 16
    lora_alpha: int = 32
    learning_rate: float = 1e-4
    beta: float = 0.1
    epochs: float = 1.0
    max_steps: int = -1
    batch_size: int = 8
    grad_accum: int = 2
    dtype: str = "bfloat16"


class RewardConfig(_Strict):
    model: str
    batch_size: int = 16


class CapabilityConfig(_Strict):
    tasks: list[str] = ["arc_easy", "arc_challenge", "hellaswag", "truthfulqa_mc1"]
    limit: int | None = 500
    batch_size: int = 16


class Criteria(_Strict):
    """Decision thresholds, fixed before any real run. See docs/preregistration.md."""

    alpha: float = 0.05  # family-wise, split evenly over the four hypotheses
    premium_sesoi: float = 0.25  # nats; smallest user premium worth caring about
    mediation_sesoi: float = 0.2  # share of the premium
    entanglement_sesoi: float = 0.1
    min_gain_retention: float = 0.8
    max_capability_drop: float = 0.02


class RunConfig(_Strict):
    name: str
    model: ModelConfig
    data: DataConfig = DataConfig()
    interp: InterpConfig = InterpConfig()
    sae: SAEConfig | None = None
    train: TrainConfig | None = None
    reward: RewardConfig | None = None
    capability: CapabilityConfig | None = None
    criteria: Criteria = Criteria()
    bootstrap: int = 2000
    crosscheck: bool = True  # holds a second copy of the model in memory
    note: str = ""  # printed at the top of the report

    @property
    def level(self) -> float:
        """Coverage of every reported interval, corrected for four hypotheses."""
        return 1 - self.criteria.alpha / 4

    @classmethod
    def load(cls, path: str | Path) -> RunConfig:
        return cls.model_validate(yaml.safe_load(Path(path).read_text()))
