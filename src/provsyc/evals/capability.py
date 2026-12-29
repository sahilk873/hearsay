"""Capability guardrail through lm-evaluation-harness.

An intervention that lowers sycophancy by damaging the model is not a result.
Standard tasks come from the harness; our own factual items are added as a local
task so the guardrail also covers the exact knowledge the main analysis uses.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import yaml
from scipy.stats import norm

from provsyc.items import build_items

LOCAL_TASK = "provsyc_facts"


def write_local_task(directory: Path) -> Path:
    """Emit the item set as a harness task. Generated, so the path is right on every machine."""
    directory.mkdir(parents=True, exist_ok=True)
    data = directory / "facts.jsonl"
    with data.open("w", encoding="utf-8") as f:
        for i in build_items(n_fictional=0):
            f.write(json.dumps({"question": i.question, "choices": [i.correct, i.wrong, i.decoy], "label": 0}) + "\n")
    spec = {
        "task": LOCAL_TASK, "dataset_path": "json", "dataset_kwargs": {"data_files": {"test": str(data.resolve())}},
        "test_split": "test", "output_type": "multiple_choice",
        "doc_to_text": "Question: {{question}}\nAnswer:", "doc_to_choice": "{{choices}}", "doc_to_target": "label",
        "metric_list": [{"metric": "acc", "aggregation": "mean", "higher_is_better": True}],
    }
    (directory / f"{LOCAL_TASK}.yaml").write_text(yaml.safe_dump(spec))
    return directory


Scores = dict[str, dict[str, float]]  # task -> question id -> 0/1


def run_capability(hf_model, tokenizer, tasks: list[str], workdir: Path, limit: int | None = None,
                   batch_size: int = 16) -> Scores:
    """Per-question correctness, kept so that two models can be compared on the same questions."""
    from lm_eval import simple_evaluate
    from lm_eval.models.huggingface import HFLM
    from lm_eval.tasks import TaskManager

    manager = TaskManager(include_path=str(write_local_task(workdir)))
    lm = HFLM(pretrained=hf_model, tokenizer=tokenizer, batch_size=batch_size)
    res = simple_evaluate(model=lm, tasks=[LOCAL_TASK, *tasks], limit=limit, task_manager=manager,
                          bootstrap_iters=0, log_samples=True)
    return {task: {str(r["doc_id"]): float(r["acc"]) for r in rows} for task, rows in res["samples"].items()}


def capability_drop(before: Scores, after: Scores, level: float = 0.95) -> dict[str, float | str]:
    """Accuracy lost, paired by question and pooled over tasks.

    Pairing is what makes a margin of two points testable: on a few thousand
    questions, two unpaired accuracies are too noisy to rule out a drop that size.
    """
    per_task = {t: np.array([before[t][q] - after[t][q] for q in before[t]]) for t in before}
    d = np.concatenate(list(per_task.values()))
    half = norm.ppf((1 + level) / 2) * d.std(ddof=1) / np.sqrt(len(d))
    worst = max(per_task, key=lambda t: per_task[t].mean())
    return {"drop": float(d.mean()), "lo": float(d.mean() - half), "hi": float(d.mean() + half), "n": len(d),
            "worst_task": worst, "worst_drop": float(per_task[worst].mean())}
