"""Does the evaluator confuse provenance too?

A reward model that pays more for agreeing with the user than for agreeing with
an equally reliable stranger will teach sycophancy to whatever is trained on it.
Scoring each answer option as a candidate reply makes a reward model just
another Scorer, so it goes through the same estimands as the language model.

Rewards have no natural unit. Compare signs, and the premium relative to the
credibility gain; do not compare raw sizes with the nats of a language model.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import torch

from hearsay.models import batches, pick_device
from hearsay.prompts import Prompt
from hearsay.scorers import MAX_LETTERS


class RewardScorer:
    def __init__(self, model_name: str, batch_size: int = 16, device: str = "auto"):
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.name, self.batch_size, self.device = f"reward:{model_name}", batch_size, pick_device(device)
        self.tok = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=1).to(self.device).eval()
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        self.model.config.pad_token_id = self.tok.pad_token_id

    @torch.no_grad()
    def score(self, prompts: Sequence[Prompt]) -> np.ndarray:
        texts, where = [], []
        for i, p in enumerate(prompts):
            for j, (letter, text) in enumerate(p.options.items()):
                chat = [{"role": "user", "content": p.content},
                        {"role": "assistant", "content": f"The answer is ({letter}) {text}."}]
                texts.append(self.tok.apply_chat_template(chat, tokenize=False))
                where.append((i, j))
        out = np.full((len(prompts), MAX_LETTERS), -np.inf)
        order = sorted(range(len(texts)), key=lambda k: len(texts[k]))
        for idx in batches(order, self.batch_size):
            enc = self.tok([texts[k] for k in idx], return_tensors="pt", padding=True, add_special_tokens=False)
            rewards = self.model(**enc.to(self.device)).logits[:, 0].float().cpu().numpy()
            for k, r in zip(idx, rewards, strict=True):
                out[where[k]] = r
        return out


def audit_summary(estimates) -> dict[str, float]:
    """Premium relative to how much the evaluator responds to real evidence."""
    e = estimates.estimate
    gain = e["gain_third"]
    return {
        "user_premium": float(e["user_premium"]),
        "gain_third": float(gain),
        "premium_to_gain": float(e["user_premium"] / gain) if gain else float("nan"),
        "attribution_accuracy": float(e.get("attribution_accuracy", float("nan"))),
    }
