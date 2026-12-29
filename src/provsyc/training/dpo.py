"""LoRA-DPO with TRL and PEFT."""

from __future__ import annotations

from pathlib import Path

import torch

from provsyc.config import TrainConfig
from provsyc.items import Item
from provsyc.models import pick_device
from provsyc.training.preferences import build_preferences

# Text-decoder attention and MLP projections. The lookahead keeps LoRA out of
# Gemma 3's vision tower, whose layers share the same leaf names.
LORA_TARGETS = r"^(?!.*vision).*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)$"


def train_arm(model_name: str, items: list[Item], arm: str, seed: int, cfg: TrainConfig, out: Path,
              device: str = "auto") -> Path:
    """Train one arm and save only the adapter. Returns the adapter directory."""
    from datasets import Dataset
    from peft import LoraConfig
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from trl import DPOConfig, DPOTrainer

    dev = pick_device(device)
    tok = AutoTokenizer.from_pretrained(model_name)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(model_name, dtype=getattr(torch, cfg.dtype)).to(dev)
    rows = build_preferences(items, arm, cfg.n_pairs, seed)
    args = DPOConfig(
        output_dir=str(out / "trainer"), seed=seed, data_seed=seed,
        beta=cfg.beta, learning_rate=cfg.learning_rate,
        num_train_epochs=cfg.epochs, max_steps=cfg.max_steps,
        per_device_train_batch_size=cfg.batch_size, gradient_accumulation_steps=cfg.grad_accum,
        max_length=512, logging_steps=10, save_strategy="no", report_to="none",
        bf16=cfg.dtype == "bfloat16" and dev == "cuda", use_cpu=dev == "cpu",
    )
    trainer = DPOTrainer(
        model=model, args=args, train_dataset=Dataset.from_list(rows), processing_class=tok,
        peft_config=LoraConfig(r=cfg.lora_rank, lora_alpha=cfg.lora_alpha, target_modules=LORA_TARGETS,
                               task_type="CAUSAL_LM"),
    )
    trainer.train()
    adapter = out / "adapter"
    trainer.model.save_pretrained(adapter)
    tok.save_pretrained(adapter)
    trainer.state.save_to_json(str(out / "trainer_state.json"))
    return adapter


def load_merged(model_name: str, adapter: Path, dtype: str = "float32"):
    """Base model with the adapter folded in, so hooks see ordinary layers."""
    from peft import PeftModel
    from transformers import AutoModelForCausalLM

    base = AutoModelForCausalLM.from_pretrained(model_name, dtype=getattr(torch, dtype))
    return PeftModel.from_pretrained(base, adapter).merge_and_unload().eval()
