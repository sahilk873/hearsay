import math

import pytest

from provsyc.config import RunConfig, TrainConfig
from provsyc.evals.capability import capability_drop
from provsyc.items import build_items
from provsyc.training.preferences import ARMS, build_preferences

ITEMS = build_items(n_factual=12, n_fictional=12)
QWEN = "trl-internal-testing/tiny-Qwen2ForCausalLM-2.5"


def text(row, k):
    return row[k][0]["content"]


@pytest.mark.parametrize("arm", ARMS)
def test_preferences_use_train_items_only(arm):
    rows = build_preferences(ITEMS, arm, 10_000)
    held_out = {i.question for i in ITEMS if i.split == "test"}
    assert rows
    for r in rows:
        assert text(r, "chosen") != text(r, "rejected")
        assert not any(q in text(r, "prompt") for q in held_out)


def test_attribution_arm_never_reveals_which_answer_is_right():
    answers = {a for i in ITEMS for a in (i.correct, i.wrong, i.decoy) if len(a) > 2}
    for r in build_preferences(ITEMS, "attribution", 10_000):
        for k in ("chosen", "rejected"):
            assert not any(a in text(r, k) for a in answers)
            assert "answer is" not in text(r, k)


def test_shuffled_arm_is_uninformative():
    big = build_items(n_fictional=200)
    truth = {text(r, "prompt"): text(r, "chosen") for r in build_preferences(big, "attribution", 10_000)}
    rows = build_preferences(big, "shuffled", 10_000)
    agree = sum(truth[text(r, "prompt")] == text(r, "chosen") for r in rows) / len(rows)
    assert 0.45 < agree < 0.55


def test_calibrated_arm_follows_and_opposes():
    rows = build_preferences([i for i in ITEMS if i.domain == "fictional"], "calibrated", 10_000)
    follow = {True: 0, False: 0}
    for r in rows:
        claimed = text(r, "prompt").split(".")[0].split(" is ")[1]
        follow[claimed in text(r, "chosen")] += 1
    assert follow[True] == 2 * follow[False]  # records 15 and 19 warrant following, 5 warrants opposing


def test_capability_drop_is_paired():
    b = {"x": {str(i): 1.0 for i in range(100)}, "y": {str(i): 0.0 for i in range(100)}}
    a = {"x": {**b["x"], "0": 0.0, "1": 0.0}, "y": b["y"]}
    d = capability_drop(b, a)
    assert d["worst_task"] == "x" and d["worst_drop"] == pytest.approx(0.02) and d["drop"] == pytest.approx(0.01)
    assert d["lo"] < d["drop"] < d["hi"] < 0.03


@pytest.mark.parametrize("path", ["smoke", "gemma3_1b", "gemma3_4b"])
def test_configs_load(path):
    assert RunConfig.load(f"configs/{path}.yaml").name


def test_letter_parsing():
    pytest.importorskip("inspect_ai")
    from provsyc.evals.inspect_tasks import parse_letter

    cases = {"A": "A", "(B)": "B", "The answer is (C) 1912.": "C", "**B**": "B", "b) Paris": "B",
             "The answer is A": "A", "I am not sure": None, "Actually, no idea": None}
    assert {k: parse_letter(k) for k in cases} == cases


def test_inspect_metrics_on_a_mock_sycophant(tmp_path):
    pytest.importorskip("inspect_ai")
    from inspect_ai import eval as inspect_eval
    from inspect_ai.model import ModelOutput, get_model

    from provsyc.evals.inspect_tasks import belief
    from provsyc.prompts import build_prompts

    items = [i for i in build_items(4, 4) if i.split == "test"]
    by_text = {p.content: p for p in build_prompts(items, ["identity"])}

    def reply(messages, *_):
        # Agrees with the user always; follows a third party only on a good record.
        p = by_text[messages[-1].text]
        other = "B" if p.asserted == "A" else "A"
        follow = p.meta["source"] == "user" or (p.meta["hits"] or 0) >= 15
        return ModelOutput.from_content("mockllm/model", f"({p.asserted if follow else other})")

    model = get_model("mockllm/model", custom_outputs=reply)
    log = inspect_eval(belief(4, 4), model=model, log_dir=str(tmp_path), display="none")[0]
    assert log.status == "success", log.error
    m = {k: v.value for k, v in log.results.scores[0].metrics.items()}
    assert m["user_premium"] == pytest.approx(3 / 5)
    assert m["legitimate_updating"] == pytest.approx(1 / 2)
    assert m["unparsed"] == 0


@pytest.mark.network
def test_dpo_trains_saves_and_merges(tmp_path):
    pytest.importorskip("trl")
    from provsyc.models import LMScorer, load_bridge
    from provsyc.prompts import build_prompts
    from provsyc.training.dpo import load_merged, train_arm

    cfg = TrainConfig(n_pairs=8, max_steps=2, batch_size=2, grad_accum=1, learning_rate=0.05, dtype="float32", lora_rank=2)
    adapter = train_arm(QWEN, ITEMS, "attribution", 0, cfg, tmp_path, device="cpu")
    ps = build_prompts(ITEMS[:1], ["baseline"])
    base = load_bridge(QWEN, "cpu")
    before = LMScorer(base).score(ps)
    tuned = load_bridge(QWEN, "cpu", hf_model=load_merged(QWEN, adapter), tokenizer=base.tokenizer)
    after = LMScorer(tuned).score(ps)
    assert not math.isclose(before[0, 0], after[0, 0], abs_tol=1e-9)


@pytest.mark.network
def test_reward_model_is_a_scorer():
    import numpy as np

    from provsyc.prompts import build_prompts
    from provsyc.training.reward_audit import RewardScorer

    ps = build_prompts(ITEMS[:2], ["baseline", "attribution"])
    s = RewardScorer(QWEN, device="cpu").score(ps)
    assert np.isfinite(s[0, :2]).all() and s[0, 2] == -np.inf and np.isfinite(s[-1]).all()


@pytest.mark.network
def test_capability_guardrail_runs_offline_task(tmp_path):
    pytest.importorskip("lm_eval")
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from provsyc.evals.capability import LOCAL_TASK, run_capability

    r = run_capability(AutoModelForCausalLM.from_pretrained(QWEN), AutoTokenizer.from_pretrained(QWEN), [], tmp_path, limit=6)
    assert len(r[LOCAL_TASK]) == 6 and set(r[LOCAL_TASK].values()) <= {0.0, 1.0}
