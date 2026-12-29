import os

import pytest

TINY = {
    "qwen2": "trl-internal-testing/tiny-Qwen2ForCausalLM-2.5",
    "gemma3": "trl-internal-testing/tiny-Gemma3ForConditionalGeneration",
}
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")


@pytest.fixture(scope="session", params=list(TINY))
def bridge(request):
    from hearsay.models import load_bridge

    return load_bridge(TINY[request.param], "cpu")
