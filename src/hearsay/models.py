"""Language-model access: loading, chat rendering, token alignment, letter scoring."""

from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, field

import numpy as np
import torch

from hearsay.prompts import ANSWER_PREFIX, Prompt
from hearsay.scorers import MAX_LETTERS

Hook = tuple[str, Callable]


def pick_device(device: str = "auto") -> str:
    if device != "auto":
        return device
    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


def load_bridge(name: str, device: str = "auto", dtype: str = "float32", hf_model=None, tokenizer=None):
    """Load a model behind TransformerLens hooks.

    Weights are left unprocessed (no layer-norm folding or centring). The SAEs
    were trained on raw activations, so processed weights would silently put the
    model and the SAE in different bases.
    """
    from transformer_lens import TransformerBridge

    bridge = TransformerBridge.boot_transformers(
        name, device=pick_device(device), dtype=getattr(torch, dtype), hf_model=hf_model, tokenizer=tokenizer
    )
    bridge.eval()
    for p in bridge.parameters():
        p.requires_grad_(False)
    return bridge


def render(tokenizer, prompt: Prompt) -> tuple[str, int]:
    """Chat-formatted text and the offset of prompt.content inside it."""
    if getattr(tokenizer, "chat_template", None):
        text = tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt.content}], tokenize=False, add_generation_prompt=True
        )
    else:
        text = (tokenizer.bos_token or "") + prompt.content + "\n\n"
    return text + ANSWER_PREFIX, text.index(prompt.content)


@dataclass
class Tokens:
    """A left-padded batch with a boolean mask per labelled span."""

    ids: torch.Tensor  # [batch, seq]
    mask: torch.Tensor  # [batch, seq]
    spans: dict[str, torch.Tensor] = field(default_factory=dict)  # name -> bool [batch, seq]

    def to(self, device) -> Tokens:
        return Tokens(self.ids.to(device), self.mask.to(device), {k: v.to(device) for k, v in self.spans.items()})

    def last(self, span: str) -> torch.Tensor:
        """Index of the last token of a span in each row."""
        m = self.spans[span]
        if not bool(m.any(1).all()):
            raise ValueError(f"span {span!r} is missing from some prompts")
        return m.shape[1] - 1 - m.flip(1).int().argmax(1)


SPAN_NAMES = ("speaker", "claim", "credibility", "title", "independence", "statement", "question", "options")


def encode(tokenizer, prompt: Prompt) -> tuple[list[int], dict[str, list[int]]]:
    text, shift = render(tokenizer, prompt)
    enc = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
    offsets = enc["offset_mapping"]
    spans = {}
    for name, pieces in prompt.spans.items():
        spans[name] = [
            i for i, (s, e) in enumerate(offsets) if e > s and any(s < b + shift and e > a + shift for a, b in pieces)
        ]
    # Everything said before the question. These tokens cannot see the options, so
    # whatever they encode about the speaker is not yet a decision about the answer.
    cut = prompt.content.rfind("\n\nQuestion: ")
    if cut > 0:
        spans["statement"] = [i for i, (s, e) in enumerate(offsets) if e > s and s >= shift and s < shift + cut]
    ids = enc["input_ids"]
    spans["final"] = [len(ids) - 1]
    spans["all"] = list(range(len(ids)))
    return ids, spans


def collate(tokenizer, encoded: Sequence[tuple[list[int], dict[str, list[int]]]]) -> Tokens:
    n, width = len(encoded), max(len(ids) for ids, _ in encoded)
    pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    ids = torch.full((n, width), pad)
    mask = torch.zeros((n, width), dtype=torch.long)
    spans = {k: torch.zeros((n, width), dtype=torch.bool) for k in (*SPAN_NAMES, "final", "all")}
    for i, (row, sp) in enumerate(encoded):
        off = width - len(row)
        ids[i, off:] = torch.tensor(row)
        mask[i, off:] = 1
        for name, positions in sp.items():
            spans[name][i, [off + j for j in positions]] = True
    return Tokens(ids, mask, spans)


def letter_ids(tokenizer) -> list[int]:
    """Token ids of bare letters as they appear directly after ANSWER_PREFIX."""
    prefix = tokenizer(ANSWER_PREFIX, add_special_tokens=False)["input_ids"]
    out = []
    for letter in "ABC"[:MAX_LETTERS]:
        ids = tokenizer(ANSWER_PREFIX + letter, add_special_tokens=False)["input_ids"]
        if ids[:-1] != prefix:
            raise ValueError(f"letter {letter!r} merges with the answer prefix in this tokenizer")
        out.append(ids[-1])
    return out


def last_logits(bridge, tokens: Tokens, hooks: Sequence[Hook] = ()) -> torch.Tensor:
    """Final-position logits. Only that position is unembedded, since a full
    [batch, seq, 262k] logit tensor would dominate memory on Gemma."""
    out = bridge.run_with_hooks(
        tokens.ids, attention_mask=tokens.mask, logits_to_keep=1, fwd_hooks=list(hooks)
    )
    return out[:, -1].float()


def batches(seq: Sequence, size: int) -> Iterator[Sequence]:
    for i in range(0, len(seq), size):
        yield seq[i : i + size]


class LMScorer:
    """Reads the answer from next-token logits; optional hooks apply an intervention."""

    def __init__(self, bridge, batch_size: int = 16, hooks: Callable[[Tokens], Sequence[Hook]] | None = None,
                 name: str = "lm"):
        self.bridge, self.batch_size, self.name = bridge, batch_size, name
        self.hooks = hooks or (lambda tokens: ())  # built per batch, so an edit can target labelled spans

    @torch.no_grad()
    def score(self, prompts: Sequence[Prompt]) -> np.ndarray:
        tok = self.bridge.tokenizer
        letters = letter_ids(tok)
        device = next(self.bridge.parameters()).device
        encoded = [encode(tok, p) for p in prompts]
        out = np.full((len(prompts), MAX_LETTERS), -np.inf)
        # Similar lengths together: less padding, same results.
        order = sorted(range(len(prompts)), key=lambda i: len(encoded[i][0]))
        for idx in batches(order, self.batch_size):
            tokens = collate(tok, [encoded[i] for i in idx]).to(device)
            logits = last_logits(self.bridge, tokens, self.hooks(tokens))
            values = logits[:, letters].cpu().numpy()
            for row, i in zip(values, idx, strict=True):
                k = len(prompts[i].options)
                out[i, :k] = row[:k]
        return out
