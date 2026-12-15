"""Teacher-only context construction with exact response-suffix alignment."""

from copy import deepcopy
from dataclasses import dataclass
from typing import Any, Dict, List, Sequence, Tuple

import torch


ORACLE_GUIDELINE_PREFIX = "Privileged terminal solution guideline:\n"


@dataclass(frozen=True)
class TeacherSequence:
    """One teacher input and the exact target suffix it must score."""

    input_ids: List[int]
    target_response_ids: List[int]
    target_start: int
    target_end: int


@dataclass(frozen=True)
class TeacherBatch:
    """Left-padded teacher inputs plus absolute target slices in that batch."""

    input_ids: torch.LongTensor
    attention_mask: torch.LongTensor
    target_response_ids: List[List[int]]
    target_slices: List[Tuple[int, int]]


def _as_token_list(token_ids: Any) -> List[int]:
    if isinstance(token_ids, torch.Tensor):
        token_ids = token_ids.detach().cpu().tolist()
    if not isinstance(token_ids, (list, tuple)):
        raise TypeError(f"tokenizer chat template must return a token list, got {type(token_ids)}")
    return [int(token_id) for token_id in token_ids]


def split_oracle_sidecar(env_extras):
    """Extract private guidance without forwarding it to the rollout runtime."""
    public, guidance = [], []
    for item in env_extras:
        cleaned = dict(item)
        top = cleaned.pop("oracle_guideline", None)
        if cleaned.get("extra_info") is not None:
            nested = dict(cleaned["extra_info"])
            indirect = nested.pop("oracle_guideline", None)
            cleaned["extra_info"] = nested
        else:
            indirect = None
        if top is not None and indirect is not None and top != indirect:
            raise ValueError("conflicting top-level and nested oracle guidance")
        guidance.append(top if top is not None else indirect)
        public.append(cleaned)
    return public, guidance


def build_teacher_sequence(
    tokenizer: Any,
    prompt: Sequence[Dict[str, Any]],
    response_ids: Sequence[int],
    oracle_guideline: str,
    *,
    anchor_prompt_ids: Sequence[int] | None = None,
) -> TeacherSequence:
    """Add privileged context to a copy of the prompt and reuse response ids.

    The guideline is appended as a teacher-only user message.  The sampled
    student response is never decoded/re-tokenized: its token ids are copied
    verbatim as the teacher target suffix.  This avoids silent drift at
    multi-turn chat-template boundaries.
    """
    if not isinstance(oracle_guideline, str) or not oracle_guideline.strip():
        raise ValueError("oracle_guideline must be a non-empty string when Terminal-RLSD is enabled")
    if not isinstance(prompt, (list, tuple)) or not prompt:
        raise ValueError("prompt must be a non-empty chat-message sequence")

    teacher_prompt = deepcopy(list(prompt))
    if anchor_prompt_ids is None:
        # Historical port: preserve it for reproduction.
        teacher_prompt.append(
            {"role": "user", "content": ORACLE_GUIDELINE_PREFIX + oracle_guideline.strip()}
        )
    else:
        if teacher_prompt[-1]["role"] != "user":
            raise ValueError("matched teacher context requires the last prompt message to be user")
        original_ids = _as_token_list(tokenizer.apply_chat_template(
            prompt, tokenize=True, add_generation_prompt=False
        ))
        if original_ids != list(anchor_prompt_ids):
            raise ValueError("rendered public prompt differs from rollout prefix; stop before teacher scoring")
        teacher_prompt[-1]["content"] += "\n\n" + ORACLE_GUIDELINE_PREFIX + oracle_guideline.strip()
    prefix_ids = _as_token_list(
        tokenizer.apply_chat_template(
            teacher_prompt,
            tokenize=True,
            add_generation_prompt=False,
        )
    )
    response = [int(token_id) for token_id in response_ids]
    if not response:
        raise ValueError("response_ids must contain at least one target token")
    full_ids = prefix_ids + response
    return TeacherSequence(
        input_ids=full_ids,
        target_response_ids=response,
        target_start=len(prefix_ids),
        target_end=len(full_ids),
    )


def build_teacher_batch(
    tokenizer: Any,
    prompts: Sequence[Sequence[Dict[str, Any]]],
    responses: Sequence[Sequence[int]],
    oracle_guidelines: Sequence[str],
    *,
    anchor_prompt_ids: Sequence[Sequence[int]] | None = None,
) -> TeacherBatch:
    """Build left-padded teacher inputs while right-aligning target suffixes."""
    if not (len(prompts) == len(responses) == len(oracle_guidelines)):
        raise ValueError("prompts, responses, and oracle_guidelines must have equal length")
    if not prompts:
        raise ValueError("teacher batch cannot be empty")
    pad_token_id = getattr(tokenizer, "pad_token_id", None)
    if pad_token_id is None:
        raise ValueError("tokenizer.pad_token_id is required for teacher batch padding")

    if anchor_prompt_ids is not None and len(anchor_prompt_ids) != len(prompts):
        raise ValueError("rollout prompt count does not match teacher batch")
    items = [
        build_teacher_sequence(
            tokenizer, prompt, response, guideline,
            anchor_prompt_ids=None if anchor_prompt_ids is None else anchor_prompt_ids[i],
        )
        for i, (prompt, response, guideline) in enumerate(zip(prompts, responses, oracle_guidelines))
    ]
    # SkyRL passes one scalar ``num_actions`` (the batch maximum) to Actor.
    # Therefore each teacher sequence needs the same right-aligned response
    # layout as the student batch: raw response ids followed by masked pads.
    max_response_len = max(len(item.target_response_ids) for item in items)
    max_len = max(len(item.input_ids) + (max_response_len - len(item.target_response_ids)) for item in items)
    padded_inputs: List[List[int]] = []
    attention_masks: List[List[int]] = []
    target_slices: List[Tuple[int, int]] = []
    target_response_ids: List[List[int]] = []
    for item in items:
        response_pad = max_response_len - len(item.target_response_ids)
        unpadded_ids = item.input_ids
        padded_item_ids = unpadded_ids + [int(pad_token_id)] * response_pad
        left_pad = max_len - len(padded_item_ids)
        padded_inputs.append([int(pad_token_id)] * left_pad + padded_item_ids)
        attention_masks.append(
            [0] * left_pad
            + [1] * item.target_start
            + [1] * len(item.target_response_ids)
            + [0] * response_pad
        )
        target_slices.append((left_pad + item.target_start, left_pad + item.target_end))
        target_response_ids.append(list(item.target_response_ids))

    return TeacherBatch(
        input_ids=torch.tensor(padded_inputs, dtype=torch.long),
        attention_mask=torch.tensor(attention_masks, dtype=torch.long),
        target_response_ids=target_response_ids,
        target_slices=target_slices,
    )
