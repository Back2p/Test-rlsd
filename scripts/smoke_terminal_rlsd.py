#!/usr/bin/env python3
"""CPU-only Terminal-RLSD smoke for alignment, mask, and flag semantics."""

import json
import sys
from pathlib import Path

import torch


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from terminal_rlsd import build_teacher_batch, build_terminal_rlsd_advantages  # noqa: E402


class SmokeTokenizer:
    pad_token_id = 0

    def apply_chat_template(self, messages, tokenize, add_generation_prompt):
        return [len(messages), sum(len(message["content"]) for message in messages)]


def main() -> None:
    prompts = [
        [{"role": "system", "content": "S"}, {"role": "user", "content": "Q1"}],
        [{"role": "system", "content": "S"}, {"role": "user", "content": "Q2"}],
    ]
    responses = [[11, 12, 13, 14, 15], [21, 22, 23]]
    teacher_batch = build_teacher_batch(
        SmokeTokenizer(), prompts, responses, ["fix and verify port", "restart and verify service"]
    )
    for row, (start, end) in enumerate(teacher_batch.target_slices):
        assert teacher_batch.input_ids[row, start:end].tolist() == responses[row]

    loss_mask = torch.tensor([[1, 1, 0, 0, 1], [1, 0, 1, 0, 0]], dtype=torch.float)
    student_log_probs = torch.zeros(2, 5)
    teacher_log_probs = torch.tensor([[0.4, -0.3, 9.0, 9.0, 0.2], [0.5, 9.0, -0.4, 9.0, 9.0]])
    advantages = torch.tensor([[1.0] * 5, [-1.0] * 5])

    disabled, _ = build_terminal_rlsd_advantages(
        teacher_log_probs, student_log_probs, advantages, loss_mask, lam=0.0, clip_range=0.2
    )
    enabled, metrics = build_terminal_rlsd_advantages(
        teacher_log_probs, student_log_probs, advantages, loss_mask, lam=0.5, clip_range=0.2
    )
    assert torch.equal(disabled, advantages)
    assert torch.equal(enabled[loss_mask == 0], advantages[loss_mask == 0])
    assert torch.isfinite(enabled).all()
    print(
        json.dumps(
            {
                "status": "ok",
                "teacher_shape": list(teacher_batch.input_ids.shape),
                "target_alignment": True,
                "flag_off_baseline_equivalent": True,
                "observation_credit_unchanged": True,
                "diagnostics": metrics,
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
