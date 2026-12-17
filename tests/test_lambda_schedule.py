from types import SimpleNamespace

import pytest
import torch

import reproduce
from terminal_rlsd.advantages import build_terminal_rlsd_advantages
from terminal_rlsd.schedule import effective_lambda, scheduled_credit


def config(**changes):
    return {"enabled": True, "lambda": 0.5, "lambda_decay_steps": 20, **changes}


def test_one_based_global_step_including_first_and_resumed_batch():
    def at(step):
        return effective_lambda(config(), step, "grpo")

    assert [at(g) for g in [1, 10, 19, 20, 21]] == pytest.approx([.475, .25, .025, 0, 0])
    # The trainer restores completed global_step then increments before training.
    # All microbatches on all ranks should see the same coefficient.
    saved = 10
    full = [at(g) for g in range(1, 23)]
    resumed = [at(g) for g in range(saved + 1, 23)]
    assert resumed == full[saved:]
    assert [at(saved + 1) for _ in range(4)] == pytest.approx([.225] * 4)
    assert effective_lambda(config(lambda_decay_steps=50), 25, "grpo") == .25
    assert effective_lambda({"enabled": True}, 500, "grpo") == .5


def test_invalid_schedule_or_combination_fails_before_training():
    for d in (-1, 1.25, True, "20"):
        with pytest.raises(ValueError):
            effective_lambda(config(lambda_decay_steps=d), 1, "grpo")
    for step in (0, -1, 1.5, True):
        with pytest.raises(ValueError):
            effective_lambda(config(), step, "grpo")
    for cfg in (config(enabled=False), config(mode="centered"), config(hindsight_enabled=True)):
        with pytest.raises(ValueError, match="pure RLSD"):
            effective_lambda(cfg, 20, "grpo")
    with pytest.raises(ValueError, match="pure RLSD"):
        effective_lambda(config(), 1, "gae")
    for condition, decay in [("baseline", 20), ("hindsight-rlsd", 20),
                             ("rlsd-centered", 20), ("hindsight", 20), ("rlsd", -1)]:
        with pytest.raises(ValueError, match="--lambda-decay-steps"):
            reproduce.plan(SimpleNamespace(condition=condition, lambda_decay_steps=decay))


def test_expired_and_zero_lambda_are_identity_without_teacher():
    adv = torch.tensor([[2., 2., 9.]])
    for cfg, step in ((config(), 20), (config(), 45), ({"enabled": True, "lambda": 0.}, 1)):
        result, metrics = scheduled_credit(
            cfg=cfg, global_step=step, estimator="grpo",
            teacher_forward=lambda: pytest.fail("teacher should be bypassed"),
            student_log_probs=torch.zeros_like(adv), advantages=adv, loss_mask=torch.tensor([[1, 1, 0]]),
        )
        assert result is adv
        assert metrics["teacher_forward_active"] == metrics["teacher_forward_time"] == 0
        assert metrics["effective_lambda"] == 0


def test_active_teacher_no_grad_and_fixed_path_numerical_parity():
    mask = torch.tensor([[1, 1, 0], [1, 1, 0]])
    adv = torch.tensor([[1., 1., 9.], [-1., -1., 7.]])
    student = torch.full_like(adv, -3., requires_grad=True)
    teacher = torch.tensor([[-1., -5., -9.]] * 2)
    calls = []

    def forward():
        assert not torch.is_grad_enabled()
        calls.append(1)
        return teacher

    for cfg, expected in [(config(), .25), (config(lambda_decay_steps=0), .5),
                          (config(lambda_decay_steps=0, mode="centered"), .5)]:
        result, metrics = scheduled_credit(
            cfg=cfg, global_step=10, estimator="grpo", teacher_forward=forward,
            student_log_probs=student, advantages=adv, loss_mask=mask,
        )
        reference, _ = build_terminal_rlsd_advantages(
            teacher, student, adv, mask, expected, .2, mode=cfg.get("mode", "legacy")
        )
        assert torch.equal(result, reference)
        assert metrics["effective_lambda"] == expected
        assert metrics["teacher_forward_active"] == 1.
        assert not result.requires_grad
    assert len(calls) == 3
