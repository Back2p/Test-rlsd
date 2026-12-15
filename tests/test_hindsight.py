import json

import pytest
import torch

from terminal_rlsd.advantages import build_terminal_rlsd_advantages
from terminal_rlsd.hindsight import action_spans, apply_turn_credit, hindsight_multipliers, parse_scores


class Tokenizer:
    def decode(self, ids, skip_special_tokens=True):
        return " ".join(map(str, ids))


def raw(*values):
    return json.dumps([{"turn_index": i, "credit_score": v, "uncertainty": .1} for i, v in enumerate(values)])


def rollouts():
    return dict(response_ids=[[1, 2, 7, 3, 8], [4, 9, 5], [6, 7, 8]],
                loss_masks=[[1, 1, 0, 1, 0], [1, 0, 1], [1, 0, 1]],
                rewards=[1., 0., 0.], stop_reasons=["stop", "stop", "stop"],
                terminal_turn_counts=[2, 2, 2], prompt_token_ids=[[101], [101], [102]])


def test_normalizes_across_grpo_siblings_not_within_each_trajectory():
    responses = iter([raw(1, 1), raw(-1, -1), raw(0, 0)])
    seen = []
    def critic(x):
        seen.append(x)
        return next(responses)
    weights, stats = hindsight_multipliers(rollouts(), ["g", "g", "other"], Tokenizer(), critic)
    assert weights[0].tolist() == pytest.approx([1.5, 1.5, 1., 1.5, 1.])
    assert weights[1].tolist() == pytest.approx([.5, 1., .5, 1., 1.])
    assert torch.equal(weights[2], torch.ones(5))
    assert seen[0]["terminal_verifier_reward"] == 1.
    assert seen[0]["turns"][0] == {"turn_index": 0, "action": "1 2", "observation": "7"}
    assert stats["valid_trajectory_fraction"] == 1.


def test_bad_and_truncated_rows_fall_back_to_episode_without_polluting_group():
    d = rollouts()
    d["stop_reasons"][1] = "length"
    d["terminal_turn_counts"][2] = 3
    weights, stats = hindsight_multipliers(d, ["g"] * 3, Tokenizer(), lambda x: raw(0, 1))
    assert torch.equal(weights[1:], torch.ones(2, 5))
    assert stats["fallback_trajectories"] == 2
    assert stats["modified_token_count"] == 3
    weights, stats = hindsight_multipliers(d, ["g"] * 3, Tokenizer(), lambda x: "{}")
    assert torch.equal(weights, torch.ones_like(weights))
    assert stats["valid_trajectory_fraction"] == 0


def test_historical_two_stage_formula_sign_mask_and_zero_advantage():
    a = torch.tensor([[2., 2., 9.], [-2., -2., 8.], [0., 0., 7.]])
    mask = torch.tensor([[1, 1, 0]] * 3)
    turn = apply_turn_credit(a, mask, torch.tensor([[.5, 1.5, 1.]] * 3))
    teacher = torch.tensor([[1., 1., -99.]] * 3)
    out, _ = build_terminal_rlsd_advantages(teacher, torch.zeros_like(teacher), turn, mask, .5, .2)
    torch.testing.assert_close(out, torch.tensor([[1.1, 3.3, 9.], [-.9, -2.7, 8.], [0., 0., 7.]]))
    policy = torch.ones_like(out, requires_grad=True)
    (policy*out*mask).sum().backward()
    assert torch.equal(policy.grad[:, 2], torch.zeros(3))


def test_rejects_duplicate_nonfinite_string_and_bad_loss_mask():
    for bad in (raw(0, 1).replace('"turn_index": 1','"turn_index": 0'), raw(float("nan"), .5),
                raw(.1, .5).replace('0.5','"0.5"')):
        with pytest.raises(ValueError):
            parse_scores(bad, 2)
    with pytest.raises(ValueError):
        action_spans([0, 2, 1])
    with pytest.raises(ValueError, match="row-aligned"):
        hindsight_multipliers(rollouts(), ["too_few"], Tokenizer(), lambda row: raw(0, 1))
