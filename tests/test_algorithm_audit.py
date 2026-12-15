from copy import deepcopy

import pytest
import torch

from audit_credit import analyze
from terminal_rlsd.alignment import build_teacher_batch, split_oracle_sidecar
from terminal_rlsd.advantages import build_terminal_rlsd_advantages


class RoleTokenizer:
    pad_token_id = 0

    def apply_chat_template(self, messages, tokenize, add_generation_prompt):
        assert tokenize and not add_generation_prompt
        ids = []
        for m in messages:
            ids += [11 if m["role"] == "user" else 10, *map(ord, m["content"]), 12]
        return ids


def test_matched_template_preserves_roles_and_suffix_with_mixed_lengths():
    t = RoleTokenizer()
    prompts = [[{"role": "user", "content": x}] for x in ("write two rows", "add column")]
    anchors = [t.apply_chat_template(p, True, False) for p in prompts]
    saved = deepcopy(prompts)
    replies = [[31, 32, 33, 34], [70, 71]]
    for i, (a, b) in enumerate(zip(
        build_teacher_batch(t, prompts, replies, ["guide A", "guide B"], anchor_prompt_ids=anchors).target_slices,
        build_teacher_batch(t, prompts, replies, ["guide A", "guide B"], anchor_prompt_ids=anchors).input_ids,
    )):
        assert b[a[0]:a[1]].tolist() == replies[i]
        assert b[:a[0]].tolist().count(11) == 1
    legacy = build_teacher_batch(t, prompts, replies, ["guide A", "guide B"])
    assert legacy.input_ids[0].tolist().count(11) == 2
    assert saved == prompts
    with pytest.raises(ValueError, match="differs from rollout"):
        build_teacher_batch(t, prompts, replies, ["guide A", "guide B"], anchor_prompt_ids=[anchors[0], [9]])


def test_guidelines_not_in_rollout_payload():
    item = {"oracle_guideline": "private", "extra_info": {"oracle_guideline": "private", "task": "benign"}}
    public, teacher = split_oracle_sidecar([item])
    assert teacher == ["private"]
    assert public == [{"extra_info": {"task": "benign"}}]
    assert item["extra_info"]["oracle_guideline"] == "private"
    with pytest.raises(ValueError, match="conflicting"):
        split_oracle_sidecar([dict(item, oracle_guideline="different")])


def test_centering_can_still_reward_the_wrong_relative_token():
    a = torch.ones(1, 2)
    # First token was verifier-relevant. A style token ranks higher with oracle.
    out, _ = build_terminal_rlsd_advantages(
        torch.tensor([[-2.4, -1.6]]), torch.tensor([[-2., -2.]]), a, a,
        .5, .2, mode="centered",
    )
    assert out.sum() == pytest.approx(2.)
    assert out[0, 0] < out[0, 1]


def records():
    def row(task, oracle, placebo):
        return dict(task_id=task, state_id="one", oracle_context_tokens=20, placebo_context_tokens=20,
                    target_ids={"preferred":[23, 24], "alternative":[17]},
                    student={"preferred":[-2., -2.], "alternative":[-2.]},
                    oracle={"preferred":[oracle, oracle], "alternative":[-2.]},
                    placebo={"preferred":[placebo, placebo], "alternative":[-2.]})
    return [row("t1", -1., -3.), row("t2", -3., -3.)]


def test_credit_audit_checks_oracle_against_placebo_not_just_nonzero_weights():
    rows = records()
    out = analyze(rows, resamples=100)
    assert out["student_ranking"] == .5
    assert out["oracle_minus_placebo_lift_ranking"] == .5
    assert out["task_cluster_bootstrap_95_interval"] == [0., 1.]
    with pytest.raises(ValueError, match="duplicate"):
        analyze([rows[0], rows[0]])
    with pytest.raises(ValueError, match="budgets"):
        analyze([dict(rows[0], placebo_context_tokens=19)])
