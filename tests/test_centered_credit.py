"""CPU contract tests with benign, synthetic action scores."""
import pytest
import torch

from terminal_rlsd.advantages import build_terminal_rlsd_advantages


def run(delta, a, action, *, lam=.5, clip=.2, mode="centered"):
    student = torch.full_like(delta, -2.)
    return build_terminal_rlsd_advantages(
        student + delta, student, a, action, lam, clip, mode=mode
    )


def test_removes_common_teacher_bias_in_both_advantage_signs():
    delta = torch.full((2, 3), -.25)
    a = torch.tensor([[1., 1., 1.], [-1., -1., -1.]])
    mask = torch.ones_like(a)
    before, _ = run(delta, a, mask, mode="legacy")
    assert before[0].mean() < 1 and before[1].mean() < -1
    after, stats = run(delta, a, mask)
    assert torch.equal(after, a)
    assert stats["changed_nonzero_action_fraction"] == 0


def test_heterogeneous_gaps_redistribute_under_constant_offset_without_new_pass():
    delta = torch.tensor([[-.1, 0., .1, 3.], [-.1, 0., .1, -4.]], requires_grad=True)
    a = torch.tensor([[2., 2., 2., 9.], [-2., -2., -2., 8.]])
    m = torch.tensor([[1, 1, 1, 0], [1, 1, 1, 0]], dtype=torch.bool)
    out, stats = run(delta, a, m)
    shifted, _ = run(delta - .4, a, m)
    torch.testing.assert_close(out, shifted)
    torch.testing.assert_close((out*m).sum(-1), (a*m).sum(-1))
    assert torch.equal(out[~m], a[~m])
    assert not out.requires_grad
    assert torch.all(out[:, 2] > out[:, 0])
    assert stats["changed_nonzero_action_fraction"] > 0


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float64])
def test_random_mixed_rows_with_asymmetric_masks(dtype):
    gen = torch.Generator().manual_seed(410)
    delta = torch.randn(12, 137, generator=gen).mul(8).to(dtype)
    mask = torch.rand(12, 137, generator=gen) > .6
    a = torch.randn(12, 1, generator=gen).expand_as(delta).to(dtype)
    out, _ = run(delta, a, mask, lam=.7, clip=.25)
    tol = .006 if dtype == torch.bfloat16 else 1e-6
    assert torch.equal(out[~mask], a[~mask])
    assert torch.equal(out.sign(), a.sign())
    assert (out[mask].double()/a[mask].double() - 1).abs().max() <= .175 + tol
    diff = ((out.double() - a.double()) * mask).sum(-1) / mask.sum(-1)
    assert diff.abs().max() < tol


def test_invalid_active_rows_fall_back_clean_rows_continue_and_masked_nans_ignored():
    delta = torch.tensor([[float("nan"), .4, .1], [-.1, .1, float("nan")],
                          [.1, .3, .2], [.1, .3, .2], [.1, .3, .2]])
    a = torch.tensor([[1., 1., 1.], [2., 2., 5.], [0., 0., 0.],
                      [2., 2., 2.], [1., 2., 3.]])
    mask = torch.tensor([[1, 1, 1], [1, 1, 0], [1, 1, 1], [0, 0, 0], [1, 1, 1]])
    out, stats = run(delta, a, mask)
    assert torch.equal(out[[0, 2, 3, 4]], a[[0, 2, 3, 4]])
    assert not torch.equal(out[1], a[1])
    assert stats["invalid_trajectory_fraction"] == pytest.approx(.2)
    assert stats["nonuniform_advantage_trajectory_fraction"] == pytest.approx(.2)


def test_zero_strength_one_action_and_extreme_scores():
    delta = torch.tensor([[-1000., 900., 0.], [0., 1., -2.]])
    a = torch.ones_like(delta)
    mask = torch.tensor([[1, 1, 1], [1, 0, 0]])
    out, _ = run(delta, a, mask)
    assert torch.isfinite(out).all()
    assert torch.equal(out[1], a[1])
    for kw in ({"lam": 0}, {"clip": 0}):
        assert torch.equal(run(delta, a, mask, **kw)[0], a)
