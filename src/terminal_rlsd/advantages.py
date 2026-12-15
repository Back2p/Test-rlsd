"""Action-masked Terminal-RLSD credit reweighting.

This is the small mechanism ported from the official RLSD simple path.  The
teacher/student log-probability difference is detached and only changes the
magnitude of the existing GRPO advantage.  The reward and policy loss remain
owned by SkyRL.
"""

import math
from typing import Dict, Tuple

import torch


def _masked_mean(values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    mask = mask.to(dtype=values.dtype)
    return (values * mask).sum() / mask.sum().clamp_min(1.0)


def build_terminal_rlsd_advantages(
    teacher_log_probs: torch.Tensor,
    student_log_probs: torch.Tensor,
    advantages: torch.Tensor,
    loss_mask: torch.Tensor,
    lam: float,
    clip_range: float,
    mode: str = "legacy",
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Return GRPO advantages reweighted by privileged teacher evidence.

    Args:
        teacher_log_probs: Teacher log-probabilities for the exact sampled
            response suffix, shape ``[B, L]``.
        student_log_probs: Current-policy log-probabilities for that same
            suffix, shape ``[B, L]``.
        advantages: Sequence-level GRPO advantages broadcast to ``[B, L]``.
        loss_mask: SkyRL ``loss_mask``.  Only action-token positions are
            transformed; observation positions retain the baseline value but
            remain excluded by the existing actor loss.
        lam: Interpolation between baseline and clipped RLSD weighting.
        clip_range: Symmetric evidence-weight clip range around 1.

    The convention for masked positions is deliberately conservative:
    ``advantages_for_pg`` equals the input advantage there.  Because SkyRL's
    existing policy loss multiplies by ``loss_mask``, observations cannot
    acquire credit and the baseline path remains easy to inspect.
    """
    if mode == "centered":
        return _centered_advantages(
            teacher_log_probs, student_log_probs, advantages, loss_mask, lam, clip_range
        )
    if mode != "legacy":
        raise ValueError(f"unknown Terminal-RLSD mode: {mode}")
    if teacher_log_probs.shape != student_log_probs.shape:
        raise ValueError("teacher and student log-probabilities must have the same shape")
    if teacher_log_probs.shape != advantages.shape or advantages.shape != loss_mask.shape:
        raise ValueError("teacher, student, advantages, and loss_mask must share shape [B, L]")
    if not 0.0 <= lam <= 1.0:
        raise ValueError(f"lam must be in [0, 1], got {lam}")
    if clip_range < 0.0:
        raise ValueError(f"clip_range must be non-negative, got {clip_range}")

    action_mask = loss_mask.to(dtype=torch.bool)
    delta = teacher_log_probs.detach() - student_log_probs.detach()
    sign_adv = torch.sign(advantages.detach())
    weights = torch.exp(sign_adv * delta)
    # Preserve the official formula for finite values while preventing a
    # malformed model output from poisoning the rest of a diagnostic batch.
    weights = torch.nan_to_num(
        weights,
        nan=1.0,
        posinf=1.0 + clip_range,
        neginf=0.0,
    )
    clipped_weights = torch.clamp(weights, min=1.0 - clip_range, max=1.0 + clip_range)
    reweight = (1.0 - lam) + lam * clipped_weights

    transformed = advantages * reweight.detach()
    advantages_for_pg = torch.where(action_mask, transformed, advantages)

    action_mask_float = action_mask.to(dtype=delta.dtype)
    token_weight_delta = (clipped_weights - 1.0).abs()
    token_advantage_delta = (transformed - advantages).abs()
    non_action_mask = ~action_mask
    metrics = {
        "delta_mean": _masked_mean(delta.detach(), action_mask_float).item(),
        "delta_abs_mean": _masked_mean(delta.detach().abs(), action_mask_float).item(),
        "weight_mean": _masked_mean(weights.detach(), action_mask_float).item(),
        "clip_low_ratio": _masked_mean(
            (weights < (1.0 - clip_range)).to(dtype=delta.dtype), action_mask_float
        ).item(),
        "clip_high_ratio": _masked_mean(
            (weights > (1.0 + clip_range)).to(dtype=delta.dtype), action_mask_float
        ).item(),
        "reweighted_adv_mean": _masked_mean(advantages_for_pg.detach(), action_mask_float).item(),
        "reweighted_adv_abs_mean": _masked_mean(
            advantages_for_pg.detach().abs(), action_mask_float
        ).item(),
        "action_token_ratio": action_mask_float.mean().item(),
        "nontrivial_token_weight_fraction": _masked_mean(
            (token_weight_delta > 1e-6).to(dtype=delta.dtype), action_mask_float
        ).item(),
        "nontrivial_token_weight_variation": bool(
            torch.any((token_weight_delta > 1e-6) & action_mask).item()
        ),
        "nontrivial_token_advantage_variation": bool(
            torch.any((token_advantage_delta > 1e-6) & action_mask).item()
        ),
        "outside_action_advantages_unchanged": bool(
            torch.equal(advantages_for_pg[non_action_mask], advantages[non_action_mask])
        ),
    }
    return advantages_for_pg, metrics


@torch.no_grad()
def _centered_advantages(
    teacher: torch.Tensor,
    student: torch.Tensor,
    adv: torch.Tensor,
    mask: torch.Tensor,
    lam: float,
    clip: float,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Isolate within-trajectory credit for broadcast GRPO advantages.

    Return unchanged advantages for rows with invalid action scores or without
    meaningful within-row variation. Observation/padding scores are ignored.
    The invariant is over action-token advantages, not actual PPO gradients.
    """
    if adv.ndim != 2 or not (teacher.shape == student.shape == adv.shape == mask.shape):
        raise ValueError("centered RLSD inputs must share shape [B, L]")
    if not 0.0 <= lam <= 1.0 or not 0.0 <= clip < 1.0:
        raise ValueError("centered RLSD requires 0 <= lambda <= 1 and 0 <= clip < 1")
    if adv.numel() == 0:
        return adv.detach(), {}
    action = mask.bool()
    dtype = torch.float64 if any(t.dtype == torch.float64 for t in (teacher, student, adv)) else torch.float32
    delta = teacher.to(dtype) - student.to(dtype)
    a = adv.to(dtype)
    invalid = (action & ~(torch.isfinite(delta) & torch.isfinite(a))).any(-1, keepdim=True)
    active = action & ~invalid
    # SkyRL broadcasts one GRPO advantage per trajectory. Reject other
    # estimators rather than incorrectly promising mass preservation for them.
    hi = a.masked_fill(~active, -torch.inf).amax(-1, keepdim=True)
    lo = a.masked_fill(~active, torch.inf).amin(-1, keepdim=True)
    nonuniform = hi > lo
    active = active & ~nonuniform
    n = active.sum(-1, keepdim=True).clamp_min(1)
    safe = delta.masked_fill(~active, 0)
    row_delta = safe.sum(-1, keepdim=True) / n
    # Guard finite but pathological scores whose float32 sum overflowed.
    invalid = invalid | ~torch.isfinite(row_delta)
    active = active & ~invalid
    z = ((delta - row_delta) * a.sign()).masked_fill(~active, 0)
    # Clip in log space before exp to avoid exponential overflow.
    lower, upper = math.log1p(-clip), math.log1p(clip)
    w = z.clamp(min=lower, max=upper).expm1().masked_fill(~active, 0)
    # Clipping/exponentiation reintroduce row bias; subtract it once more.
    residual = (w - w.sum(-1, keepdim=True) / n).masked_fill(~active, 0)
    peak = residual.abs().amax(-1, keepdim=True)
    residual = residual * (clip / peak.clamp_min(max(clip, 1e-12)))
    # Finite-precision noise is not useful evidence (e.g. identical scores).
    residual = residual.masked_fill(peak <= 1e-7, 0)
    adjustment = lam * residual
    result = torch.where(active, (a * (1 + adjustment)).to(adv.dtype), adv)
    effective = (result.to(dtype) - a).masked_fill(~active, 0)
    row_drift = effective.sum(-1, keepdim=True).abs() / n
    # Stack once so diagnostics perform a single device-to-host transfer.
    stats = {
        "action_token_ratio": action.float().mean(),
        "invalid_trajectory_fraction": invalid.float().mean(),
        "nonuniform_advantage_trajectory_fraction": nonuniform.float().mean(),
        "raw_row_delta_abs_mean": row_delta.nan_to_num(nan=0., posinf=0., neginf=0.).abs().mean(),
        "changed_nonzero_action_fraction": _masked_mean(
            (effective.abs() > 1e-6).float(), action & torch.isfinite(a) & (a != 0)
        ),
        "effective_weight_abs_deviation": _masked_mean(adjustment.abs(), action),
        "max_abs_row_mean_advantage_drift": row_drift.max(),
    }
    values = torch.stack(list(stats.values())).tolist()
    return result, dict(zip(stats, values))
