"""Optional pure-RLSD decay. SkyRL global_step is one-based, not a microbatch index."""
import time
from typing import Callable, Mapping

import torch

from .advantages import build_terminal_rlsd_advantages


def effective_lambda(cfg: Mapping, global_step: int, estimator: str) -> float:
    """Use the same stateless decision on the driver and every policy rank."""
    decay = cfg.get("lambda_decay_steps", 0)
    if type(decay) is not int or decay < 0:
        raise ValueError("lambda_decay_steps must be a non-negative integer")
    enabled = cfg.get("enabled", False)
    if decay and (
        not enabled or estimator != "grpo"
        or cfg.get("mode", "legacy") != "legacy" or cfg.get("hindsight_enabled", False)
    ):
        raise ValueError("lambda decay is restricted to pure RLSD with GRPO")
    if not enabled:
        return 0.0
    lam = float(cfg.get("lambda", 0.5))
    if not 0 <= lam <= 1:
        raise ValueError("lambda must be in [0, 1]")
    if not decay:
        return lam
    if type(global_step) is not int or global_step < 1:
        raise ValueError("global_step must be a positive one-based integer")
    return lam * max(1.0 - global_step / decay, 0.0)


def scheduled_credit(
    *, cfg: Mapping, global_step: int, estimator: str, teacher_forward: Callable[[], torch.Tensor],
    student_log_probs: torch.Tensor, advantages: torch.Tensor, loss_mask: torch.Tensor,
):
    """A zero coefficient must neither evaluate the teacher nor alter the actor's inputs."""
    lam = effective_lambda(cfg, global_step, estimator)
    metrics = {"effective_lambda": lam, "teacher_forward_active": 0.0, "teacher_forward_time": 0.0}
    if not lam:
        return advantages, metrics
    if loss_mask is None:
        raise ValueError("Terminal-RLSD requires SkyRL loss_mask")
    start = time.perf_counter()
    with torch.no_grad():
        teacher_log_probs = teacher_forward()
    metrics["teacher_forward_time"] = time.perf_counter() - start
    metrics["teacher_forward_active"] = 1.0
    result, stats = build_terminal_rlsd_advantages(
        teacher_log_probs=teacher_log_probs, student_log_probs=student_log_probs,
        advantages=advantages, loss_mask=loss_mask, lam=lam,
        clip_range=float(cfg.get("reweight_clip_range", 0.2)), mode=str(cfg.get("mode", "legacy")),
    )
    metrics.update(stats)
    return result, metrics
