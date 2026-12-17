"""CPU sign regression using patched SkyRL's real batch, GRPO and PPO operators.

Synthetic critic scores and sampled token log-probabilities; no model loading,
environment execution, Ray cluster or policy update.
"""
import json
from types import SimpleNamespace

import torch
from omegaconf import OmegaConf
from skyrl_train.trainer import RayPPOTrainer
from skyrl_train.workers.worker import PolicyLoss

from terminal_rlsd.advantages import build_terminal_rlsd_advantages
from terminal_rlsd.hindsight import apply_turn_credit, hindsight_multipliers


class Tokenizer:
    pad_token_id = 0

    def apply_chat_template(self, prompt, **kwargs):
        return [ord(c) for c in prompt[-1]["content"]]

    def decode(self, ids, **kwargs):
        return " ".join(map(str, ids))


def critic(payload):
    # Both trajectories have a helpful first turn, then a harmful second turn.
    return json.dumps([
        dict(turn_index=i, credit_score=v, uncertainty=.1)
        for i, v in enumerate([1., -1.])
    ])


def main():
    cfg = OmegaConf.create(dict(
        generator=dict(n_samples_per_prompt=2),
        trainer=dict(terminal_rlsd=dict(context="matched"),
                     algorithm=dict(advantage_estimator="grpo", gamma=1., lambd=1.)),
    ))
    trainer = SimpleNamespace(cfg=cfg, tokenizer=Tokenizer(), all_metrics={})
    output = dict(response_ids=[[1, 2, 9, 3, 8], [4, 9, 5]],
                  prompt_token_ids=[[101], [101]], loss_masks=[[1, 1, 0, 1, 0], [1, 0, 1]],
                  stop_reasons=["stop", "stop"], terminal_turn_counts=[2, 2], rewards=[1., 0.])
    uids = ["g", "g"]
    weights, _ = hindsight_multipliers(output, uids, trainer.tokenizer, critic)
    out = RayPPOTrainer.postprocess_generator_output(trainer, output, uids)
    batch = RayPPOTrainer.convert_to_training_input(
        trainer, out, uids,
        teacher_prompts=[[dict(role="user", content="e")]] * 2,
        oracle_guidelines=["abcd", "f"],
    )
    n = batch.metadata["response_length"]
    assert torch.equal(batch["sequences"][:, -n:], batch["teacher_sequences"][:, -n:])
    batch["values"] = None
    batch = RayPPOTrainer.compute_advantages_and_returns(trainer, batch)
    for signed in (False, True):
        mask = batch["loss_mask"]
        turn = apply_turn_credit(batch["advantages"], mask, weights, sign_aware=signed)
        # Same teacher delta on all actions. It cannot explain credit ordering.
        lp = torch.full_like(turn, -2., requires_grad=True)
        final, _ = build_terminal_rlsd_advantages(lp + 1., lp, turn, mask, .5, .2)
        loss, clip = PolicyLoss()(lp, lp.detach(), final, loss_mask=mask)
        loss.backward()
        assert clip == 0
        torch.testing.assert_close(lp.grad, -final * mask / mask.sum())
        helpful, harmful = lp.grad[1, [0, 2]].tolist()
        assert 0 < (helpful if signed else harmful) < (harmful if signed else helpful)
        print(f"signed={signed}: failure gradient helpful={helpful:.8f}, harmful={harmful:.8f}")


if __name__ == "__main__":
    main()
