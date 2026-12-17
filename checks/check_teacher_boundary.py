import asyncio
import copy
from types import SimpleNamespace
from unittest.mock import AsyncMock
from skyrl_train.trainer import RayPPOTrainer

async def main():
    response = {"rollout_metrics": None, "response_ids": [[5], [6], [7]]}
    runner = SimpleNamespace(generator=SimpleNamespace(generate=AsyncMock(return_value=response)))
    p = {"prompts": [[{"role": "user", "content": "toy inventory"}]] * 3,
         "env_extras": [{"oracle_guideline": "toy-A", "task_id": "A"},
                        {"extra_info": {"oracle_guideline": "toy-B", "tag": 2}},
                        {"oracle_guideline": "toy-C", "extra_info": {"oracle_guideline": "toy-C", "tag": 3}}]}
    before = copy.deepcopy(p)
    assert await RayPPOTrainer.generate(runner, p) is response
    sent = runner.generator.generate.await_args.args[0]
    assert sent == {"prompts": p["prompts"], "env_extras": [
        {"task_id": "A"}, {"extra_info": {"tag": 2}}, {"extra_info": {"tag": 3}}]}
    assert p == before
    p["env_extras"][2]["extra_info"]["oracle_guideline"] = "toy-D"
    try:
        await RayPPOTrainer.generate(runner, p)
    except ValueError as e:
        assert "conflicting" in str(e) and runner.generator.generate.await_count == 1
    else:
        raise AssertionError("conflicting guidance reached generator")
    print("Actual patched generate: top/nested/matched duplicates stripped; conflict rejected before rollout; upstream input unchanged.")

asyncio.run(main())
