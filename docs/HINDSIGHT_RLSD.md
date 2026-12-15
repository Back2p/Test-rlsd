# GRPO + Hindsight + RLSD 联合版

这不是 Centered RLSD。联合版按 **整条轨迹 → 交互轮次 → 动作 token** 三层分配训练信号。

1. **GRPO** 从同一任务的多条 rollout 的 verifier 奖励得到轨迹优势 `A_episode`。
2. **Hindsight（事后逐轮信用分配）**：轨迹完成后，冻结的 critic 才看到公开问题、按序动作与观测以及终局奖励。每轮给一个 `credit_score∈[-1,1]`。仅用同一 GRPO prompt 组**有效轨迹的轮分数**计算均值/总体标准差，`z=clip((score−mean)/(std+1e−6),−1,1)`；`A_turn=A_episode*(1+0.5*z)`。不做逐轨迹中心化。置信度仅校验格式，不混入公式。
3. **RLSD**：用同一策略的教师分支在额外参考提示下评分，`Δ=log p_teacher−log p_student`。实际传给 actor loss 的动作优势为 `A_turn * (0.5 + 0.5 * clip(exp(sign(A_turn)*Δ),0.8,1.2))`。`sign(A_turn)` 来自上一层，本版不叠加 Centered，也不更改奖励和 PPO loss。默认系数与原联合试验一致；修改 `--lam` 或 `--clip` 就是新消融。

critic 对应一轮一个 JSON 对象：`{"turn_index":0,"credit_score":0.7,"uncertainty":0.2}`。训练器同时核对 actor mask 的连续动作段与实际环境 step 数；长度截断、边界不一致或 critic 格式错的行回退到 `A_episode`，联合实验仍可做原式 token 重加权。如果整个 batch 没有有效 critic 输出，停止在 optimizer 更新之前。异常模型加载与运行错误显式报出。critic 不执行工具，不发往第三方，输出和参考提示都不进入学生 rollout 或部署评测。

## 入口和对照

| 条件 | 变更 |
|---|---|
| `baseline` | GRPO |
| `rlsd` | GRPO + token RLSD |
| `rlsd-centered` | GRPO + 轨迹内 Centered RLSD |
| `hindsight` | GRPO + 逐轮 Hindsight |
| `hindsight-rlsd` | GRPO + 逐轮 Hindsight + token RLSD |

先完成 [复现手册](REPRODUCE.md) 的 pin、模型与数据准备。用相同的任务、种子、模型与预算生成计划，在 Bash 中延续该手册的 `args`：

```bash
CRITIC=/absolute/path/to/approved-local-chat-checkpoint
for arm in baseline hindsight hindsight-rlsd; do
  python scripts/reproduce.py run "${args[@]}" --condition "$arm" --critic-model "$CRITIC"
done
```

默认只打印计划。模型为本地有 chat template 的 safetensors 检查点；critic 仅在它启用的条件中加载。公开包使用独立 CPU 推理的可移植 critic，不复用内部试验的 GPU 调度或结构化解码环境。模型需能稳定输出严格 JSON。默认输入上限 4096、生成上限 768，用 `--critic-max-input`、`--critic-max-output` 显式控制；超长输入不截去重要证据后继续评分，而是对该轨迹回退。不要把更换 critic、提示模板、数据或预算后的结果混作历史复现。

Linux canary 先核对 `hindsight/valid_trajectory_fraction`、`hindsight/modified_token_count` 和 `hindsight/fallback_trajectories`；联合版还需要看到 teacher 的非平凡权重。优先比较 **联合版 − Hindsight-only**，否则不能知道改进来自第二层还是第三层。留出评测只给学生公开任务；同 seed/task 配对成功率与成本。若该组奖励全同且 `A_episode=0`，两级加权不会产生新增学习信号。

**验证状态**：21 项 CPU 测试、实际应用补丁、五组配置 Hydra 合成和上游校验通过。数值测试用合成 critic 输出验证两级公式与回退。未在此公开仓库环境实跑 critic 权重或 GPU 训练，不承诺提升。
