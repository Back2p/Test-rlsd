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
| `hindsight-rlsd` | GRPO + 逐轮 Hindsight + token RLSD，保持历史公式 |
| `hindsight-rlsd-signed` | 实验组：仅修正负优势上的轮级加权方向，token RLSD 不变 |

先完成 [复现手册](REPRODUCE.md) 的 pin、模型与数据准备。用相同的任务、种子、模型与预算生成计划，在 Bash 中延续该手册的 `args`：

```bash
CRITIC=/absolute/path/to/approved-local-chat-checkpoint
for arm in baseline hindsight hindsight-rlsd; do
  python scripts/reproduce.py run "${args[@]}" --condition "$arm" --critic-model "$CRITIC"
done
```

默认只打印计划。模型为本地有 chat template 的 safetensors 检查点；critic 仅在它启用的条件中加载。公开包使用独立 CPU 推理的可移植 critic，不复用内部试验的 GPU 调度或结构化解码环境。模型需能稳定输出严格 JSON。默认输入上限 4096、生成上限 768，用 `--critic-max-input`、`--critic-max-output` 显式控制；超长输入不截去重要证据后继续评分，而是对该轨迹回退。不要把更换 critic、提示模板、数据或预算后的结果混作历史复现。

Linux canary 先核对 `hindsight/valid_trajectory_fraction`、`hindsight/modified_token_count` 和 `hindsight/fallback_trajectories`；联合版还需要看到 teacher 的非平凡权重。优先比较 **联合版 − Hindsight-only**，否则不能知道改进来自第二层还是第三层。留出评测只给学生公开任务；同 seed/task 配对成功率与成本。若该组奖励全同且 `A_episode=0`，两级加权不会产生新增学习信号。

## 新消融：负优势时，别把有帮助的动作罚得更重

假设轮分越高表示越有帮助。取同一条失败轨迹，`A_episode = -1`，忽略最后的 token 重加权：

| 本轮相对评分 | 原版 `A*(1+0.5*z)` | 实验版 `A+0.5*abs(A)*z` |
|---|---:|---:|
| 有帮助，`z=+1` | −1.5 | −0.5 |
| 有害，`z=-1` | −0.5 | −1.5 |

修正依据是 **GRPO 优势的正负**，不是直接看终局奖励。正优势时与原版相同，负优势时反转加权方向，零优势保持零。两版共用同组有效轮归一化、边界校验、回退和动作掩码。没有加入置信度加权，也不保证轨迹总权重守恒。它只减轻误罚，不能把失败轨迹里的正确步骤变成正奖励，也不保证叠加不同的 token 信号后维持轮间排序。旧的纯 RLSD 未使用 Hindsight，不能用这个问题解释其历史表现。

从本版本重新在干净的 SkyRL 副本上执行 `prepare`，再沿用上面的 `args` 和 `CRITIC`，保持数据、模型、种子及预算相同：

```bash
for arm in hindsight-rlsd hindsight-rlsd-signed; do
  python scripts/reproduce.py run "${args[@]}" --condition "$arm" --critic-model "$CRITIC"
done
```

这两个条件的差异用于检验方向修正。两者都指定 `--lam 0` 可排除 token 重加权的数学影响，**仍会构建教师输入并计算教师前向**，不是无教师成本的实验。另设独立输出目录，避免复用同名实验路径。要判断是否优于 GRPO，还必须和 `baseline` 做同任务、同种子的留出比较。

### 可选：直接检查 SkyRL 的策略损失梯度

在已安装固定 SkyRL 的 Python 依赖且已打补丁时，从本仓库根目录执行。CPU 即可，无需 GPU、模型权重、真实轨迹或环境容器。

```bash
PYTHONPATH="$PWD/src:$SKYRL/skyrl-train:$SKYRL/skyrl-gym" python checks/check_signed_skyrl.py
```

该检查用合成的两条不等长轨迹、模拟的轮分和相同的教师对数概率差 `Δ=1`，调用真实的 SkyRL 奖励转换、批次构造、GRPO 优势和策略损失。失败行的两个动作对数概率梯度（有帮助、有害）从 `(0.19091849, 0.06363957)` 变为 `(0.06363957, 0.19091849)`。梯度下降时，正梯度越大，直接压低该对数概率的信号越强。观察和填充位置梯度为零。这只验证信号方向，未跑真实 critic 或 GPU 训练，不能推断成功率提升。
