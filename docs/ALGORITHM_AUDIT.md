# Terminal-RLSD 算法审计与复现交付（2026-12-15）

## 结论

**目前用 GRPO 做默认，Centered RLSD 只作候选，不建议项目方直接开长训。** 现有证据未建立旧算法有效；本包没有新的 GPU 成功率。教师的条件概率变化不是环境反事实收益，相关风险见 [Self-Distilled RLVR](https://arxiv.org/abs/2604.03128) 和 [Privileged Likelihood Is Not Automatically Value](https://arxiv.org/abs/2608.09263)。

| 问题 | 证据与处理 |
|---|---|
| 原版 teacher 相较 student 多了一条 user 消息；不能区分参考内容和对话结构的作用 | 新默认 `--teacher-context matched` 把提示附到原末尾 user 内容内，不增消息轮次；必须先验证公有 prompt 模板 token 与 rollout prefix 逐项相同，否则停止。三臂用同一接线。历史结构可以 `--teacher-context appended` 做独立对照。 |
| 教师字段旧版仍随 env extras 进入生成端 | 在 generator 边界剥离顶层与 extra_info 中的 oracle，不改变训练读取的原始记录；冲突则报错。已核对固定 Endless adapter 不读取此字段；**没有发现旧版实际泄漏进模型的证据**。 |
| 守恒不等于正确归因 | 单测里正优势轨迹的真实关键 token 权重降低，无关 token 权重上升，同时总量不变。原始诊断只证明了概率差和作用幅度，不能证明哪些命令改变了结果。 |
| Token 权重不是命令价值；正负方向被整条轨迹锁定 | 同一条失败轨迹里的正确准备步骤仍会被惩罚；成功轨迹里的无关步骤仍会被强化；同组奖励完全相等时 A=0，公式不提供任何更新。长命令还会占更多 token。不是调大 lambda 就能解决。 |
| Prefix 结构修复不等于纯因果对照 | 新旧模板都会改变文本、序列长度/位置；模型还可能学到格式或词法偏好。对照应在同一模板、同 token 长度下用不相关的良性提示，不可从两种模板的数值差直接归因。 |

本版不把 Centered 强行换成另一套未经验证的重加权。先判断教师是否有可验证的动作排序信号；有，再考虑基于明确动作边界的训练；没有就保留 GRPO。

## 低成本决策实验（先 scoring，后训练）

1. 在独立的良性开发任务上冻结成对状态：同一前缀、同一快照下，两个都合法但可互换的动作。控制后续策略与固定步数预算，用独立 verifier 复核哪一个成功、哪一个失败。两个动作结果相同或重放不稳定就不记为有标签的动作对，同时报告排除比例。候选、排除规则和采样覆盖先冻结，不从 RLSD 权重反选。无需发送项目现场的提示或日志。
2. 固定同一模型、温度和目标 action token IDs，分别记录 student、matched oracle、matched placebo 的 log-prob。两个教师条件用相同模板、相同**渲染后** prompt token 长度，安慰提示不透露答案。只评分 action token，排除观察、填充和角色包装。建议随机互换候选输入顺序，并检查同长度动作子集，避免长度归一化掩盖问题。
3. 执行 `python scripts/audit_credit.py paired_scores.jsonl`。脚本只读分数，不执行动作或加载模型。先在每个任务内平均，再让每个任务等权；同一任务的状态一起重采样，少于两个任务不报区间。脚本不能替代真实重放和标注。
4. 先冻结判据，再看分数。若教师排对率没有同时高于学生和等长安慰提示，或只在不同长度动作上占优，暂缓长训，排查长度与提示泄漏。样本少或同长子集为空时证据不足。通过筛查只意味着值得做训练对照。

### 避免把“少错一点”算成“做对了”

记 `m = mean(logp_preferred) - mean(logp_alternative)`；正数表示排对，绝对值 ≤ 1e-8 作平局，计 0.5 分。

- 主看 `student_ranking`、`oracle_ranking`、`placebo_ranking`。看配对差 `oracle_minus_placebo_ranking` 与 `oracle_minus_student_ranking`，对应区间后缀为 `_95_interval`。
- `oracle_fix_share`、`oracle_regression_share` 分别统计学生错→教师对、学生对→教师错占全部状态的比例。平局不算翻转。安慰提示同理。`equal_action_length` 单报两个候选动作 token 数完全相同的子集；无此类样本为 null。
- `oracle_vs_placebo_margin_win_rate` 看真实提示的 m 是否高于安慰提示。旧字段 `*_lift_ranking` 看各自相对学生的 m 是否变大；旧 `task_cluster_bootstrap_95_interval` 仍对应两种提升率之差。**这些都不是排对率。** 例如学生、真实提示、安慰提示的 m 分别为 −2、−1、−3，真实提示的提升率为 1，但三者全错。用纯 CPU 合成反例复查：

```bash
PYTHONPATH=scripts python -m unittest discover -s tests -p test_credit_metrics.py -v
```

### 训练对照与预算

以下是**下一次验证方案**，不是已跑结果。先固定良性任务划分、Qwen3-8B 初始权重、训练样本顺序、5 个配对训练种子、生成上限和二值终局验证器。教师用 matched 模板；部署评测不提供提示或评审结果。不同种子、不同配置使用独立输出目录。

| 问题 | 比较及唯一改动 |
|---|---|
| 固定强度有效吗？衰减是否更好？ | 纯 GRPO、固定 λ=0.5 的 RLSD、由 0.5 起衰减的 RLSD。相对纯 GRPO 与相对固定 λ 分开报告。 |
| 失败轨迹的惩罚方向有影响吗？ | 原联合版与符号修正版，固定同一 critic、同一轮分数计算、同一 λ=0.5 的 token 层。 |
| 联合版的收益是否来自 token 层？ | 仅符号修正的轮级方法与符号修正 + 同一固定 RLSD。若用 λ=0 实现前者，先核对它与关闭 token 层数值相同；仍执行的教师前向也要计费。 |

1. 先做极小批次接线检查。记录匿名任务、训练种子、更新步、轮次边界、动作掩码及有效 token 数，按成功/失败拆开。分开记录组内奖励全同占比、非零优势覆盖率、评审回退率、RLSD 截断率与 PPO 裁剪率，不能用总体裁剪均值推断每轮信用正确。若混合奖励组也未发生预期更新，先检查接线。
2. 可先按训练 20 步、每个模型 8 个留出任务 × 8 个评测种子进行对照。每个训练种子每臂测 10 个检查点有 640 条轨迹，**不是 640 个独立任务**。主结果只取预先指定的末步，其他点只画曲线，不挑峰值。分开报相同步数与同算力（含教师、评审及耗时）结果。训练入口不自动生成这组留出评测，需项目方另行执行。
3. 格式错与策略超时记失败；环境故障按预注册上限配对重试，单列仍缺失的配对。逐种子报成功率、改对和改坏，保留训练种子、任务族的重复结构。仅按五个训练种子做双侧精确翻号检验，最小 p 值为 2/32 = 0.0625；重复评测不能弥补训练种子太少。
4. 先锁定一个候选对纯 GRPO 的主比较，其他比较作消融。小样本只筛查，若要确认，请另用未见任务族、更多独立训练种子。例如预注册同算力下成功率差 ≥ +2 个百分点且配对 95% 区间下界 > 0，证据不足则保留 GRPO。该门槛是建议，不是已有结果。

动作排序脚本 JSONL 行示例（合成，非实测）：`{"task_id":"csv-01","state_id":"step-1","oracle_context_tokens":90,"placebo_context_tokens":90,"target_ids":{"preferred":[23,24],"alternative":[45]},"student":{"preferred":[-2.3,-2.1],"alternative":[-2.1]},"oracle":{"preferred":[-1.8,-1.6],"alternative":[-2.2]},"placebo":{"preferred":[-2.3,-2.1],"alternative":[-2.1]}}`

## 实际验证

CPU 单测通过，包括模板反例、rollout sidecar 隔离和排序反例。固定 SkyRL checkout 实际应用补丁并复核字节一致。用合成目录和 Parquet 生成三臂命令，实际通过 Hydra 配置合成和固定版本 `validate_cfg`。未加载权重、未启动 Ray/GPU 或训练，未跑真实分数审计；Linux 路径仍需 canary。项目方分享此包不代表授权分享本仓库的其他资料。
