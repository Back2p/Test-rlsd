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
3. 把数据交给 `python scripts/audit_credit.py paired_scores.jsonl`。脚本不执行动作也不加载模型。报告每个状态里 `mean(logp_preferred) - mean(logp_alternative)` 的排名准确度，以及 teacher 相对 student 的 margin 增量是否比 placebo 更常把偏好指向正确动作。平手 0.5；先在任务内平均、再任务间平均；区间以任务重采样，不把 token 当独立数据。它验证**候选教师分数**而非 PPO 或最终成功率；脚本无法替代上一步的真实重放和标注。
4. 冻结门槛后再看结果：小样本只做否决筛查；如果真实提示不能提现出比安慰提示更稳定的正确排序，就停止 RLSD 长训，而不是扫 lambda。只有通过筛查才跑配对 `GRPO / 原版重加权（matched） / Centered（matched）`；用独立留出集报告成功率。另加旧 template 只用于定位接线影响。

JSONL 行示例（合成，非实测）：`{"task_id":"csv-01","state_id":"step-1","oracle_context_tokens":90,"placebo_context_tokens":90,"target_ids":{"preferred":[23,24],"alternative":[45]},"student":{"preferred":[-2.3,-2.1],"alternative":[-2.1]},"oracle":{"preferred":[-1.8,-1.6],"alternative":[-2.2]},"placebo":{"preferred":[-2.3,-2.1],"alternative":[-2.1]}}`

## 实际验证

CPU 单测通过，包括模板反例、rollout sidecar 隔离和排序反例。固定 SkyRL checkout 实际应用补丁并复核字节一致。用合成目录和 Parquet 生成三臂命令，实际通过 Hydra 配置合成和固定版本 `validate_cfg`。未加载权重、未启动 Ray/GPU 或训练，未跑真实分数审计；Linux 路径仍需 canary。项目方分享此包不代表授权分享本仓库的其他资料。
