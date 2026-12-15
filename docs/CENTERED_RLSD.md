# Centered Terminal-RLSD：把教师信号限制在同一条轨迹内

## 为什么改

早期对照尚未支持原版提高成功率。若教师对整条轨迹统一打低分，原式可能压低正优势并加重负优势惩罚。这个偏移不是具体动作被误判的证据。

## 方法

保留原版作为 `rlsd` 对照。令 `rlsd-centered` 使用以下估计器，仍仅用同一次 teacher forward，不增加打分模型：

1. 仅保留 action mask 内的 gap，把它减去该轨迹的 action 均值。这样教师对整条轨迹统一加/减一个 log-prob 偏移，不应改变其相对归因。
2. 使用原版的 advantage 符号和指数裁剪。裁剪后再次中心化，并在必要时等比例缩放，使重分配偏差绝对值不超过 `clip`。
3. 用 `A * (1 + lambda * residual)` 替代广播的 GRPO advantage。观测/填充不参与；有无效 action 分数、不满足广播 GRPO 合约、仅一个动作 token 或没有相对差异时，不施加重分配。

设 action token 数为 n，GRPO 给定广播优势 A，`sum(residual)=0`，所以在实数算术下 `sum(A_new)=n*A`，且因乘数为正，也保持每个 token 的优势符号。浮点舍入会造成微小漂移；实际梯度仍取决于每个 token 的梯度和 PPO 裁剪，**没有保持梯度范数的承诺**。低精度模型输出已经丢失的信息也无法靠转 FP32 补回。

这个方法只排除一种混杂：均匀的教师偏移。它不解决教师把错误命令排得更高、同一局部措辞重复获权、或同组奖励全相同导致 A=0 等问题。可以参考 [Self-Distilled RLVR](https://arxiv.org/abs/2604.03128) 的奖励定方向、蒸馏调幅度思路；这里是待验证的 Terminal 变体，不做论文新颖性宣称。

## 在同一套配置上做三臂对照

按 [复现手册](REPRODUCE.md) 的方式准备一个**干净的** SkyRL 副本。原版已打补丁的目录不适用于新版 prepare，无需改动、重置或删除旧目录。三个 `--condition` 取值是 `baseline`、`rlsd`、`rlsd-centered`。相同种子下用同一训练任务、模型、rollout 配置和更新预算。先查看生成计划，再 compose，最后在授权的 Linux GPU 环境跑 canary。任务应限于普通工程任务（例如构建、数据转换和测试修复），不要把企业私有工单、日志、真实凭据或评测答案打包。

Canary 核对：原版和新版本的 teacher 同源；`invalid_trajectory_fraction` 与 `nonuniform_advantage_trajectory_fraction` 正常应为 0；`changed_nonzero_action_fraction` 必须在有效混合奖励组上非零；监控 `effective_weight_abs_deviation` 与 `max_abs_row_mean_advantage_drift`，允许相应 dtype 的舍入误差。如果没有非零调整，不把结果当成一次有效的方法检验。

冻结开发参数和独立留出题，不按测试结果调整权重。每个 seed × task 的评测以相同 verifier 和 rollout 预算配对，报三臂成功率、差值区间和额外训练时间，按 seed/任务保留聚类结构，不把 token 当独立样本。若既定规模下新版没有超过原版和 GRPO 的证据，保留 GRPO 默认；若要追究改善是否源自正确 token 排序，再设计同轨迹随机置换分数的等幅对照，而不是直接扩大 `lambda`。

**已验证**：CPU 单测、精确补丁应用、三臂参数差分。**未验证**：Hydra 实际 compose、GPU 训练与留出集收益。
