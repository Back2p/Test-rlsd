# 复现手册

## 1. 复现方法

1. **学生**只看公开任务说明，按原 Endless 多轮回路生成动作，工具观测回填，原 verifier 给同样的 episode reward。
2. **同一策略模型当教师**，不另训教师。在教师前缀里加入训练专用的 `extra_info.oracle_guideline`，在不求梯度的分支对**学生实际采样的 token**重新计分。不是让教师重新生成参考答案。rollout 导出的 token ID 后缀原样拼接：工具观测、填充和动作共存时，只给 `loss_mask` 标注的动作加权。
3. **GRPO 决定符号，教师只改变动作 token 的权重。** 记 `Δ = log p_teacher − log p_student`，`w = clip(exp(sign(A_grpo) × Δ), 1−c, 1+c)`，动作位置 `A' = A_grpo × ((1−λ)+λw)`。权重断梯度，动作以外位置保持原优势但仍被原 actor mask 排除。PPO/GRPO ratio、clipping、reduction、奖励函数维持原框架。
4. **不是 GAE、不是逐轮重新分配终局奖励，也不是 OPSD 全词表蒸馏。** 全同分组且原优势为零时，乘权不会凭空产生训练信号。训练 oracle 不得进入学生 prompt、部署或 held-out 评测。

与原论文不同之处在于任务外壳、动作/工具观测边界与多轮回报，不要混报数学复现和终端成功率。正式端到端比较必须锁住模型、数据与任务分组、每组采样数、输出长度、seed、更新预算和评测器。

## 2. 文件与来源

| 文件 | 用途 |
|---|---|
| `upstreams.lock` | 三个上游的 Git commit；不允许换成 latest/main |
| `patches/skyrl_fc591709_terminal_rlsd.patch` | SkyRL 接线：配置、训练数据、batch、teacher 构造及 worker |
| `src/terminal_rlsd/alignment.py` | 教师前缀和原 student token 后缀 |
| `src/terminal_rlsd/advantages.py` | 论文公式的动作掩码实现与诊断 |
| `scripts/reproduce.py` | 可移植的补丁准备、训练数据预检、baseline/RLSD 启动参数生成 |
| `scripts/smoke_terminal_rlsd.py`、`tests/test_terminal_rlsd.py` | CPU 与张量契约测试 |
| `configs/endless_terminal_rlsd.yaml` | 历史最小覆盖层示例；启动时由脚本显式传参，不是完整 Hydra 配置 |

实现依据 [RLSD](https://github.com/iie-ycx/RLSD)、[SkyRL](https://github.com/NovaSky-AI/SkyRL)、[Endless Terminals](https://github.com/kanishkg/endless-terminals)。上游 commit 以仓库根 `upstreams.lock` 为准。

## 3. 先跑 CPU

从仓库根按 [CPU 快速检查](../README.md#cpu-快速检查) 执行。计划预检另需 PyArrow。下面的命令也从仓库根执行。

## 4. 项目方执行

使用独立目录 `WORK`，按 `upstreams.lock` 克隆并 checkout SkyRL 和 Endless。保留上游安装规定的同版本 Python、CUDA、PyTorch/vLLM/Ray、容器运行环境。Endless 需事先用一项**获准**任务完成容器启动和 verifier smoke；若项目方是 SIF/Apptainer 的另一个 adapter，不能拿本包的原生 `env_class=endless` 入口混作一致。不要关闭 verifier 或开启不安全序列化来绕过检查。

训练 Parquet 每行至少有：
- `prompt`：公开 system/user 消息，末条必须是 user；
- `env_class = "endless"`；
- `reward_spec = {"method":"rule", "ground_truth": "<该任务的绝对目录>"}`；
- `extra_info`：`task_dir`、`task_id`、`oracle_guideline` 和原环境所要求的 `max_time`、`max_output_length`、`verbose`。路径重定位到项目方自己目录，验证时不要把原始题解或 held-out oracle 发给学生。脚本的泄漏门禁检查逐字重复，不能替代对提示、检索、评测集和运行日志的人工审查。训练数据有教师专用信息，其日志、缓存和访问权限也应按训练数据管理。

以下环境变量是项目方自己设置的本地路径，默认只打印参数与数据/补丁哈希，**不运行训练**。参数是入口默认值，不代表历史五种子试验完整配置。正式评测应另行冻结训练/采样/评测参数。

```bash
python scripts/reproduce.py prepare --skyrl "$SKYRL"
args=(--skyrl "$SKYRL" --endless "$ENDLESS" --model "$MODEL" \
      --dataset "$TRAIN" --task-root "$TASK_ROOT" --output "$RUN_ROOT" \
      --gpus 1 --tp 1 --samples 4 --batch-size 4 --epochs 1 --seed 11)
python scripts/reproduce.py run "${args[@]}" --condition baseline
python scripts/reproduce.py run "${args[@]}" --condition rlsd
python scripts/reproduce.py run "${args[@]}" --condition rlsd-centered
```

在兼容环境中可追加 `--compose` 核对实际 Hydra 配置。只有 GPU、任务资产、可见卡位都已经获准后，才用 `--execute` 分别运行三组；当前固定启动配置的 `--gpus 1 --tp 1` 是 1 张策略卡加 1 张独立推理卡，至少需要 2 个可调度 GPU；显存是否够需另查。先做小规模 canary，锁住同份初始化模型及其实际文件哈希、训练数据哈希、运行依赖版本和独立输出目录。同一可比对中只切 RLSD 开关或重加权模式，不允许意外改动长度、温度、critic/奖励或数据。检查 teacher 启用组确实前向、观测 token 无损失、动作权重非平凡且非零优势比例有信息量；若同分或全失败组过多，不把“脚本训练成功”当成“发挥了自蒸馏作用”。独立评测不要复用训练任务，记录每 seed 样本数、失败或截断和成本。

## 5. 对照解释

默认 `--teacher-context matched`，参考信息写入原 user 消息，不加对话轮次；历史方案 `appended` 另报。GRPO、原式与 Centered 的训练配置应锁在同一模型、数据、预算与种子。实际成功率仍须独立测量。

逐轮 Hindsight 和联合版另见 [Hindsight 联合复现手册](HINDSIGHT_RLSD.md)，它们需要明确提供本地冻结 critic。
