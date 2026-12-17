# Test-rlsd · Terminal-RLSD 复现

在固定版本的 SkyRL + Endless Terminals 上复现 [Self-Distilled RLVR](https://arxiv.org/abs/2604.03128) 的优势重加权。用于受控的普通软件工程任务。保留 GRPO 基线、RLSD 原式和 Centered 候选，并提供 Hindsight-only 与联合版。仓库不含任务数据、历史日志、权重、凭据或内部运行配置，不承诺提升成功率。

- [GRPO + Hindsight + RLSD](docs/HINDSIGHT_RLSD.md)：联合版、模型要求和独立消融。
- [复现手册](docs/REPRODUCE.md)：环境、Parquet 格式、补丁与三臂命令。
- [算法说明](docs/CENTERED_RLSD.md)：为何中心化、保持什么、又不能保证什么。
- [方法审计](docs/ALGORITHM_AUDIT.md)：已修复的接线问题、安慰提示对照、是否值得继续训练。
- [优化与下一轮对照](docs/NEXT_RUN.md)：符号修正、教师衰减和新旧对照。
- [同预算实验方案](docs/SAME_BUDGET.md)：先比较纯 GRPO、固定与衰减 RLSD，再单独测 Hindsight。
- [验证边界](docs/VALIDATION.md)：哪些实跑过、哪些仍需要项目方验证。

## CPU 快速检查

Python 3.11+，已有 PyTorch、pytest。从仓库根执行：

```bash
shasum -a 256 -c SHA256SUMS
PYTHONPATH="$PWD/src:$PWD/scripts" python scripts/smoke_terminal_rlsd.py
PYTHONPATH="$PWD/src:$PWD/scripts" python -m pytest -q
python scripts/audit_credit.py examples/paired_scores.jsonl
```

不加载权重、不启动容器。示例为手写合成分数，不是实验结果。上游精确提交在 `upstreams.lock`，上游许可证在 `notices/`，这些许可证不对本仓库其他代码授予额外权限。
