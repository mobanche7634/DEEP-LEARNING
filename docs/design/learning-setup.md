# 学习配置与换机接续

学习规则见 `AGENTS.md`。每次接续先读 `study/STATE.md`，再对照 `study/PLAN.md` 的当周任务与 `study/LOG.md` 的最近记录。以验收结果决定是否进入下一周。

## Git 同步

GitHub 的 `main` 保存学习规则、计划、进度、脚本和单图推理练习。首次配置提交后，`study/sync.sh` 只推送已有提交并核对远程提交号。运行前检查待推送历史，后续学习成果须单独审查和提交。

## 本地数据与备份

`.gitignore` 排除数据集、权重、环境和备份包。按 `study/MOVE.md` 运行 `python3 study/backup.py` 生成本地快照。快照含数据和权重，应保存在私人存储中。

换机后先恢复数据和权重，检查依赖及 `testsingle.py` 的图片路径。该脚本使用 Windows 路径分隔符，在 Linux 上运行前需核对路径。
