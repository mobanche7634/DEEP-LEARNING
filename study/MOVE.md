# 换电脑继续学习

## 优先通过 GitHub 接续

旧电脑发送“结束学习”，核实远程 main 已同步。在新电脑执行 git clone https://github.com/mobanche7634/DEEP-LEARNING.git 并打开仓库。将 Dataset 和两份 .pth 权重从私人备份恢复到根目录，按下方第 3 步重建环境。发送“换机检查，然后继续学习”。若测试依赖本地修改过的训练脚本，另行迁移对应改动。

## 离线备份（可选）

1. 在旧电脑项目中说“结束学习”，再说“备份学习”，或在根目录运行 python3 study/backup.py（Windows 可用 py -3 study/backup.py）。将 backups 下最新的完整 zip 复制到新电脑或私人存储。每份约 700 MB，请自行保留需要的版本。
2. 解压到空目录，在 Work 本地模式打开包含 AGENTS.md 的 DEEP-LEARNING 文件夹。发送“读取 AGENTS.md 和 study/STATE.md，执行换机检查，然后继续学习”。先确认周次、断点一致。
3. 使用新机器的 Python 重建虚拟环境。旧环境记录为 Python 3.12.3、torch 2.7.0+cu128、torchvision 0.22.0+cu128、Pillow 12.2.0、NumPy 2.4.6。按新机器平台和驱动选择兼容的 torch 与 torchvision，首周可用 CPU。先检查导入和图片路径，再做实验。旧环境版本仅供参考。Linux 留意 testsingle.py 中的反斜杠。
4. 快照覆盖根目录 Python 源文件、两份权重、note、.gitignore、AGENTS.md 及 study、Dataset、projects、exercises、reports 下的常规文件。新项目和作业请放在这些目录，其他位置需另行备份。备份前检查是否有敏感文件。排除隐藏子项、缓存、虚拟环境和 Git 历史。若需保留历史，另行迁移原仓库。快照不会自动更新，不要在两台电脑上同时续写同一份进度。
