# RLHGNN 环境安装

在项目根目录运行以下命令。安装脚本面向 **x86-64 Linux 或 WSL2**，默认使用 Python 3.10。Windows 用户可在 WSL2 的 Bash 中运行，远程训练使用服务器上的 Linux 终端。

## 一键安装

**NVIDIA GPU 训练（CUDA 12.1）**。运行前请确认目标环境中 `nvidia-smi` 能识别 GPU，且驱动支持 CUDA 12.1。

```bash
bash setup_env.sh cu121
```

**CPU 环境**，适合数据处理、指标汇总和小规模验证。

```bash
bash setup_env.sh cpu
```

系统需要带有 `venv` 和 `pip` 的 Python。如果使用 Python 3.11 或已有 Conda 解释器，可通过 `PYTHON_BIN` 指定，例如 `PYTHON_BIN=python3.11 bash setup_env.sh cpu`。脚本将分别创建 `.venv-rlhgnn-cu121` 或 `.venv-rlhgnn-cpu`，安装后运行 `pip check`、依赖导入及 DGL 运算检查。

## 依赖清单

| 用途 | 包和版本 |
| --- | --- |
| 张量计算和图模型训练 | `torch==2.4.0`、`torchvision==0.19.0`、`dgl==2.4.0` |
| 数据处理与统计 | `numpy==1.26.4`、`pandas==2.2.3`、`scipy==1.13.1` |
| 数据切分、预处理与分类指标 | `scikit-learn==1.5.2`、`imbalanced-learn==0.12.4` |
| 事件日志与 OCEL 转换 | `pm4py==2.7.12.2` |
| 强化学习环境与 PPO | `gymnasium==0.29.1`、`stable-baselines3==2.3.2` |
| 绘图与进度条 | `matplotlib==3.9.4`、`tqdm==4.67.1` |

[requirements.txt](requirements.txt) 固定通用依赖的版本，安装脚本从对应的官方源选择 PyTorch、torchvision 和 DGL 二进制包。DGL 2.4.0 的 CUDA 12.1 wheel 约束 PyTorch 最高为 2.4.0。DGL 2.4.0 的 GraphBolt 已移除对 TorchData 的依赖。 [PyTorch 历史版本](https://pytorch.org/get-started/previous-versions/) · [DGL 2.4.0 发布说明](https://github.com/dmlc/dgl/releases/tag/v2.4.0) · [DGL 版本约束](https://github.com/dmlc/dgl/issues/7883)

## 安装后运行

可将相应虚拟环境的 `bin/python` 设为 PyCharm 的项目解释器，也可直接传给流水线。下面以 GPU 环境为例。

```bash
bash run_pipeline.sh -p .venv-rlhgnn-cu121/bin/python
```

训练和预处理仍需要对应的数据文件。若单独运行 `unified_prefix_views.py` 并调用其活动分类流程，还需要实验代码中的 `baseline_group_common.py`。当前工作区缺少该模块，需从对应的基线实验代码取得。
