# Kronos CPU Docker 镜像

该镜像用于在 Linux 容器中运行 Kronos 的核心推理功能，并执行仓库自带的 CPU 回归测试。镜像由当前源码构建，源码版本为 `67b630e67f6a18c9e9be918d9b4337c960db1e9a`。

## 镜像内容

| 项目 | 版本/说明 |
| --- | --- |
| 基础镜像 | `python:3.11-slim-bookworm`（amd64，构建时 Python 3.11.18） |
| PyTorch | `2.6.0+cpu`，来自 PyTorch 官方 CPU wheel 索引 |
| NumPy | `1.26.4` |
| pandas | `2.2.2` |
| Matplotlib | `3.9.3` |
| 其他直接依赖 | 按仓库 `requirements.txt` 固定版本安装 |
| 测试框架 | `pytest==8.3.5` |
| 运行用户 | 非 root 用户 `kronos`（uid 10001），工作目录 `/app` |
| 镜像大小 | 约 1.7 GB |

镜像只安装 CPU 版 PyTorch，显式设置 `--only-binary=:all:`，不会在 Docker 构建阶段使用 GCC 从源码编译 NumPy 或 Matplotlib。`docker/constraints.txt` 将 NumPy 固定在 1.26.4，以匹配仓库固定的 pandas 2.2.2 和 Matplotlib 3.9.3。

## 构建

需要正在运行的 Docker 引擎（本机使用 Docker Desktop 的 Linux 容器模式）：

```powershell
cd D:\code\Kronos
docker build --progress=plain -t kronos-cpu:local .
```

首次构建需要下载 Python 基础镜像、CPU 版 PyTorch 及其他依赖，耗时取决于网络。

## 运行功能测试

镜像的默认命令是运行仓库自带的 `tests/test_kronos_regression.py`：

```powershell
docker volume create kronos-hf-cache
docker run --rm -v kronos-hf-cache:/home/kronos/.cache/huggingface kronos-cpu:local
```

首次运行会从 Hugging Face Hub 下载测试所需的 `Kronos-Tokenizer-base` 和 `Kronos-small`。把 Hugging Face 缓存目录挂载到命名卷后，重复测试会复用已下载的权重；不挂载卷也能运行，只是每次新容器都会重新下载。

若需要查看详细输出：

```powershell
docker run --rm -v kronos-hf-cache:/home/kronos/.cache/huggingface kronos-cpu:local `
  python -m pytest -v -s --durations=10 tests/test_kronos_regression.py
```

进入容器交互操作：

```powershell
docker run --rm -it -v kronos-hf-cache:/home/kronos/.cache/huggingface kronos-cpu:local bash
```

## 已验证的结果

2026-12-24 在本机 Docker Desktop（Linux 容器，amd64）中完成构建与测试。镜像构建成功，仓库自带的 4 个 CPU 用例全部通过：

```text
tests/test_kronos_regression.py::test_kronos_predictor_regression[512] PASSED
tests/test_kronos_regression.py::test_kronos_predictor_regression[256] PASSED
tests/test_kronos_regression.py::test_kronos_predictor_mse[512-0.008979] PASSED
tests/test_kronos_regression.py::test_kronos_predictor_mse[256-0.003741] PASSED

4 passed, 2 warnings in 56.31s
```

这组测试使用真实预训练权重，在 CPU 上通过 `KronosPredictor` 执行自回归推理，覆盖：

- 两种上下文长度（512、256）的单次预测结果与回归基准对比；
- 两种上下文长度下的多组预测 MSE 与基准值对比。

实际数值：

| 用例 | 结果 |
| --- | --- |
| 回归 512 | 最大绝对误差 0.4375，最大相对误差 7.03e-07（允许 rtol 1e-5） |
| 回归 256 | 最大绝对误差 0.8125，最大相对误差 2.04e-06（允许 rtol 1e-5） |
| MSE 512 | 0.008979009857，与基准 0.008979 相差 9.86e-09 |
| MSE 256 | 0.003741506858，与基准 0.003741 相差 5.07e-07（允许 1e-6） |

运行时出现的 2 条警告是 `huggingface_hub` 内部调用 `hf_xet.download_files()` 的弃用提示，不影响测试结果。

## 范围说明

- 本镜像面向 **CPU 核心推理/测试**，不包含 CUDA。需要 GPU 推理时应改用带 CUDA 的 PyTorch 基础镜像和相应驱动配置。
- 未安装 `finetune/` 使用的 Qlib 等额外训练依赖，也未安装 `webui/requirements.txt` 中的 Flask/Plotly 等 Web 依赖。
- 模型权重不在镜像内，首次运行测试时下载到挂载的 Hugging Face 缓存卷。
