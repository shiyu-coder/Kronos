# Kronos CPU Docker 镜像

该镜像用于在 Linux 容器中运行 Kronos 的核心推理功能、预测美股日线，并执行仓库自带的 CPU 回归测试。镜像基于上游源码提交 `67b630e67f6a18c9e9be918d9b4337c960db1e9a`，并包含本 fork 的 Docker 与股票预测扩展。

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
| 美股交易日历 | `exchange-calendars==4.13.4`（及其固定版本传递依赖） |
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

镜像的默认命令是运行 `tests/` 下的全部测试（上游 CPU 回归测试 + 本次新增的离线数据/日历测试）：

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

## 预测美股：META 未来 5 个交易日

预测入口是 `scripts/forecast_stock.py`。以下命令会在容器内下载 META 日线、加载 Kronos-small，并采样 100 条未来路径：

```powershell
New-Item -ItemType Directory -Force -Path .\outputs | Out-Null

docker run --rm `
  -v kronos-hf-cache:/home/kronos/.cache/huggingface `
  -v "${PWD}\outputs:/app/outputs" `
  kronos-cpu:local `
  python scripts/forecast_stock.py --symbol META --horizon 5 --lookback 400 --paths 100 --seed 42
```

结果写到宿主机 `outputs\meta\`：

| 文件 | 内容 |
| --- | --- |
| `forecast.csv` | 未来交易日每天的平均预测 OHLCV、amount 代理值、收盘价 P10/P50/P90、最小/最大/标准差及相对最后收盘价的变化 |
| `scenarios.csv` | 每条采样路径、每一天的原始预测值（100 条路径 × 5 天 = 500 行） |
| `history.csv` | 实际送入模型的最近 400 条历史日线，包括估算的 amount |
| `summary.json` | 数据日期、模型及 revision、采样参数、预测值、耗时和免责声明 |
| `forecast.png` | 最近 120 个交易日收盘价、未来 5 天均值路径和 10%-90% 区间图 |

数据与推理口径：

- 数据来自 Yahoo Finance 公开 chart 接口的日线，脚本下载约 3 年 OHLCV，最后只把最近 `--lookback`（默认 400，最大 512）条送入模型。
- 使用未复权的实际 OHLC 和 Yahoo 提供的成交量；Yahoo 日线没有成交额字段，脚本用 `volume × mean(open, high, low, close)` 作为 `amount` 代理值，这也和 `KronosPredictor` 对缺失 amount 的填充方式一致。
- 若行情源返回当前尚未收盘的当日 K 线，脚本会丢弃它，只用已完成的交易日。
- 未来日期来自 XNYS 交易日历（Nasdaq 与 NYSE 共享常规休市日），自动跳过周末及圣诞节/元旦等休市日。
- 默认使用和仓库回归测试相同的固定 revision：`NeoQuasar/Kronos-small` + `NeoQuasar/Kronos-Tokenizer-base`，CPU 推理。
- 采样参数为温度 1.0、top-p 0.9、top-k 关闭；每条路径独立采样，输出中的 P10/P90 是 100 条路径的 10%/90% 分位，表示模型采样不确定性，不是收益保证。
- 脚本需要网络访问 Hugging Face（第一次）和 Yahoo Finance；后者的公开接口可能限流或变更。`outputs/` 已加入 Git 忽略和 Docker 忽略列表，不会进入镜像或提交。

## 已验证的结果

2026-12-24 在本机 Docker Desktop（Linux 容器，amd64）中完成初版构建；2026-12-25 加入股票预测入口后重新构建并验证。镜像构建成功，当前默认测试命令 `pytest -q tests` 的结果为：

```text
8 passed, 14 warnings in 24.15s
```

其中 4 个是原仓库的真实权重 CPU 回归/MSE 用例（仍然全部通过），另 4 个是新增的离线单元测试，覆盖 Yahoo 响应解析、未收盘 K 线剔除、美股节假日日期和 lookback 校验。回归测试此前首次运行的时间与详细指标为 `4 passed, 2 warnings in 56.31s`：

- 两种上下文长度（512、256）的单次预测结果与回归基准对比；
- 两种上下文长度下的多组预测 MSE 与基准值对比。

实际数值：

| 用例 | 结果 |
| --- | --- |
| 回归 512 | 最大绝对误差 0.4375，最大相对误差 7.03e-07（允许 rtol 1e-5） |
| 回归 256 | 最大绝对误差 0.8125，最大相对误差 2.04e-06（允许 rtol 1e-5） |
| MSE 512 | 0.008979009857，与基准 0.008979 相差 9.86e-09 |
| MSE 256 | 0.003741506858，与基准 0.003741 相差 5.07e-07（允许 1e-6） |

当前测试运行出现的警告来自 Matplotlib 与 pyparsing 的弃用提示，不影响测试结果。

### META 预测实跑结果

2026-12-25 在重建后的 CPU 容器中实际执行：

```powershell
docker run --rm -v kronos-hf-cache:/home/kronos/.cache/huggingface -v "${PWD}\outputs:/app/outputs" kronos-cpu:local python scripts/forecast_stock.py --symbol META --horizon 5 --lookback 400 --paths 100 --seed 42
```

输入：753 条日线（2023-12-26 至 2026-12-24），模型上下文 400 条（2025-05-23 至 2026-12-24），最后实际收盘价 **736.89 USD**。预测耗时约 45.5 秒（含数据获取和模型加载的容器总耗时约 53.7 秒）。结果：

| 交易日 | 平均预测收盘价 USD | P10 | P50 | P90 | 相对 736.89 的变化（均值） |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2026-12-28 | 714.87 | 701.51 | 716.53 | 732.73 | -2.99% |
| 2026-12-29 | 699.40 | 666.63 | 705.90 | 724.42 | -5.09% |
| 2026-12-30 | 684.71 | 649.46 | 686.07 | 714.63 | -7.08% |
| 2026-12-31 | 680.14 | 636.16 | 686.35 | 716.25 | -7.70% |
| 2027-01-04 | 672.85 | 620.33 | 682.30 | 708.15 | -8.69% |

这表示在该模型、该 400 日上下文、该随机种子和采样参数下，**100 条采样路径的平均值**呈下降方向，且不确定性随时间扩大；P10-P90 区间只是这 100 条生成路径的分位数，不是对未来概率的严格置信区间。模型预测不是投资建议，也不是对未来价格的保证。

## 范围说明

- 本镜像面向 **CPU 核心推理/预测/测试**，不包含 CUDA。需要 GPU 推理时应改用带 CUDA 的 PyTorch 基础镜像和相应驱动配置。
- 预测脚本目前面向 Yahoo Finance 可获取的**美股日线**，不是面向 A 股或分钟线的通用交易系统。A 股可参考仓库原有的 `examples/prediction_cn_markets_day.py`（还需要 akshare 等额外依赖）。
- 未安装 `finetune/` 使用的 Qlib 等额外训练依赖，也未安装 `webui/requirements.txt` 中的 Flask/Plotly 等 Web 依赖。
- 模型权重不在镜像内，首次运行测试或预测时下载到挂载的 Hugging Face 缓存卷。
