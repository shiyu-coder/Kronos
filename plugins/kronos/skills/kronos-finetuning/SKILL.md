---
name: kronos-finetuning
description: Fine-tune Kronos on your own market data. Use when preparing Qlib data or a custom CSV, editing finetune/config.py or a finetune_csv YAML config, running tokenizer and predictor training with torchrun or train_sequential.py, or backtesting a fine-tuned model in this repository.
---

# Fine-tuning Kronos

There are two pipelines. Both train the tokenizer first, then the predictor (the base Kronos model).

| Pipeline | Directory | Data | Use when |
|---|---|---|---|
| Qlib | `finetune/` | Qlib daily data (A-shares example) | You want the A-share demo with a top-K backtest |
| CSV | `finetune_csv/` | A CSV file with OHLCV columns | You have your own single-instrument data |

Install `requirements.txt` first. Training scripts are meant for GPUs.

## Pipeline A: Qlib (`finetune/`)

All settings live in `finetune/config.py` (class `Config`). Edit these before running anything:

- `qlib_data_path` (default `~/.qlib/qlib_data/cn_data`), `instrument` (default `csi300`; the benchmark map only knows `csi300`, `csi800`, `csi1000`, and other values raise `ValueError`)
- `dataset_path`, `save_path`, `backtest_result_path`
- `pretrained_tokenizer_path` and `pretrained_predictor_path` (local paths or Hugging Face ids such as `NeoQuasar/Kronos-Tokenizer-base` and `NeoQuasar/Kronos-small`)
- `use_comet` (default `True`; set `False` unless you have a Comet ML key, and never hard-code the key)
- Time ranges (`train_time_range`, `val_time_range`, `test_time_range`, `backtest_time_range`), `lookback_window` (90), `predict_window` (10), `epochs`, `batch_size`

Steps (from the repository root):

```shell
pip install pyqlib
python finetune/qlib_data_preprocess.py          # writes train_data.pkl, val_data.pkl, test_data.pkl to dataset_path
torchrun --standalone --nproc_per_node=NUM_GPUS finetune/train_tokenizer.py
torchrun --standalone --nproc_per_node=NUM_GPUS finetune/train_predictor.py
python finetune/qlib_test.py --device cuda:0      # inference plus top-K backtest
```

The training scripts raise `RuntimeError` unless launched with `torchrun`. Best checkpoints go to `<save_path>/<folder_name>/checkpoints/best_model`. The example scripts assume daily Qlib data; for other data you must adapt `QlibDataset` and the preprocessing.

The comments in `finetune/` were AI-generated (as the README says), so trust the code over the comments.

## Pipeline B: custom CSV (`finetune_csv/`)

The CSV needs these columns: `timestamps, open, high, low, close, volume, amount`. `volume` and `amount` can be 0 if you do not have them. A sample is at `finetune_csv/data/HK_ali_09988_kline_5min_all.csv`.

Copy `finetune_csv/configs/config_ali09988_candle-5min.yaml` and edit:

- `data.data_path`, `lookback_window` (512), `predict_window` (48), `max_context` (512), `train_ratio` / `val_ratio` / `test_ratio`
- `training`: `tokenizer_epochs`, `basemodel_epochs`, `batch_size`, learning rates, `num_workers`
- `model_paths`: `pretrained_tokenizer`, `pretrained_predictor`, `exp_name`, `base_path`
- `experiment`: `train_tokenizer`, `train_basemodel`, `skip_existing`, `use_comet`
- `device`: `use_cuda`, `device_id`

Run from `finetune_csv/`:

```shell
python train_sequential.py --config configs/your_config.yaml                    # tokenizer, then predictor
python train_sequential.py --config configs/your_config.yaml --skip-existing
python train_sequential.py --config configs/your_config.yaml --skip-basemodel   # tokenizer only
python train_sequential.py --config configs/your_config.yaml --skip-tokenizer   # predictor only

# or one stage at a time (the predictor stage needs the fine-tuned tokenizer)
python finetune_tokenizer.py --config configs/your_config.yaml
python finetune_base_model.py --config configs/your_config.yaml

# multi-GPU
DIST_BACKEND=nccl torchrun --standalone --nproc_per_node=NUM_GPUS train_sequential.py --config configs/your_config.yaml
```

Outputs: `{base_save_path}/{exp_name}/tokenizer/best_model/` and `{base_save_path}/{exp_name}/basemodel/best_model/`; best models are chosen by validation loss.

## Using the result

Load the fine-tuned checkpoints the same way as the pretrained ones, with the tokenizer and model paths pointing at the `best_model` directories:

```python
tokenizer = KronosTokenizer.from_pretrained("<path>/tokenizer/best_model")
model = Kronos.from_pretrained("<path>/basemodel/best_model")
```

See the `kronos-forecasting` skill for `KronosPredictor`.

## Caveats

The Qlib backtest is a demonstration (simple top-K strategy, no costs or slippage modelling), not a production trading system.
