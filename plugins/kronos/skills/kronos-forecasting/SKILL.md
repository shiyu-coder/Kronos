---
name: kronos-forecasting
description: Forecast financial candlesticks (K-lines) with Kronos. Use when loading Kronos and its tokenizer from Hugging Face, building the input for KronosPredictor.predict or predict_batch, choosing lookback, pred_len, T, top_p and sample_count, or debugging prediction errors in this repository.
---

# Forecasting with Kronos

Kronos is a decoder-only model over tokenized K-line (OHLCV) data. The code lives in `model/kronos.py`; `model/__init__.py` exports `Kronos`, `KronosTokenizer` and `KronosPredictor`. Run Python from the repository root (or add it to `sys.path`, as the scripts in `examples/` do with `sys.path.append("../")`).

## Install

Python 3.10+ and `pip install -r requirements.txt` (numpy, pandas, torch>=2.0.0, einops, huggingface_hub, matplotlib, tqdm, safetensors).

## Pick a model and tokenizer

| Model | Tokenizer | max_context |
|---|---|---|
| `NeoQuasar/Kronos-mini` (4.1M) | `NeoQuasar/Kronos-Tokenizer-2k` | 2048 |
| `NeoQuasar/Kronos-small` (24.7M) | `NeoQuasar/Kronos-Tokenizer-base` | 512 |
| `NeoQuasar/Kronos-base` (102.3M) | `NeoQuasar/Kronos-Tokenizer-base` | 512 |

Kronos-large (499.2M) is listed in the README but is not open-sourced. Always pair a model with the tokenizer in its row.

## Minimal forecast

```python
import pandas as pd
from model import Kronos, KronosTokenizer, KronosPredictor

tokenizer = KronosTokenizer.from_pretrained("NeoQuasar/Kronos-Tokenizer-base")
model = Kronos.from_pretrained("NeoQuasar/Kronos-small")
predictor = KronosPredictor(model, tokenizer, max_context=512)  # device auto-detected

df = pd.read_csv("your_data.csv")
df["timestamps"] = pd.to_datetime(df["timestamps"])

lookback, pred_len = 400, 120
x_df = df.loc[:lookback - 1, ["open", "high", "low", "close", "volume", "amount"]]
x_timestamp = df.loc[:lookback - 1, "timestamps"]
y_timestamp = df.loc[lookback:lookback + pred_len - 1, "timestamps"]

pred_df = predictor.predict(
    df=x_df,
    x_timestamp=x_timestamp,
    y_timestamp=y_timestamp,
    pred_len=pred_len,
    T=1.0,
    top_p=0.9,
    sample_count=1,
)
```

`pred_df` has columns `open, high, low, close, volume, amount` and is indexed by `y_timestamp`.

## Input rules (enforced in `KronosPredictor.predict`)

- `df` must be a `pandas.DataFrame` with `open`, `high`, `low`, `close`. Otherwise it raises `ValueError`.
- `volume` and `amount` are optional. If `volume` is missing, both are filled with 0.0. If only `amount` is missing, it becomes `volume * mean(open, high, low, close)`. See `examples/prediction_wo_vol_example.py`.
- No NaN in the price, volume or amount columns, or it raises `ValueError`.
- `x_timestamp` and `y_timestamp` must be datetime **Series** (the code calls `.dt.minute`, `.dt.hour`, `.dt.weekday`, `.dt.day`, `.dt.month`). Convert with `pd.to_datetime` first. A bare `DatetimeIndex` has no `.dt`.
- `x_timestamp` needs one entry per row of `df`; `y_timestamp` needs `pred_len` entries.
- The predictor z-score normalizes each input window, clips to `clip` (default 5), and inverse-transforms the output, so pass raw prices.
- Keep `lookback` within `max_context` (512 for small/base, 2048 for mini). Set `max_context` on `KronosPredictor` to match the model.

## Sampling parameters

`predict(df, x_timestamp, y_timestamp, pred_len, T=1.0, top_k=0, top_p=0.9, sample_count=1, verbose=True)`

- `T`: sampling temperature.
- `top_p`: nucleus sampling threshold. `top_k=0` disables top-k.
- `sample_count`: number of sampled paths per series, averaged into one forecast. Higher values smooth the output but cost more compute.
- `verbose`: show autoregressive progress.

## Batch forecasting

`predictor.predict_batch(df_list, x_timestamp_list, y_timestamp_list, pred_len, T=1.0, top_k=0, top_p=0.9, sample_count=1, verbose=True)` takes lists (or tuples) and returns a list of DataFrames in the same order. All series must have the same history length and the same `pred_len`, and the three lists must have equal length. Each series is normalized independently. See `examples/prediction_batch_example.py`.

## Device

`KronosPredictor(device=None)` picks `cuda:0`, then `mps`, then `cpu`. Pass `device="cpu"` or `"cuda:0"` to override.

## Examples in the repo

- `examples/prediction_example.py`: full forecast plus plot (reads `./data/XSHG_5min_600977.csv`, which is not checked in; supply your own CSV with a `timestamps` column).
- `examples/prediction_wo_vol_example.py`: prices only.
- `examples/prediction_batch_example.py`: `predict_batch`.
- `tests/test_kronos_regression.py`: regression test against saved outputs.

## Caveats

Forecasts are model samples, not trading advice. The README stresses that raw signals are a starting point and that real strategies need risk handling, costs and slippage.
