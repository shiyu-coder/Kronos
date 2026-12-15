---
name: kronos-webui
description: Run and use the Kronos web UI (Flask app in webui/). Use when starting the UI, adding data files for it, loading a Kronos model on cpu, cuda or mps, tuning T, top_p and sample count, or troubleshooting its API.
---

# Kronos web UI

The UI is a Flask app in `webui/` that loads a Kronos model and plots a forecast against the actual data with Plotly.

## Install and start

```shell
pip install -r requirements.txt            # the model dependencies, from the repo root
pip install -r webui/requirements.txt      # flask, flask-cors, pandas, numpy, plotly, torch, huggingface_hub
cd webui
python run.py        # or ./start.sh, or python app.py
```

Then open http://localhost:7070. `run.py` checks the dependencies (and offers to install them) and falls back to simulated predictions if the `model` package cannot be imported.

`app.py` ends with `app.run(debug=True, host='0.0.0.0', port=7070)`, so it listens on all interfaces with Flask debug on. Do not expose it on an untrusted network. To change the port or host, edit that line.

## Data files

The app lists `.csv` and `.feather` files from a `data/` directory at the **repository root** (the parent of `webui/`), not `webui/data`. Create it and put your files there.

- Required columns: `open`, `high`, `low`, `close`.
- Optional: `volume`, `amount` (the README says `amount` is only displayed), and a time column named `timestamps`, `timestamp` or `date`.
- Fixed window: 400 history points plus 120 predicted points (520 rows needed for a full window). The `/api/predict` endpoint defaults are `lookback=400`, `pred_len=120`.

## Models

`AVAILABLE_MODELS` in `app.py`:

| key | model | tokenizer | context |
|---|---|---|---|
| `kronos-mini` | NeoQuasar/Kronos-mini | NeoQuasar/Kronos-Tokenizer-2k | 2048 |
| `kronos-small` | NeoQuasar/Kronos-small | NeoQuasar/Kronos-Tokenizer-base | 512 |
| `kronos-base` | NeoQuasar/Kronos-base | NeoQuasar/Kronos-Tokenizer-base | 512 |

The first load downloads weights from Hugging Face.

## Workflow in the UI

1. Pick a data file.
2. Pick a model and a device (`cpu`, `cuda`, `mps`) and load it.
3. Set `temperature` (T), `top_p` and `sample_count`. API defaults are 1.0, 0.9 and 1. The README suggests T 1.2 to 1.5, top_p 0.95 to 1.0, and 2 or 3 samples (the UI range for samples is 1 to 5).
4. Choose the window with the slider and run the prediction.

Results are charted and compared with the actual data; JSON results are saved under `webui/prediction_results/`.

## HTTP endpoints (`webui/app.py`)

`GET /api/data-files`, `POST /api/load-data`, `POST /api/load-model` (`model_key`, `device`), `POST /api/predict` (`file_path`, `lookback`, `pred_len`, `temperature`, `top_p`, `sample_count`), `GET /api/available-models`, `GET /api/model-status`.

## Troubleshooting

- Port 7070 in use: change the port in `app.py`.
- Model load fails: check network access to Hugging Face and the model key.
- "Insufficient data length": the file has fewer rows than `lookback`.
- No data files listed: the `data/` directory is missing at the repo root.
