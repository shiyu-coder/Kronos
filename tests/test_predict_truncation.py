import sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).parent.parent))
from model import KronosPredictor


def _make_predictor():
    predictor = KronosPredictor.__new__(KronosPredictor)
    predictor.model = None
    predictor.tokenizer = None
    predictor.device = "cpu"
    predictor.max_context = 512
    predictor.clip = 5
    predictor.price_cols = ["open", "high", "low", "close"]
    predictor.vol_col = "volume"
    predictor.amt_vol = "amount"
    return predictor


def test_predict_truncates_normalization_and_stamps_to_max_context():
    rng = np.random.default_rng(0)
    n = 1000
    df = pd.DataFrame({
        "open": 10 + rng.normal(0, 1, n),
        "high": 11 + rng.normal(0, 1, n),
        "low": 9 + rng.normal(0, 1, n),
        "close": 10.5 + rng.normal(0, 1, n),
        "volume": rng.uniform(1, 10, n),
        "amount": rng.uniform(10, 100, n),
    })
    x_timestamp = pd.Series(pd.date_range("2026-01-01", periods=n, freq="min"))
    y_timestamp = pd.Series(pd.date_range("2026-01-01 16:40", periods=4, freq="min"))
    predictor = _make_predictor()
    seen = {}

    def fake_generate(x, x_stamp, y_stamp, pred_len, *args, **kwargs):
        seen["x"] = x
        seen["x_stamp"] = x_stamp
        return np.zeros((1, pred_len, 6), dtype=np.float32)

    predictor.generate = fake_generate
    predictor.predict(df, x_timestamp, y_timestamp, 4, verbose=False)

    assert seen["x"].shape == (1, 512, 6)
    assert seen["x_stamp"].shape == (1, 512, 5)
    # Normalized values must be centered on the last 512 rows, not all 1000.
    expected = df[["open", "high", "low", "close", "volume", "amount"]].values.astype(np.float32)[-512:]
    expected_mean, expected_std = np.mean(expected, axis=0), np.std(expected, axis=0)
    expected_norm = (expected - expected_mean) / (expected_std + 1e-5)
    np.testing.assert_allclose(seen["x"][0], expected_norm, rtol=1e-5, atol=1e-5)
