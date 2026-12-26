import numpy as np
import pandas as pd
import pytest

from model.kronos import KronosPredictor, enforce_ohlc_constraints


def _make_dummy_predictor(raw_preds: np.ndarray) -> KronosPredictor:
    """Create a KronosPredictor without loading model weights for offline tests."""
    predictor = object.__new__(KronosPredictor)
    predictor.max_context = 512
    predictor.clip = 5
    predictor.price_cols = ["open", "high", "low", "close"]
    predictor.vol_col = "volume"
    predictor.amt_vol = "amount"
    predictor.time_cols = ["minute", "hour", "weekday", "day", "month"]
    predictor.generate = lambda *args, **kwargs: raw_preds.copy()
    return predictor


def _make_input_df(rows: int = 4) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    # Mean=0, std=1 per column makes denormalized predictions equal raw_preds (up to 1e-5).
    base = np.array(
        [
            [-1.0, -1.0, -1.0, -1.0, -1.0, -1.0],
            [1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
            [-1.0, -1.0, 1.0, 1.0, -1.0, 1.0],
            [1.0, 1.0, -1.0, -1.0, 1.0, -1.0],
        ],
        dtype=np.float32,
    )
    assert rows == 4
    df = pd.DataFrame(base, columns=["open", "high", "low", "close", "volume", "amount"])
    x_ts = pd.Series(pd.date_range("2026-01-01", periods=4, freq="D"))
    y_ts = pd.Series(pd.date_range("2026-01-05", periods=2, freq="D"))
    return df, x_ts, y_ts


def test_enforce_ohlc_constraints_fixes_violations_without_mutation():
    raw = np.array(
        [
            [10.0, 9.5, 10.5, 11.0, -5.0, -100.0],  # all invariants violated
            [10.0, 12.0, 9.0, 11.0, 20.0, 200.0],   # already valid
        ],
        dtype=np.float32,
    )
    snapshot = raw.copy()

    fixed = enforce_ohlc_constraints(raw)

    np.testing.assert_array_equal(raw, snapshot)
    np.testing.assert_allclose(
        fixed,
        np.array(
            [
                [10.0, 11.0, 10.0, 11.0, 0.0, 0.0],
                [10.0, 12.0, 9.0, 11.0, 20.0, 200.0],
            ],
            dtype=np.float32,
        ),
    )


def test_enforce_ohlc_constraints_supports_3d_batch():
    raw = np.array(
        [
            [[5.0, 4.0, 6.0, 5.5, -1.0, -2.0]],
            [[8.0, 9.0, 7.0, 8.5, 10.0, 80.0]],
        ],
        dtype=np.float32,
    )
    fixed = enforce_ohlc_constraints(raw)
    assert fixed.shape == raw.shape
    np.testing.assert_allclose(fixed[0, 0], [5.0, 5.5, 5.0, 5.5, 0.0, 0.0])
    np.testing.assert_allclose(fixed[1, 0], raw[1, 0])


def test_enforce_ohlc_constraints_rejects_bad_shape():
    with pytest.raises(ValueError, match="size 6"):
        enforce_ohlc_constraints(np.zeros((2, 4), dtype=np.float32))


def test_predict_opt_in_enforce_ohlc():
    raw_preds = np.array(
        [
            [
                [10.0, 9.2, 10.8, 10.5, -3.0, -30.0],
                [10.0, 11.0, 9.0, 10.2, 5.0, 50.0],
            ]
        ],
        dtype=np.float32,
    )
    predictor = _make_dummy_predictor(raw_preds)
    df, x_ts, y_ts = _make_input_df()

    raw_df = predictor.predict(df, x_ts, y_ts, pred_len=2, enforce_ohlc=False)
    assert raw_df.iloc[0]["high"] < max(raw_df.iloc[0]["open"], raw_df.iloc[0]["close"])
    assert raw_df.iloc[0]["low"] > min(raw_df.iloc[0]["open"], raw_df.iloc[0]["close"])
    assert raw_df.iloc[0]["volume"] < 0
    assert raw_df.iloc[0]["amount"] < 0

    fixed_df = predictor.predict(df, x_ts, y_ts, pred_len=2, enforce_ohlc=True)
    assert (fixed_df["high"] >= np.maximum(fixed_df["open"], fixed_df["close"])).all()
    assert (fixed_df["low"] <= np.minimum(fixed_df["open"], fixed_df["close"])).all()
    assert (fixed_df["volume"] >= 0).all()
    assert (fixed_df["amount"] >= 0).all()
    np.testing.assert_allclose(fixed_df.iloc[1].to_numpy(), raw_df.iloc[1].to_numpy())


def test_predict_batch_opt_in_enforce_ohlc():
    raw_preds = np.array(
        [
            [
                [10.0, 9.0, 11.0, 10.5, -2.0, -20.0],
                [10.0, 11.5, 9.5, 10.0, 4.0, 40.0],
            ],
            [
                [10.0, 10.2, 10.9, 11.0, 3.0, -10.0],
                [10.0, 10.0, 9.0, 9.5, -1.0, 15.0],
            ],
        ],
        dtype=np.float32,
    )
    predictor = _make_dummy_predictor(raw_preds)
    df, x_ts, y_ts = _make_input_df()

    fixed_list = predictor.predict_batch(
        [df, df], [x_ts, x_ts], [y_ts, y_ts], pred_len=2, enforce_ohlc=True
    )
    assert len(fixed_list) == 2
    for fixed_df in fixed_list:
        assert (fixed_df["high"] >= np.maximum(fixed_df["open"], fixed_df["close"])).all()
        assert (fixed_df["low"] <= np.minimum(fixed_df["open"], fixed_df["close"])).all()
        assert (fixed_df["volume"] >= 0).all()
        assert (fixed_df["amount"] >= 0).all()
