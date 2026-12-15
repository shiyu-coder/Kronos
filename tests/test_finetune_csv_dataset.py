"""Offline tests for finetune_csv's CustomKlineDataset windowing.

Writes a small synthetic CSV to a tmp dir, so there is no network, no GPU and no
dependency on the vendored HK kline file.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "finetune_csv"))

from finetune_csv.finetune_base_model import CustomKlineDataset  # noqa: E402

LOOKBACK = 20
PREDICT = 10


def write_csv(path, n_rows, jump_at, jump_scale):
    """Flat-ish series that jumps hard partway through, so leakage is measurable."""
    ts = pd.date_range("2024-01-01 09:30", periods=n_rows, freq="5min")
    base = np.full(n_rows, 100.0)
    base[jump_at:] *= jump_scale
    df = pd.DataFrame({
        "timestamps": ts,
        "open": base, "high": base * 1.001, "low": base * 0.999, "close": base,
        "volume": np.full(n_rows, 1000.0), "amount": base * 1000.0,
    })
    df.to_csv(path, index=False)
    return path


@pytest.fixture
def dataset(tmp_path):
    # Enough rows that the 'test' split alone exceeds one window.
    csv = write_csv(tmp_path / "k.csv", n_rows=600, jump_at=0, jump_scale=1.0)
    return CustomKlineDataset(str(csv), data_type='test', lookback_window=LOOKBACK,
                              predict_window=PREDICT, clip=5.0)


def test_window_length(dataset):
    x, x_stamp = dataset[0]
    assert x.shape == (LOOKBACK + PREDICT + 1, 6)
    assert x_stamp.shape == (LOOKBACK + PREDICT + 1, 5)


def test_normalisation_statistics_exclude_the_predict_window(tmp_path):
    """Scaling must come from the lookback only, never from the horizon it predicts.

    finetune/dataset.py was fixed for this in 79d6d40; the finetune_csv copy still
    averaged over the whole lookback + predict + 1 window. A monotonic ramp makes the
    difference measurable in every window: statistics taken over the full window have a
    visibly larger spread than the lookback block alone, so if the horizon is included
    the standardised lookback comes out with a mean well below zero and a std well
    below one.
    """
    n_rows = 600
    ts = pd.date_range("2024-01-01 09:30", periods=n_rows, freq="5min")
    ramp = np.arange(n_rows, dtype=float) + 100.0
    pd.DataFrame({
        "timestamps": ts,
        "open": ramp, "high": ramp * 1.001, "low": ramp * 0.999, "close": ramp,
        "volume": np.full(n_rows, 1000.0), "amount": ramp * 1000.0,
    }).to_csv(tmp_path / "ramp.csv", index=False)

    ds = CustomKlineDataset(str(tmp_path / "ramp.csv"), data_type='test',
                            lookback_window=LOOKBACK, predict_window=PREDICT, clip=1e9)

    win = LOOKBACK + PREDICT + 1
    raw = ds.data[ds.feature_list].values.astype(np.float32)[:win]
    past = raw[:LOOKBACK]
    expected = (raw - past.mean(axis=0)) / (past.std(axis=0) + 1e-5)

    got = ds[0][0].numpy()

    # A correctly scaled window standardises its own lookback block.
    close = got[:LOOKBACK, 3]
    assert abs(close.mean()) < 1e-2, f"lookback mean {close.mean()} is not centred"
    assert abs(close.std() - 1.0) < 5e-2, f"lookback std {close.std()} is not unit"
    np.testing.assert_allclose(got, expected, rtol=1e-4, atol=1e-4)


def test_clip_is_applied(tmp_path):
    csv = write_csv(tmp_path / "c.csv", n_rows=600, jump_at=300, jump_scale=100.0)
    ds = CustomKlineDataset(str(csv), data_type='test', lookback_window=LOOKBACK,
                            predict_window=PREDICT, clip=3.0)
    x, _ = ds[0]
    assert float(x.abs().max()) <= 3.0 + 1e-6
