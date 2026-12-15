"""Offline tests for the webui /api/predict request validation.

Uses Flask's test client, so no server is started, no port is bound and no model is
loaded. The length guard runs before the model-availability check, so these exercise
the real code path without a checkpoint.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "webui"))

flask = pytest.importorskip("flask", reason="webui tests need flask")


@pytest.fixture
def client():
    import app as webui_app
    webui_app.app.config.update(TESTING=True)
    return webui_app.app.test_client()


def write_csv(path, n_rows, duplicate_first_timestamp=False, nan_rows=0):
    ts = list(pd.date_range("2024-01-01 09:30", periods=n_rows, freq="5min"))
    if duplicate_first_timestamp and n_rows > 1:
        ts[1] = ts[0]
    close = np.linspace(100.0, 110.0, n_rows)
    df = pd.DataFrame({
        "timestamps": ts,
        "open": close, "high": close * 1.001, "low": close * 0.999, "close": close,
        "volume": np.full(n_rows, 1000.0), "amount": close * 1000.0,
    })
    for i in range(nan_rows):
        df.loc[i, "volume"] = np.nan
    df.to_csv(path, index=False)
    return str(path)


def test_short_file_is_rejected_before_inference(client, tmp_path):
    """A file with lookback rows but fewer than lookback + pred_len must be rejected.

    It used to pass the `len(df) < lookback` guard and then fail inside the model,
    because y_timestamp came out shorter than pred_len.
    """
    csv = write_csv(tmp_path / "short.csv", n_rows=120)
    resp = client.post("/api/predict", json={"file_path": csv, "lookback": 100, "pred_len": 50})
    assert resp.status_code == 400
    assert "at least 150" in resp.get_json()["error"]


def test_exactly_enough_rows_passes_the_length_guard(client, tmp_path):
    """The boundary case must not be rejected: lookback + pred_len rows is enough."""
    csv = write_csv(tmp_path / "exact.csv", n_rows=150)
    resp = client.post("/api/predict", json={"file_path": csv, "lookback": 100, "pred_len": 50})
    body = resp.get_json()
    # No model is loaded in this process, so the request must get past the length guard
    # and stop at the model check instead.
    assert "Insufficient data length" not in body.get("error", "")


def test_dropna_leaves_a_contiguous_index(tmp_path):
    """load_data_file must not leave index holes, which desynchronise labels from positions."""
    import app as webui_app
    csv = write_csv(tmp_path / "nan.csv", n_rows=200, nan_rows=5)
    df, error = webui_app.load_data_file(csv)
    assert error is None
    assert len(df) == 195
    assert list(df.index) == list(range(len(df))), "index must be a gapless RangeIndex"
    # The property that actually matters downstream: label lookup and position agree.
    assert df.index[0] == 0 and df.index[-1] == len(df) - 1


def test_duplicate_leading_timestamps_do_not_break_loading(tmp_path):
    """A zero first interval used to be used as a pd.date_range freq and raise."""
    import app as webui_app
    csv = write_csv(tmp_path / "dup.csv", n_rows=200, duplicate_first_timestamp=True)
    df, error = webui_app.load_data_file(csv)
    assert error is None
    assert df["timestamps"].iloc[1] - df["timestamps"].iloc[0] == pd.Timedelta(0)
