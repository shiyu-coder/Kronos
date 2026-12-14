"""Fetch XAU/USD OHLCV candles for the multi-timeframe Kronos pipeline.

Primary source : Twelve Data spot XAU/USD (needs TWELVEDATA_API_KEY).
Fallback source: Yahoo Finance via yfinance, COMEX gold futures GC=F
                 (5m and 1h native, 4h resampled from 1h).

Note: GC=F is the front-month *future*, so its price sits a few dollars to a
few tens of dollars above spot. Ranges and direction are comparable; the
absolute level is not exactly spot.

Every frame returned has exactly these columns, oldest first, timestamps in
naive UTC, with the still-forming candle removed:
    ['timestamps', 'open', 'high', 'low', 'close', 'volume']

CLI:
    .venv/bin/python fetch_xauusd.py --interval 1h --bars 400
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.parse
import urllib.request

import pandas as pd

COLUMNS = ["timestamps", "open", "high", "low", "close", "volume"]
INTERVALS = ("5min", "1h", "4h")
FREQ = {"5min": pd.Timedelta(minutes=5), "1h": pd.Timedelta(hours=1), "4h": pd.Timedelta(hours=4)}

TWELVEDATA_URL = "https://api.twelvedata.com/time_series"
TWELVEDATA_SYMBOL = "XAU/USD"
TWELVEDATA_MAX_BARS = 5000

YF_TICKER = "GC=F"
# interval -> (yfinance interval, yfinance period, resample rule or None)
YF_PLAN = {
    "5min": ("5m", "60d", None),
    "1h": ("1h", "730d", None),
    "4h": ("1h", "730d", "4h"),
}


def _finalize(df: pd.DataFrame, interval: str, bars: int | None) -> pd.DataFrame:
    """Normalise to COLUMNS, drop the in-progress candle, keep the last `bars` rows."""
    df = df[COLUMNS].copy()
    df["timestamps"] = pd.to_datetime(df["timestamps"])
    for col in COLUMNS[1:]:
        df[col] = pd.to_numeric(df[col], errors="coerce").astype("float64")
    df["volume"] = df["volume"].fillna(0.0)
    df = df.dropna(subset=["open", "high", "low", "close"])
    df = df.drop_duplicates("timestamps", keep="last").sort_values("timestamps")

    # A candle stamped t covers [t, t + freq). Drop it if that window has not closed.
    now_utc = pd.Timestamp.now(tz="UTC").tz_localize(None)
    df = df[df["timestamps"] + FREQ[interval] <= now_utc]

    if bars is not None:
        df = df.tail(bars)
    return df.reset_index(drop=True)


def fetch_twelvedata(interval: str, bars: int, api_key: str) -> pd.DataFrame:
    # +2 so that dropping the forming candle still leaves `bars` complete ones.
    params = {
        "symbol": TWELVEDATA_SYMBOL,
        "interval": interval,
        "outputsize": min(bars + 2, TWELVEDATA_MAX_BARS),
        "timezone": "UTC",
        "order": "ASC",
        "apikey": api_key,
    }
    url = f"{TWELVEDATA_URL}?{urllib.parse.urlencode(params)}"
    with urllib.request.urlopen(url, timeout=30) as resp:
        payload = json.load(resp)
    if payload.get("status") != "ok" or "values" not in payload:
        raise RuntimeError(f"Twelve Data error: {payload.get('message', payload)}")

    df = pd.DataFrame(payload["values"]).rename(columns={"datetime": "timestamps"})
    if "volume" not in df.columns:  # spot FX/metals carry no volume on Twelve Data
        df["volume"] = 0.0
    return _finalize(df, interval, bars)


def fetch_yfinance(interval: str, bars: int) -> pd.DataFrame:
    import yfinance as yf

    yf_interval, period, rule = YF_PLAN[interval]
    raw = yf.download(YF_TICKER, period=period, interval=yf_interval,
                      auto_adjust=False, progress=False, threads=False)
    if raw is None or raw.empty:
        raise RuntimeError(f"yfinance returned no data for {YF_TICKER} {yf_interval}")
    if isinstance(raw.columns, pd.MultiIndex):  # newer yfinance: (field, ticker)
        raw.columns = raw.columns.get_level_values(0)

    df = raw.rename(columns=str.lower)[["open", "high", "low", "close", "volume"]]
    idx = pd.DatetimeIndex(df.index)
    df.index = idx.tz_convert("UTC").tz_localize(None) if idx.tz is not None else idx

    if rule is not None:
        df = df.resample(rule, label="left", closed="left").agg(
            {"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}
        ).dropna(subset=["open", "high", "low", "close"])

    df = df.rename_axis("timestamps").reset_index()
    return _finalize(df, interval, bars)


def fetch_xauusd(interval: str, bars: int, verbose: bool = True) -> tuple[pd.DataFrame, str]:
    """Return (frame, source label). Uses Twelve Data if TWELVEDATA_API_KEY is set."""
    if interval not in INTERVALS:
        raise ValueError(f"interval must be one of {INTERVALS}, got {interval!r}")

    api_key = os.environ.get("TWELVEDATA_API_KEY", "").strip()
    if api_key:
        try:
            return fetch_twelvedata(interval, bars, api_key), f"Twelve Data {TWELVEDATA_SYMBOL} (spot)"
        except Exception as exc:  # network, quota, bad key
            if verbose:
                print(f"[fetch] Twelve Data failed for {interval} ({exc}); falling back to yfinance",
                      file=sys.stderr)
    elif verbose:
        print("[fetch] TWELVEDATA_API_KEY not set; using yfinance GC=F", file=sys.stderr)

    return fetch_yfinance(interval, bars), f"Yahoo {YF_TICKER} (futures proxy)"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--interval", choices=INTERVALS, default="1h")
    ap.add_argument("--bars", type=int, default=400)
    ap.add_argument("--out", help="optional CSV path")
    args = ap.parse_args()

    df, source = fetch_xauusd(args.interval, args.bars)
    print(f"source={source} interval={args.interval} rows={len(df)} "
          f"from={df['timestamps'].iloc[0]} to={df['timestamps'].iloc[-1]} (UTC)")
    print(df.tail().to_string(index=False))
    if args.out:
        df.to_csv(args.out, index=False)
        print(f"saved {args.out}")


if __name__ == "__main__":
    main()
