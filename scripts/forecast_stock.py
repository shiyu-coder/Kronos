#!/usr/bin/env python3
"""Forecast a US stock from daily OHLCV bars with Kronos, on CPU.

The script is designed to run inside the repository's CPU Docker image:

    python scripts/forecast_stock.py --symbol META --horizon 5

It downloads unadjusted daily bars from Yahoo Finance's public chart endpoint,
feeds the last ``--lookback`` bars to Kronos, and samples several future paths.
The mean path and the 10th/50th/90th percentiles of the sampled closes are
written to CSV, JSON and a PNG chart.

This is a statistical forecast for research/experimentation, not investment
advice. A five-day forecast is a short-horizon scenario, not a guaranteed price.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence
from zoneinfo import ZoneInfo

import exchange_calendars as xcals
import matplotlib

matplotlib.use("Agg")

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from model import Kronos, KronosPredictor, KronosTokenizer  # noqa: E402


FEATURES = ["open", "high", "low", "close", "volume", "amount"]
MAX_CONTEXT = 512
TOKENIZER_ID = "NeoQuasar/Kronos-Tokenizer-base"
# Same revisions that the repository's CPU regression tests use.
TOKENIZER_REVISION = "0e0117387f39004a9016484a186a908917e22426"
MODEL_ID = "NeoQuasar/Kronos-small"
MODEL_REVISION = "901c26c1332695a2a8f243eb2f37243a37bea320"

YAHOO_HOSTS = (
    "https://query1.finance.yahoo.com",
    "https://query2.finance.yahoo.com",
)
CHART_PATH = "/v8/finance/chart/{symbol}"
USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0 Safari/537.36"
)


def positive_int(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be >= 1")
    return number


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Forecast daily close prices for a US-listed symbol with Kronos."
    )
    parser.add_argument("--symbol", default="META", help="Yahoo Finance symbol (default: META)")
    parser.add_argument(
        "--horizon",
        type=positive_int,
        default=5,
        help="Number of future trading days to forecast (default: 5)",
    )
    parser.add_argument(
        "--lookback",
        type=positive_int,
        default=400,
        help=f"Number of historical daily bars fed to Kronos; <= {MAX_CONTEXT} (default: 400)",
    )
    parser.add_argument(
        "--paths",
        type=positive_int,
        default=20,
        help="Number of sampled forecast paths; more gives steadier intervals (default: 20)",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed (default: 42)")
    parser.add_argument(
        "--temperature", type=float, default=1.0, help="Sampling temperature (default: 1.0)"
    )
    parser.add_argument(
        "--top-p", type=float, default=0.9, help="Nucleus sampling probability (default: 0.9)"
    )
    parser.add_argument(
        "--top-k", type=int, default=0, help="Top-k sampling cutoff; 0 disables it (default: 0)"
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Output directory (default: <repo>/outputs/<symbol>)",
    )
    parser.add_argument("--model-id", default=MODEL_ID, help=argparse.SUPPRESS)
    parser.add_argument("--model-revision", default=MODEL_REVISION, help=argparse.SUPPRESS)
    parser.add_argument("--tokenizer-id", default=TOKENIZER_ID, help=argparse.SUPPRESS)
    parser.add_argument(
        "--tokenizer-revision", default=TOKENIZER_REVISION, help=argparse.SUPPRESS
    )
    args = parser.parse_args(argv)

    args.symbol = args.symbol.strip().upper()
    if not args.symbol:
        parser.error("--symbol must not be empty")
    if args.lookback > MAX_CONTEXT:
        parser.error(f"--lookback must be <= {MAX_CONTEXT} for the Kronos-small context window")
    if args.paths > 200:
        parser.error("--paths must be <= 200")
    if not math.isfinite(args.temperature) or args.temperature <= 0:
        parser.error("--temperature must be > 0")
    if not (0 < args.top_p <= 1):
        parser.error("--top-p must be in (0, 1]")
    if args.top_k < 0:
        parser.error("--top-k must be >= 0")
    if args.seed < 0:
        parser.error("--seed must be >= 0")
    return args


def fetch_chart_payload(symbol: str, timeout: float = 30.0) -> dict[str, Any]:
    """Fetch about three years of daily bars from Yahoo's public chart API."""
    now = int(time.time())
    params = {
        "period1": now - 3 * 365 * 86400,
        "period2": now + 86400,
        "interval": "1d",
        "events": "div,splits",
        "includeAdjustedClose": "true",
    }
    headers = {"User-Agent": USER_AGENT, "Accept": "application/json"}
    errors: list[str] = []
    for attempt in range(2):
        for host in YAHOO_HOSTS:
            url = host + CHART_PATH.format(symbol=symbol)
            try:
                response = requests.get(url, params=params, headers=headers, timeout=timeout)
                response.raise_for_status()
                payload = response.json()
                chart = payload.get("chart", {})
                if chart.get("error"):
                    raise RuntimeError(f"Yahoo chart error: {chart['error']}")
                return payload
            except (requests.RequestException, ValueError, RuntimeError) as exc:
                errors.append(f"{host}: {exc}")
        if attempt == 0:
            time.sleep(1.5)
    raise RuntimeError("Could not fetch daily bars from Yahoo Finance:\n" + "\n".join(errors))


def parse_chart_payload(
    payload: dict[str, Any], now_utc: datetime | None = None
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Convert a Yahoo chart payload into clean, unadjusted daily OHLCV bars.

    Yahoo timestamps daily bars at the market open in UTC. They are converted
    to exchange-local dates before sorting/deduplicating. If the market is
    currently open, an incomplete same-day bar is removed.
    """
    chart = payload.get("chart", {})
    if chart.get("error"):
        raise ValueError(f"Yahoo chart error: {chart['error']}")
    results = chart.get("result") or []
    if not results:
        raise ValueError("Yahoo chart response contains no result")

    result = results[0]
    meta = result.get("meta", {})
    timestamps = result.get("timestamp") or []
    quote = (result.get("indicators", {}).get("quote") or [{}])[0]
    if not timestamps:
        raise ValueError("Yahoo chart response contains no daily bars")

    timezone_name = meta.get("exchangeTimezoneName", "America/New_York")
    exchange_tz = ZoneInfo(timezone_name)
    dates = (
        pd.to_datetime(timestamps, unit="s", utc=True)
        .tz_convert(exchange_tz)
        .normalize()
        .tz_localize(None)
    )
    data: dict[str, Any] = {"date": dates}
    for column in ("open", "high", "low", "close", "volume"):
        values = quote.get(column)
        if values is None or len(values) != len(timestamps):
            raise ValueError(f"Yahoo chart response has no complete {column!r} series")
        data[column] = pd.to_numeric(pd.Series(values), errors="coerce").to_numpy()
    frame = pd.DataFrame(data)
    frame = (
        frame.dropna(subset=["date", "open", "high", "low", "close", "volume"])
        .drop_duplicates(subset=["date"], keep="last")
        .sort_values("date")
        .reset_index(drop=True)
    )

    if now_utc is None:
        now_utc = datetime.now(timezone.utc)
    elif now_utc.tzinfo is None:
        now_utc = now_utc.replace(tzinfo=timezone.utc)
    market_state = str(meta.get("marketState", "")).upper()
    today_exchange = pd.Timestamp(now_utc).tz_convert(exchange_tz).tz_localize(None).normalize()
    if (
        not frame.empty
        and market_state in {"REGULAR", "PRE", "PREPRE"}
        and frame["date"].iloc[-1] == today_exchange
    ):
        # The current session is still forming; only completed daily bars belong
        # in the model context.
        frame = frame.iloc[:-1].reset_index(drop=True)

    if frame.empty:
        raise ValueError("No completed daily bars available")
    for column in ("open", "high", "low", "close"):
        if not (frame[column] > 0).all():
            raise ValueError(f"Non-positive {column} value in Yahoo data")
    if not (frame["volume"] >= 0).all():
        raise ValueError("Negative volume in Yahoo data")

    # Yahoo does not expose a daily dollar-turnover column. The predictor treats
    # amount as optional and fills it this way when absent; make the proxy
    # explicit so every saved input/output column is reproducible.
    frame["amount"] = frame["volume"] * frame[["open", "high", "low", "close"]].mean(axis=1)
    frame = frame[["date", *FEATURES]]
    return frame, meta


def next_trading_days(
    last_date: pd.Timestamp | datetime | str, horizon: int, calendar_name: str = "XNYS"
) -> pd.DatetimeIndex:
    """Return the next ``horizon`` XNYS sessions after ``last_date``.

    XNYS is also used for Nasdaq-listed equities because both exchanges share
    the same regular trading holidays. The returned index is tz-naive, matching
    the timestamp format of the historical bars.
    """
    last = pd.Timestamp(last_date).normalize()
    calendar = xcals.get_calendar(calendar_name)
    start = last + pd.Timedelta(days=1)
    # Generous window: weekends plus exchange holidays (for example Christmas
    # and New Year's Day can both fall close together).
    end = start + pd.Timedelta(days=max(30, horizon * 3))
    sessions = calendar.sessions_in_range(start, end)
    if len(sessions) < horizon:
        raise ValueError(f"Could not find {horizon} sessions after {last.date()}")
    return pd.DatetimeIndex(sessions[:horizon]).tz_localize(None).normalize()


def make_context(
    history: pd.DataFrame, lookback: int, max_context: int = MAX_CONTEXT
) -> pd.DataFrame:
    if lookback > max_context:
        raise ValueError(f"lookback {lookback} exceeds max_context {max_context}")
    if len(history) < lookback:
        raise ValueError(
            f"Need {lookback} daily bars but only {len(history)} completed bars were returned"
        )
    context = history.iloc[-lookback:].copy().reset_index(drop=True)
    values = context[FEATURES].to_numpy(dtype=np.float64)
    if not np.isfinite(values).all():
        raise ValueError("Model input contains NaN or infinite values")
    if not context["date"].is_monotonic_increasing or context["date"].duplicated().any():
        raise ValueError("Historical dates must be unique and increasing")
    return context


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def load_predictor(args: argparse.Namespace) -> KronosPredictor:
    print(f"Loading tokenizer {args.tokenizer_id} (revision {args.tokenizer_revision[:12]})...")
    tokenizer = KronosTokenizer.from_pretrained(
        args.tokenizer_id, revision=args.tokenizer_revision
    )
    print(f"Loading model {args.model_id} (revision {args.model_revision[:12]})...")
    model = Kronos.from_pretrained(args.model_id, revision=args.model_revision)
    tokenizer.eval()
    model.eval()
    return KronosPredictor(model, tokenizer, device="cpu", max_context=MAX_CONTEXT)


def sample_paths(
    predictor: KronosPredictor,
    context: pd.DataFrame,
    future_dates: pd.DatetimeIndex,
    args: argparse.Namespace,
) -> np.ndarray:
    """Run independent stochastic rollouts; shape is (paths, horizon, features)."""
    scenarios: list[np.ndarray] = []
    x_features = context[FEATURES].astype(np.float64)
    x_timestamp = pd.Series(context["date"])
    y_timestamp = pd.Series(future_dates)
    for path_index in range(args.paths):
        set_seed(args.seed + path_index)
        with torch.no_grad():
            prediction = predictor.predict(
                df=x_features,
                x_timestamp=x_timestamp,
                y_timestamp=y_timestamp,
                pred_len=args.horizon,
                T=args.temperature,
                top_k=args.top_k,
                top_p=args.top_p,
                sample_count=1,
                verbose=False,
            )
        values = prediction[FEATURES].to_numpy(dtype=np.float64)
        if values.shape != (args.horizon, len(FEATURES)):
            raise RuntimeError(f"Unexpected forecast shape: {values.shape}")
        if not np.isfinite(values).all():
            raise RuntimeError("Kronos returned a non-finite forecast")
        scenarios.append(values)
        if (path_index + 1) % max(1, args.paths // 5) == 0 or path_index + 1 == args.paths:
            print(f"  sampled {path_index + 1}/{args.paths} paths", flush=True)
    return np.stack(scenarios, axis=0)


def build_outputs(
    scenarios: np.ndarray,
    future_dates: pd.DatetimeIndex,
    args: argparse.Namespace,
    context: pd.DataFrame,
    meta: dict[str, Any],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build the mean forecast table and the long-form scenario table."""
    mean = scenarios.mean(axis=0)
    close_draws = scenarios[:, :, FEATURES.index("close")]
    forecast = pd.DataFrame(mean, columns=FEATURES)
    forecast.insert(0, "date", future_dates)
    forecast["close_p10"] = np.percentile(close_draws, 10, axis=0)
    forecast["close_p50"] = np.percentile(close_draws, 50, axis=0)
    forecast["close_p90"] = np.percentile(close_draws, 90, axis=0)
    forecast["close_min"] = close_draws.min(axis=0)
    forecast["close_max"] = close_draws.max(axis=0)
    forecast["close_std"] = close_draws.std(axis=0)
    last_close = float(context["close"].iloc[-1])
    forecast["change_pct_vs_last_close"] = (forecast["close"] / last_close - 1.0) * 100.0

    long_frames = []
    for path_index, values in enumerate(scenarios, start=1):
        frame = pd.DataFrame(values, columns=FEATURES)
        frame.insert(0, "date", future_dates)
        frame.insert(0, "path", path_index)
        long_frames.append(frame)
    scenario_frame = pd.concat(long_frames, ignore_index=True)
    return forecast, scenario_frame


def plot_forecast(
    context: pd.DataFrame,
    forecast: pd.DataFrame,
    path: Path,
    symbol: str,
    horizon: int,
    paths: int,
) -> None:
    hist = context.tail(min(len(context), 120)).copy()
    hist_dates = pd.to_datetime(hist["date"])
    forecast_dates = pd.to_datetime(forecast["date"])
    last_close = float(context["close"].iloc[-1])
    last_date = pd.Timestamp(context["date"].iloc[-1])

    fig, ax = plt.subplots(figsize=(12, 6.5))
    ax.plot(
        hist_dates,
        hist["close"],
        color="#1f4e79",
        linewidth=1.8,
        label="Historical close",
    )
    ax.fill_between(
        forecast_dates,
        forecast["close_p10"],
        forecast["close_p90"],
        color="#d95f02",
        alpha=0.18,
        label=f"{paths}-path 10th-90th percentile",
    )
    ax.plot(
        forecast_dates,
        forecast["close"],
        color="#d95f02",
        linewidth=2.0,
        linestyle="--",
        marker="o",
        markersize=5,
        label="Forecast mean close",
    )
    ax.axvline(last_date, color="#666666", linestyle=":", linewidth=1.2)
    ax.annotate(
        f"Last actual close {last_date.date()}: {last_close:.2f}",
        xy=(last_date, last_close),
        xytext=(-185, 22),
        textcoords="offset points",
        fontsize=9,
        color="#333333",
    )
    ax.set_title(
        f"{symbol} daily close: Kronos-small forecast for the next {horizon} trading days",
        fontsize=13,
        fontweight="bold",
        loc="left",
    )
    ax.set_xlabel("Date")
    ax.set_ylabel("Price (USD, unadjusted close)")
    ax.grid(True, alpha=0.25)
    ax.legend(loc="upper left", frameon=False)
    ax.xaxis.set_major_locator(mdates.AutoDateLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m-%d"))
    fig.autofmt_xdate(rotation=30, ha="right")
    fig.tight_layout()
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def write_summary(
    path: Path,
    forecast: pd.DataFrame,
    args: argparse.Namespace,
    meta: dict[str, Any],
    context: pd.DataFrame,
    total_rows: int,
    elapsed_seconds: float,
) -> None:
    last_close = float(context["close"].iloc[-1])
    forecast_rows = []
    for _, row in forecast.iterrows():
        forecast_rows.append(
            {
                "date": row["date"].strftime("%Y-%m-%d"),
                "open_mean": float(row["open"]),
                "high_mean": float(row["high"]),
                "low_mean": float(row["low"]),
                "close_mean": float(row["close"]),
                "volume_mean": float(row["volume"]),
                "amount_mean_proxy": float(row["amount"]),
                "close_p10": float(row["close_p10"]),
                "close_p50": float(row["close_p50"]),
                "close_p90": float(row["close_p90"]),
                "close_min": float(row["close_min"]),
                "close_max": float(row["close_max"]),
                "change_pct_vs_last_close": float(row["change_pct_vs_last_close"]),
            }
        )
    summary = {
        "symbol": args.symbol,
        "exchange": meta.get("exchangeName"),
        "currency": meta.get("currency", "USD"),
        "data_source": "Yahoo Finance public chart API (daily interval)",
        "price_adjustment": "unadjusted OHLC; volume as reported by Yahoo",
        "amount_proxy": "volume * mean(open, high, low, close); Yahoo has no daily amount field",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "historical_bars_fetched": total_rows,
        "context_bars_used": len(context),
        "context_first_date": context["date"].iloc[0].strftime("%Y-%m-%d"),
        "last_historical_date": context["date"].iloc[-1].strftime("%Y-%m-%d"),
        "last_close": last_close,
        "forecast_horizon_trading_days": args.horizon,
        "exchange_calendar": "XNYS",
        "model": {
            "id": args.model_id,
            "revision": args.model_revision,
            "tokenizer_id": args.tokenizer_id,
            "tokenizer_revision": args.tokenizer_revision,
            "max_context": MAX_CONTEXT,
            "device": "cpu",
            "dtype": "float32 model, float64 analysis",
        },
        "sampling": {
            "paths": args.paths,
            "seed": args.seed,
            "temperature": args.temperature,
            "top_p": args.top_p,
            "top_k": args.top_k,
            "sample_count_per_path": 1,
            "path_interval": "10th-90th percentiles of the sampled close paths",
        },
        "forecast": forecast_rows,
        "elapsed_seconds": round(elapsed_seconds, 3),
        "note": (
            "Research/experimentation only; not investment advice. "
            "Sampled intervals describe model uncertainty, not a guarantee."
        ),
    }
    path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    started = time.perf_counter()
    safe_symbol = re.sub(r"[^A-Za-z0-9._-]+", "_", args.symbol).strip("._") or "symbol"
    output_dir = args.output_dir or (PROJECT_ROOT / "outputs" / safe_symbol.lower())
    output_dir = output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Fetching daily bars for {args.symbol} from Yahoo Finance...")
    payload = fetch_chart_payload(args.symbol)
    history, meta = parse_chart_payload(payload)
    print(
        f"  {len(history)} completed bars: "
        f"{history['date'].iloc[0].date()} -> {history['date'].iloc[-1].date()}"
    )
    context = make_context(history, args.lookback)
    future_dates = next_trading_days(context["date"].iloc[-1], args.horizon)

    print(f"Loading Kronos tokenizer and model on CPU (threads={torch.get_num_threads()})...")
    predictor = load_predictor(args)
    print(
        f"Sampling {args.paths} paths for {args.horizon} trading days after "
        f"{context['date'].iloc[-1].date()} (seed={args.seed})..."
    )
    scenarios = sample_paths(predictor, context, future_dates, args)
    forecast, scenario_frame = build_outputs(scenarios, future_dates, args, context, meta)

    forecast_path = output_dir / "forecast.csv"
    scenarios_path = output_dir / "scenarios.csv"
    history_path = output_dir / "history.csv"
    summary_path = output_dir / "summary.json"
    chart_path = output_dir / "forecast.png"

    forecast.to_csv(forecast_path, index=False, date_format="%Y-%m-%d")
    scenario_frame.to_csv(scenarios_path, index=False, date_format="%Y-%m-%d")
    history_used = context.copy()
    history_used.to_csv(history_path, index=False, date_format="%Y-%m-%d")
    plot_forecast(context, forecast, chart_path, args.symbol, args.horizon, args.paths)
    elapsed = time.perf_counter() - started
    write_summary(
        summary_path,
        forecast,
        args,
        meta,
        context,
        len(history),
        elapsed,
    )

    last_date = context["date"].iloc[-1]
    last_close = float(context["close"].iloc[-1])
    print()
    print(f"Kronos-small forecast for {args.symbol} (last completed bar: {last_date.date()})")
    print(f"Last actual close: {last_close:.2f} {meta.get('currency', 'USD')}")
    print(
        f"{'Date':<12} {'Close mean':>11} {'P10':>9} {'P50':>9} {'P90':>9} {'Change vs last':>15}"
    )
    for _, row in forecast.iterrows():
        print(
            f"{row['date'].strftime('%Y-%m-%d'):<12} "
            f"{row['close']:>11.2f} "
            f"{row['close_p10']:>9.2f} "
            f"{row['close_p50']:>9.2f} "
            f"{row['close_p90']:>9.2f} "
            f"{row['change_pct_vs_last_close']:>+14.2f}%"
        )
    print()
    print(f"Outputs ({elapsed:.1f}s):")
    for path in (forecast_path, scenarios_path, history_path, summary_path, chart_path):
        print(f"  {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
