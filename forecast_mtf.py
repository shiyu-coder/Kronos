"""Multi-timeframe Kronos Monte Carlo forecast for XAU/USD.

    .venv/bin/python forecast_mtf.py                 # Markdown summary
    .venv/bin/python forecast_mtf.py --json out.json # also write machine-readable results

Timeframes (30 sample paths each, T=1.0, top_p=0.9):
    4H  Kronos-small  lookback 300   horizon 12 bars (48h)
    1H  Kronos-small  lookback 400   horizon 24 bars (24h)
    5m  Kronos-mini   lookback 1200  horizon 36 bars (3h)

Why predict_batch instead of predict(sample_count=30): KronosPredictor.predict
averages its samples into one mean path before returning, which hides the spread.
Feeding 30 copies of the same history with sample_count=1 returns 30 independent
paths in a single batched pass, so percentiles are real path percentiles.

Statistics, all in USD:
    Current Spot   latest completed 5m close (freshest price we have)
    Median Target  median of the 30 paths' final close
    P10 / P90      10th / 90th percentile of the final close
    Expected Range P90 - P10
    Path Low P10   10th percentile of each path's lowest low over the horizon
    Path High P90  90th percentile of each path's highest high over the horizon
    P(up)          share of paths whose final close is above spot
    Bias           Bullish / Bearish if (median - spot) exceeds 15% of the
                   half-range (P90 - P10)/2, otherwise Neutral

Research tool only, not trading advice. Candlestick models cannot see news.
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict, dataclass
from datetime import datetime, time, timedelta
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import torch

from fetch_xauusd import FREQ, fetch_xauusd
from model import Kronos, KronosPredictor, KronosTokenizer

SAMPLE_COUNT = 30
TEMPERATURE = 1.0
TOP_P = 0.9
NEUTRAL_EDGE = 0.15  # |median - spot| / half-range below this => Neutral

MODELS = {
    # name: (tokenizer repo, max_context)
    "NeoQuasar/Kronos-small": ("NeoQuasar/Kronos-Tokenizer-base", 512),
    "NeoQuasar/Kronos-mini": ("NeoQuasar/Kronos-Tokenizer-2k", 2048),
}


@dataclass(frozen=True)
class Timeframe:
    label: str
    interval: str
    model: str
    lookback: int
    pred_len: int


TIMEFRAMES = (
    Timeframe("4H", "4h", "NeoQuasar/Kronos-small", 300, 12),
    Timeframe("1H", "1h", "NeoQuasar/Kronos-small", 400, 24),
    Timeframe("5m", "5min", "NeoQuasar/Kronos-mini", 1200, 36),
)

IST = ZoneInfo("Asia/Kolkata")
LONDON = ZoneInfo("Europe/London")
NEW_YORK = ZoneInfo("America/New_York")


# --------------------------------------------------------------------------- models

_predictors: dict[str, KronosPredictor] = {}


def get_predictor(model_name: str, device: str | None) -> KronosPredictor:
    """Load each model once; 4H and 1H share Kronos-small."""
    if model_name not in _predictors:
        tok_name, max_context = MODELS[model_name]
        tokenizer = KronosTokenizer.from_pretrained(tok_name)
        model = Kronos.from_pretrained(model_name)
        tokenizer.eval()
        model.eval()
        _predictors[model_name] = KronosPredictor(model, tokenizer, device=device, max_context=max_context)
    return _predictors[model_name]


# --------------------------------------------------------------------------- time

def gold_market_open(ts: pd.Timestamp) -> bool:
    """Rough XAU/USD trading week in UTC: Sun 22:00 -> Fri 22:00."""
    wd, hr = ts.weekday(), ts.hour
    if wd == 5:
        return False
    if wd == 4 and hr >= 22:
        return False
    if wd == 6 and hr < 22:
        return False
    return True


def future_timestamps(last_ts: pd.Timestamp, interval: str, n: int) -> pd.Series:
    """Next n bar timestamps after last_ts, skipping the weekend close."""
    step, out, ts = FREQ[interval], [], last_ts
    while len(out) < n:
        ts = ts + step
        if gold_market_open(ts):
            out.append(ts)
    return pd.Series(pd.DatetimeIndex(out), name="timestamps")


# --------------------------------------------------------------------------- forecast

@dataclass
class TFResult:
    timeframe: str
    model: str
    source: str
    last_bar_utc: str
    horizon_end_utc: str
    horizon: str
    anchor_close: float
    spot: float
    median: float
    p10: float
    p90: float
    expected_range: float
    path_low_p10: float
    path_high_p90: float
    prob_up: float
    edge: float
    bias: str


def classify_bias(spot: float, median: float, p10: float, p90: float) -> tuple[float, str]:
    half_range = max((p90 - p10) / 2.0, 1e-9)
    edge = (median - spot) / half_range
    if edge >= NEUTRAL_EDGE:
        return edge, "Bullish"
    if edge <= -NEUTRAL_EDGE:
        return edge, "Bearish"
    return edge, "Neutral"


def run_timeframe(tf: Timeframe, df: pd.DataFrame, source: str, spot: float,
                  device: str | None) -> TFResult:
    if len(df) < tf.lookback:
        raise RuntimeError(f"{tf.label}: need {tf.lookback} bars, got {len(df)}")
    hist = df.tail(tf.lookback).reset_index(drop=True)
    x_df = hist[["open", "high", "low", "close", "volume"]]
    x_ts = hist["timestamps"]
    y_ts = future_timestamps(x_ts.iloc[-1], tf.interval, tf.pred_len)

    predictor = get_predictor(tf.model, device)
    paths = predictor.predict_batch(
        df_list=[x_df] * SAMPLE_COUNT,
        x_timestamp_list=[x_ts] * SAMPLE_COUNT,
        y_timestamp_list=[y_ts] * SAMPLE_COUNT,
        pred_len=tf.pred_len,
        T=TEMPERATURE,
        top_p=TOP_P,
        sample_count=1,
        verbose=False,
    )

    final_close = np.array([p["close"].iloc[-1] for p in paths])
    path_low = np.array([p["low"].min() for p in paths])
    path_high = np.array([p["high"].max() for p in paths])

    median = float(np.median(final_close))
    p10, p90 = (float(v) for v in np.percentile(final_close, [10, 90]))
    edge, bias = classify_bias(spot, median, p10, p90)

    step = FREQ[tf.interval] * tf.pred_len
    hours = step.total_seconds() / 3600
    return TFResult(
        timeframe=tf.label,
        model=tf.model.split("/")[-1],
        source=source,
        last_bar_utc=str(x_ts.iloc[-1]),
        horizon_end_utc=str(y_ts.iloc[-1]),
        horizon=f"{tf.pred_len} bars (~{hours:g}h)",
        anchor_close=float(hist["close"].iloc[-1]),
        spot=spot,
        median=median,
        p10=p10,
        p90=p90,
        expected_range=p90 - p10,
        path_low_p10=float(np.percentile(path_low, 10)),
        path_high_p90=float(np.percentile(path_high, 90)),
        prob_up=float((final_close > spot).mean()),
        edge=float(edge),
        bias=bias,
    )


# --------------------------------------------------------------------------- sessions / news

def _local_window_utc(day: datetime, tz: ZoneInfo, start: time, end: time) -> tuple[datetime, datetime]:
    d = day.astimezone(IST).date()  # same calendar day for every market, as the user sees it
    s = datetime.combine(d, start, tz).astimezone(ZoneInfo("UTC"))
    e = datetime.combine(d, end, tz).astimezone(ZoneInfo("UTC"))
    return s, e


def session_context(now_utc: datetime) -> dict:
    """London 08:00-17:00 London time, New York 08:00-17:00 NY time, DST-aware."""
    lon_s, lon_e = _local_window_utc(now_utc, LONDON, time(8), time(17))
    ny_s, ny_e = _local_window_utc(now_utc, NEW_YORK, time(8), time(17))
    ov_s, ov_e = max(lon_s, ny_s), min(lon_e, ny_e)
    fmt = lambda t: t.astimezone(IST).strftime("%H:%M")  # noqa: E731

    in_overlap = ov_s <= now_utc < ov_e
    in_london = lon_s <= now_utc < lon_e
    in_ny = ny_s <= now_utc < ny_e
    if not gold_market_open(pd.Timestamp(now_utc).tz_convert(None)):
        session = "Market closed"
    elif in_overlap:
        session = "London-NY overlap"
    elif in_london:
        session = "London"
    elif in_ny:
        session = "New York"
    else:
        session = "Asia / off-hours"

    pre_london = lon_s - timedelta(hours=1) <= now_utc < lon_s + timedelta(hours=1)
    return {
        "now_ist": now_utc.astimezone(IST).strftime("%a %d %b %Y %H:%M IST"),
        "session": session,
        "in_overlap": in_overlap,
        "near_london_open": pre_london,
        "london_open_ist": fmt(lon_s),
        "overlap_ist": f"{fmt(ov_s)}-{fmt(ov_e)}",
        "market_open": gold_market_open(pd.Timestamp(now_utc).tz_convert(None)),
    }


# Fallback only: the usual US release slots (ET). The /kronos-gold command checks
# the real economic calendar; this just flags the clock times worth double-checking.
US_RELEASE_SLOTS_ET = [(time(8, 30), "08:30 ET data slot (CPI / PPI / NFP / jobless claims / retail sales)"),
                       (time(10, 0), "10:00 ET data slot (ISM / JOLTS / sentiment)"),
                       (time(14, 0), "14:00 ET FOMC statement slot (Wed)"),
                       (time(14, 30), "14:30 ET FOMC press conference slot (Wed)")]


def news_slot_warnings(now_utc: datetime, window_min: int = 15, lookahead_min: int = 180) -> list[str]:
    now_ny = now_utc.astimezone(NEW_YORK)
    if now_ny.weekday() >= 5:
        return []
    out = []
    for t, label in US_RELEASE_SLOTS_ET:
        if t.hour == 14 and now_ny.weekday() != 2:
            continue
        slot = datetime.combine(now_ny.date(), t, NEW_YORK)
        delta = (slot - now_ny).total_seconds() / 60
        if -window_min <= delta <= window_min:
            out.append(f"INSIDE +/-{window_min} min of {label} (at {slot.astimezone(IST):%H:%M} IST)")
        elif window_min < delta <= lookahead_min:
            out.append(f"Upcoming in {delta:.0f} min: {label} (at {slot.astimezone(IST):%H:%M} IST)")
    return out


# --------------------------------------------------------------------------- report

def fmt_usd(v: float) -> str:
    return f"${v:,.2f}"


def render_markdown(results: list[TFResult], ctx: dict, news: list[str]) -> str:
    spot = results[-1].spot
    lines = [
        "## XAU/USD Kronos multi-timeframe forecast",
        "",
        f"- **Run time:** {ctx['now_ist']}",
        f"- **Current spot price:** {fmt_usd(spot)}  (latest closed 5m bar)",
        f"- **Data:** {results[0].source}",
        f"- **Sampling:** {SAMPLE_COUNT} paths per timeframe, T={TEMPERATURE}, top_p={TOP_P}",
        "",
        "| TF | Model | Horizon | Current Spot | Median Target | P10 | P90 | Expected Range ($) | P(up) | Bias |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in results:
        lines.append(
            f"| {r.timeframe} | {r.model} | {r.horizon} | {fmt_usd(r.spot)} | {fmt_usd(r.median)} "
            f"| {fmt_usd(r.p10)} | {fmt_usd(r.p90)} | {fmt_usd(r.expected_range)} "
            f"| {r.prob_up:.0%} | **{r.bias}** |"
        )
    lines += [
        "",
        "Path extremes over each horizon (how far price may travel before the end):",
        "",
        "| TF | Path Low P10 | Path High P90 | Last bar (UTC) | Horizon ends (UTC) |",
        "|---|---|---|---|---|",
    ]
    for r in results:
        lines.append(f"| {r.timeframe} | {fmt_usd(r.path_low_p10)} | {fmt_usd(r.path_high_p90)} "
                     f"| {r.last_bar_utc} | {r.horizon_end_utc} |")

    by_tf = {r.timeframe: r for r in results}
    h4, h1, m5 = by_tf["4H"], by_tf["1H"], by_tf["5m"]
    aligned = h4.bias == h1.bias and h4.bias != "Neutral"
    lines += ["", "### Alignment and entry zone", ""]
    if aligned and h4.bias == "Bullish":
        lines += ["- 4H and 1H **agree: Bullish**.",
                  f"- 5m long limit zone: {fmt_usd(m5.p10)} (P10 close) down to {fmt_usd(m5.path_low_p10)} (P10 path low).",
                  f"- Invalidation: below the 1H P10 {fmt_usd(h1.p10)}."]
    elif aligned and h4.bias == "Bearish":
        lines += ["- 4H and 1H **agree: Bearish**.",
                  f"- 5m short limit zone: {fmt_usd(m5.p90)} (P90 close) up to {fmt_usd(m5.path_high_p90)} (P90 path high).",
                  f"- Invalidation: above the 1H P90 {fmt_usd(h1.p90)}."]
    else:
        lines += [f"- 4H is **{h4.bias}**, 1H is **{h1.bias}**: no alignment, no 5m entry signal."]

    lines += ["", "### Session and news", "",
              f"- Session now: **{ctx['session']}**. London open {ctx['london_open_ist']} IST, "
              f"London-NY overlap {ctx['overlap_ist']} IST today."]
    if not ctx["market_open"]:
        lines.append("- Gold market is **closed** (weekend). Forecast starts from Friday's close.")
    elif not ctx["in_overlap"]:
        lines.append("- WARNING: outside the London-NY overlap; follow-through is usually weaker.")
    for w in news:
        lines.append(f"- WARNING: {w}. Check the calendar.")
    lines += ["", "_Model output, not trading advice. Kronos cannot anticipate news shocks._"]
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--json", metavar="PATH", help="also write results as JSON")
    ap.add_argument("--device", default=None, help="cpu, cuda:0, mps (default: auto)")
    ap.add_argument("--seed", type=int, default=None, help="fix the random seed for repeatable paths")
    args = ap.parse_args()

    if args.seed is not None:
        torch.manual_seed(args.seed)
        np.random.seed(args.seed)

    frames = {}
    for tf in TIMEFRAMES:
        frames[tf.label] = fetch_xauusd(tf.interval, tf.lookback)
    spot = float(frames["5m"][0]["close"].iloc[-1])

    results = []
    for tf in TIMEFRAMES:
        df, source = frames[tf.label]
        print(f"[forecast] {tf.label}: {tf.model} lookback={len(df)} pred_len={tf.pred_len} x{SAMPLE_COUNT}",
              file=sys.stderr)
        results.append(run_timeframe(tf, df, source, spot, args.device))

    now_utc = datetime.now(ZoneInfo("UTC"))
    ctx = session_context(now_utc)
    news = news_slot_warnings(now_utc)
    print(render_markdown(results, ctx, news))

    if args.json:
        with open(args.json, "w") as fh:
            json.dump({"session": ctx, "news_slot_warnings": news,
                       "results": [asdict(r) for r in results]}, fh, indent=2)
        print(f"\n[forecast] wrote {args.json}", file=sys.stderr)


if __name__ == "__main__":
    main()
