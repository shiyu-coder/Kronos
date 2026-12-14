# Kronos (local fork) – notes for Claude

Kronos is a foundation model for financial candlesticks (`model/kronos.py`: `KronosTokenizer`, `Kronos`, `KronosPredictor`). This fork adds a multi-timeframe XAU/USD pipeline on top.

## Environment

- Python 3.12 virtualenv at `.venv`. Always call `.venv/bin/python` / `.venv/bin/pip` directly.
- Dependencies: `requirements.txt` plus `yfinance`.
- Model weights download from Hugging Face on first run (`NeoQuasar/Kronos-small`, `NeoQuasar/Kronos-mini`, `NeoQuasar/Kronos-Tokenizer-base`, `NeoQuasar/Kronos-Tokenizer-2k`) and are cached in `~/.cache/huggingface`.
- `TWELVEDATA_API_KEY` (optional, environment variable, never committed): with it, data is spot `XAU/USD` from Twelve Data; without it, Yahoo `GC=F` futures, which sit a few dollars above spot.

## Files

- `fetch_xauusd.py` – `fetch_xauusd(interval, bars) -> (df, source)`. Intervals `5min`, `1h`, `4h`. Columns exactly `['timestamps','open','high','low','close','volume']`, naive UTC, oldest first, forming candle dropped.
- `forecast_mtf.py` – 30 Monte Carlo paths per timeframe (T=1.0, top_p=0.9):
  4H Kronos-small lookback 300 / 12 bars, 1H Kronos-small 400 / 24, 5m Kronos-mini 1200 / 36. `--json PATH` writes results, `--seed N` makes runs repeatable, `--device` overrides auto-detect.
- `.claude/commands/kronos-gold.md` – the `/kronos-gold` command.

Implementation note: `KronosPredictor.predict(sample_count=N)` returns the **mean** of N samples, so it cannot give percentiles. `forecast_mtf.py` calls `predict_batch` on 30 copies of the same history with `sample_count=1` to get 30 separate paths. Keep it that way.

Kronos-small and Kronos-base have `max_context=512`; Kronos-mini has 2048. Don't push small/base lookbacks above 512.

## XAUUSD Kronos workflow (rules for /kronos-gold)

All times IST. The script computes session times from London and New York local time, so they shift with daylight saving.

**When to run**
- Pre-London: about 12:30–13:30 IST (British Summer Time) or 13:30–14:30 IST (winter).
- London–New York overlap: about 17:30–21:30 IST (US/UK summer) or 18:30–22:30 IST (winter). Liquidity and follow-through are highest here.
- Outside these windows, report the forecast but flag weak follow-through.

**Alignment filter**
- Only look for 5m entries when 4H and 1H biases agree and neither is Neutral.
- Bias = Bullish/Bearish when (median − spot) is at least 15% of the half-range (P90 − P10)/2, else Neutral.

**Entries and invalidation**
- Long: limit entries in the 5m zone from P10 close down to P10 path low. Invalidation below the 1H P10.
- Short: limit entries in the 5m zone from P90 close up to P90 path high. Invalidation above the 1H P90.
- Target: 1H median. Don't chase if spot is already beyond the zone.

**USD news rule**
- No new 5m entries from 15 minutes before to 15 minutes after US CPI, NFP, PPI and FOMC (statement and press conference). Candlestick models cannot anticipate macro shocks.
- Check the real economic calendar (TradingView economic calendar tool, else a web search). The script's `news_slot_warnings` only flags the usual release clock times (08:30, 10:00, 14:00, 14:30 ET) as a fallback.

**Always**
- Never make up numbers if the script fails; report the failing step.
- Say whether prices are spot (Twelve Data) or futures (Yahoo GC=F).
- End with: model output, not financial advice.
