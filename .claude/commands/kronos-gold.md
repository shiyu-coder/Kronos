---
description: Run the XAU/USD Kronos multi-timeframe forecast and turn it into a trade checklist (bias alignment, 5m entry zone, session and USD news warnings)
allowed-tools: Bash(.venv/bin/python forecast_mtf.py:*), Read, mcp__TradingView_MCP__mcp-tv-get-economic-calendar, WebSearch
---

Run the gold forecast and give me a short, decisive trade checklist. Follow the rules in CLAUDE.md under "XAUUSD Kronos workflow".

## 1. Run the forecast

From the repository root:

```
.venv/bin/python forecast_mtf.py --json /tmp/kronos_gold.json
```

It takes a few minutes on CPU. If it fails, show the error, say which step failed (data fetch, model download, inference) and stop: do not invent numbers.

Read `/tmp/kronos_gold.json` for exact values. Note the data source: if it says `Yahoo GC=F (futures proxy)`, say that prices are COMEX futures, a few dollars off spot, and that setting `TWELVEDATA_API_KEY` gives true spot.

## 2. Bias alignment (4H vs 1H)

- Aligned only when 4H and 1H `bias` are the same and not `Neutral`.
- Otherwise say plainly: **no trade**, and why (for example "4H Bullish, 1H Neutral").
- Mention `prob_up` for both; under 60% (or over 40% for shorts) is a weak signal even when aligned.

## 3. 5m pullback entry zone (only when aligned)

- **Long:** limit zone from the 5m `p10` (P10 close) down to the 5m `path_low_p10`. Invalidation below the 1H `p10`.
- **Short:** limit zone from the 5m `p90` (P90 close) up to the 5m `path_high_p90`. Invalidation above the 1H `p90`.
- First target: the 1H `median`. Give the distances in $ from spot and the reward-to-risk from the middle of the entry zone.
- If spot is already through the zone (beyond it in the trade direction), say the entry is missed instead of chasing.

## 4. Session and news check

Use the current time in IST.

- Session: from the JSON `session` block. Warn if not in the London-NY overlap. If `near_london_open` is true, say this is the pre-London window. If the market is closed, say so and stop at the summary.
- News: get today's and tomorrow's high-impact US events with `mcp__TradingView_MCP__mcp-tv-get-economic-calendar` (countries `US`, `min_importance` 1, `date_from` today, `date_to` tomorrow, UTC). If that tool is not available, use WebSearch for "US economic calendar today". Convert every time to IST.
  - **Block 5m entries** if now is within 15 minutes before or after CPI, NFP, PPI or FOMC (statement or press conference). Say when the block ends in IST.
  - Warn about any other high-impact USD event in the next 3 hours (retail sales, GDP, PCE, ISM, jobless claims, Fed speakers).
  - If you could not check the calendar, say so and show the script's `news_slot_warnings` as the fallback.

## 5. Output format

1. The Markdown table the script printed (unchanged).
2. A verdict line, one of: `LONG setup`, `SHORT setup`, `NO TRADE: <reason>`, `WAIT: <news or session reason, until HH:MM IST>`.
3. Entry zone, invalidation and target as bullets (only for a setup).
4. Warnings (session, news, data source).
5. One line: model output, not financial advice.
