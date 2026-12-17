# Live Deployment Trade Plan: NIFTY SuperTrend + RSI70 + R1 (Option A, ITM-1 synthetic)

*Prepared 2026-12-17 from the v3 backtest (2021-01-01 to 2026-12-15, Dhan 1-min data, costs at dated NSE rates).*
*This plan summarises backtest results and the operating rules they imply. It is not investment advice: I am not a
licensed advisor, and backtested results do not guarantee live results. Position size and capital are your decision.*

Full evidence: `report_v3_final.html`; locked parameters: `config_live.yaml` (a backtest run from it reproduces all
559 trades of the final log exactly).

---

## 1. Final verdict

| Candidate | Verdict | Key numbers (2021-26, 0.5 pt slippage) | Reason |
|---|---|---|---|
| **A. Bull ITM-1 synthetic** (SELL 2 PE ATM+50 + BUY 4 CE ATM-50, F1 + F3 + E3, same-day expiry) | **GO: primary** | PF on points 1.99 (2021-23) / 1.61 (2024-26); 1.49 OOS at 1.0 pt slippage. Rs 2.52L a year at lot 65; max DD Rs 1.17L at lot 65; 72% of months profitable | Best Return/MaxDD (18.1) and best OOS PF under 1.0 pt slippage; all 16 nearby parameter settings also beat the unguarded version in both periods |
| A-alt. Pure long CE ITM-1 (BUY 4 CE ATM-50, same rules) | GO: low-capital alternative (run one or the other, not both) | PF 1.95 / 1.58; Rs 1.74L a year at lot 65; max DD Rs 0.89L at lot 65; needs ~Rs 70k premium | Capped risk, no SPAN margin, 70% a year on premium + 2x DD (synthetic: 42%); earns ~30% less and has a lower Return/MaxDD (14.0) |
| B. Long PUT breakdown (pivot momentum, 15/30-min ORB; 36 variants) | **NO-GO** | Best PF on points 1.00 IS / 1.01 OOS; all variants net negative | Fails gate 1 (PF >= 1.25 in both periods) and gate 3 (PF >= 1.15 at 1.0 pt) in every variant |
| Bull-trap SAR (long ITM-1 PE, TP at P) | **NO-GO** | PF 1.94 / 2.61, but only 21 trades in 6 years | Fails gate 2 (sample size) and gate 4: it lowers Option A's Return/MaxDD (18.1 -> 15.4) |

What to expect: roughly **8 trades a month**, a 48% win rate, an average winner of ~194 points vs an average
loser of ~101 points, with trades lasting about an hour (median). Results vary a lot by year. At today's lot of 65,
the years were Rs 3.3L (2021), 3.4L (2022), 2.0L (2023), 1.6L (2024), 3.5L (2025) and **1.2L (2026, the weakest)**.

---

## 2. Exact live rules

**Market and data**
- Signals: NIFTY 50 **spot index** (not futures), 3-minute candles built from 1-minute bars, aligned to 09:15
  (09:15, 09:18, 09:21 ...).
- Indicators run continuously across days (no reset at the open). Load at least **5 previous sessions** of 1-min
  data (600+ 3-min candles) before the first live signal, so SuperTrend and RSI match the backtest.
  - SuperTrend(10, 2): Wilder ATR(10), multiplier 2.
  - RSI(14): Wilder smoothing.
- Daily pivot R1 = 2P - L, with P = (H + L + C) / 3 from the **previous session's 1-minute bars**: the session high,
  the session low and the last 1-minute close. Do **not** use the official closing price: it gives a different R1
  and moved 2 of 4 Quantman sample trades. Muhurat and other special sessions never count as the "previous session".

**Entry** (check at every 3-min close; at most one trade per day; last possible fill 15:14). All must be true:
1. 3-min Close > SuperTrend(10, 2)
2. RSI(14) > 70
3. Close > R1
4. F1: SuperTrend turned up **34 candles ago or fewer**. The candle where it flipped up counts as 0; if it is now
   35 or more, skip this candle. A later candle that day can still qualify.
5. F3: not a Saturday or Sunday special session (Budget day, Muhurat, DR drill).

**Orders at the next minute** (the backtest fills at the open of the minute after the candle closes):
- ATM = NIFTY spot at that minute, rounded to the nearest 50.
  - **BUY 4 lots CE at strike ATM - 50.**
  - **SELL 2 lots PE at strike ATM + 50.**
- At lot 65 that is 260 CE and 130 PE.
- Contract: the current weekly expiry. On expiry day (Tuesday; moved earlier for holidays) trade **the contract
  expiring that day**.
- Order type: **limit with a buffer**: buy at LTP + 1 pt, sell at LTP - 1 pt.
  - If not filled within ~15 seconds, move the limit to the new LTP +/- 2 pts.
  - If either leg is still unfilled after 60 seconds, close the filled leg and skip the day. Log it as an execution
    miss.

**Stop-losses** (placed immediately after the fills, from **your actual fill prices**; each leg is independent):
- Short PE: SL-limit **buy** with the trigger at fill x 1.25 and the limit about 5% above the trigger.
- Long CE: SL-limit **sell** with the trigger at fill x 0.75 and the limit about 5% below the trigger.
- Use SL-limit rather than SL-market: many brokers block SL-M on index options.
- When one leg's SL fills, **only that leg is closed**; the other stays open until its own exit.

**Exits** (whichever comes first closes all open legs at the next minute, with a limit-with-buffer order):
1. A 3-min candle closes **below SuperTrend**.
2. **E3 breakeven floor:**
   - Track the highest NIFTY 1-min high since entry.
   - Once it is **50 points or more above the entry spot**, the floor is armed.
   - From then on, exit when a 3-min candle closes **below entry spot + 10**.
3. **15:14** square-off.

No take-profit, no trailing stop on premium, no re-entry the same day. 3-min SuperTrend(10, 1), a ₹2,000
take-profit and all other add-ons tested in v1-v3 reduced the results.

---

## 3. Capital and position sizing

| | ITM-1 synthetic (2 PE + 4 CE) | Pure long CE (4 CE) |
|---|---|---|
| Capital per trade at lot 65 (P95 of 2026 trades) | ~Rs 3.6L (short PE margin estimated at 9% of notional, ~Rs 2.8L, + CE premium ~Rs 42k) | ~Rs 70k (premium only) |
| Backtest max drawdown at lot 65 | Rs 1.17L (233 days to recover) | Rs 0.89L |
| **Capital + 2x max DD buffer** | **~Rs 6.0L** | **~Rs 2.5L** |
| Backtest average net per year at lot 65 (0.5 pt / 1.0 pt slippage) | Rs 2.52L / Rs 2.15L | Rs 1.74L / Rs 1.49L |
| Annual return on capital + 2x DD (0.5 pt / 1.0 pt) | 42% / 35% | 70% / 57% |

- The margin figure is an estimate. Check the exact SPAN + exposure margin for 2 lots of the ITM PE in Dhan's
  margin calculator before going live.
- Averages hide the spread between years: at lot 65 the yearly result has ranged from Rs 1.2L (2026) to Rs 3.5L
  (2025) for the synthetic.
- Expect a run of **10 losing trades in a row (about -Rs 73k)** at some point: the backtest had one.

---

## 4. Risk controls and kill-switches (full size, lot 65)

| Control | Level | Action |
|---|---|---|
| Daily circuit breaker | Loss > **Rs 26,000** in a day (worst backtest day -Rs 23.3k) | Flatten everything, no more trades that day, check execution / data before the next session |
| Weekly loss limit | Loss > **Rs 37,000** in a week (worst backtest week -Rs 36.9k) | No new entries until the next week |
| Drawdown review | **Rs 1.17L** below the equity peak (= backtest max DD) | Keep trading; review every trade against the rules and the slippage log |
| Drawdown stop | **Rs 1.76L** below the peak (1.5x backtest max DD) | Stop; re-run the backtest on the new data before restarting |
| Losing streak | **12 losses in a row** (backtest max 10) | Pause and check that live signals still match the engine |
| Event days | Trade them as the backtest did | Budget, RBI, election and exit-poll days were all traded (worst day 2024-06-03 was the post-exit-poll gap-up). Skipping them is an untested rule |
| Weekend / Muhurat sessions | Skip (F3) | Already in the rules |
| Data or broker outage during a trade | - | Flatten manually; never hold the short PE unmonitored |

At half size (section 5), halve the rupee limits.

---

## 5. Four-week live rollout

At ~8 trades a month, four weeks gives about 8 trades: far too few to judge profit. **Judge execution, not P&L**: a
drawdown of up to Rs 1.17L at full size is normal for this system.

| Week | Size | What to do |
|---|---|---|
| Before week 1 | none | Shadow-run 3-5 sessions. Compute signals live, place no orders. Then append the new 1-min data and run the engine for those days: signal times, strikes and exits must match 100% |
| Week 1-2 | **Half size: SELL 1 PE + BUY 2 CE** (or 2 CE for the long-CE variant) | Trade every signal; fill in the slippage log for every fill |
| Week 3-4 | **Full size: SELL 2 PE + BUY 4 CE** if all scale-up criteria are met; otherwise stay at half size for 2 more weeks | Keep logging |

**Scale-up criteria (all must hold after weeks 1-2):**
1. Every live signal matched the engine: same candle, same strikes, same exit reason.
2. Average slippage <= **1.0 pt per fill** (the backtest uses 0.5; at 1.0 OOS PF is still 1.49), with no single fill
   worse than 3 pts.
3. Zero rule breaks: no skipped signals, no manual exits, no moved SLs.
4. No kill-switch was hit.

**Slippage log, one row per fill:**
- date
- signal candle time
- leg (PE sell / CE buy)
- strike
- reference price = **open of the 1-min candle** at the fill minute (from the chart)
- order time
- fill price
- slippage in points, signed against you (buy: fill - reference; sell: reference - fill)
- for SL exits: trigger price, SL fill and the gap between them
- exit reason

Review the weekly average against the 0.5 pt baseline and the 1.0 pt stress level. If it settles above 1.5 pts,
OOS PF falls to ~1.38. Then switch to the pure long CE variant (one leg, fewer fills) or improve order handling
before full size.
