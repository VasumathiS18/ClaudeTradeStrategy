# Plan — Regime-Aware Strategy Backtest Lab

## Folder structure

```
strategy_lab/
  config/
    settings.yaml            # symbols, paths, costs, regime thresholds, walk-forward, selector
    s01.yaml                 # Strategy #1 defaults + param grid
  data/
    dhan_client.py           # client from .env, error mapping (DH-902/806), rate-limit sleep
    fetch.py                 # history probe, incremental parquet cache, security master lookup
    resample.py              # daily -> weekly (W-FRI) / monthly (month-end), with `complete` flag
    raw/                     # {symbol}_daily.parquet, security_master.csv, meta.json  (git-ignored)
  indicators/                # rsi, atr, adx, sma, fractal pivots, candlestick patterns
  regimes/classifier.py      # TREND|VOL + context per daily bar; regime timeline
  strategies/
    base.py                  # Strategy ABC, EntryOrder, ExitOrder, Position
    s01_mtf_pullback_breakout.py
    _template.py             # copy-me for strategy #2..N
  engine/
    backtester.py            # bar-by-bar loop, one position/symbol, fills, gap logic
    costs.py                 # slippage pts (scaled by price ratio) + fixed cost/round trip
  analytics/
    metrics.py               # overall + per-regime metrics, 90/10, Monte Carlo
    grid.py                  # parameter grid + stability table
    walkforward.py           # 5y IS / 2y OOS rolling, step 1y
    report.py                # CSVs, equity_curve.png, trades-on-price chart, console tables
  store/
    db.py                    # SQLite results.db (append-only)
  selector/
    selector.py              # today's regime -> ranked strategies; pluggable score fn
  run_fetch.py               # milestone 1: fetch/cache/probe + sample bars
  run_backtest.py            # --strategy s01 --symbol NIFTY [--grid] [--walkforward] [--universe]
  run_selector.py
tests/                       # pytest: pivots no-look-ahead, W/M alignment, candles, chandelier, gap fills
reports/{strategy}_{symbol}_{timestamp}/
```

Run everything from the repo root: `python -m strategy_lab.run_fetch`, etc.

## Look-ahead discipline (core rule)

- Weekly/monthly bars carry the date of the **last daily bar in that period**. A higher-timeframe
  value is joined onto a daily bar only for daily dates **strictly after** that last date
  (i.e. shift by one period, then forward-fill). The in-progress week/month is never visible.
- Monthly fractal pivot with left/right = L/R is "known" only after R further monthly bars have closed.
- Signals are computed on bar *i* close; fills happen on bar *i+1* (next_open) or intraday on *i+1*
  (stop_order). Stops are checked against bar lows from the bar after entry.

## DB schema (SQLite `strategy_lab/store/results.db`, append-only)

| table | columns |
|---|---|
| strategies | strategy_id PK, name, version, description, created_at |
| runs | run_id PK, strategy_id FK, symbol, universe (`INDEX`/`STOCKS`), run_type (`FULL`/`GRID`/`WF_IS`/`WF_OOS`), params_json, data_start, data_end, is_oos, cost_model_json, run_at, code_git_hash |
| trades | run_id FK, trade_id, symbol, entry_date, entry_px, exit_date, exit_px, initial_sl, exit_reason, pnl_pts, pnl_pts_net, pnl_R, pnl_R_net, pnl_pct, bars_held, regime_trend, regime_vol, regime_context |
| regime_metrics | run_id FK, regime_key (`ALL` or `TREND\|VOL`), trades, win_rate, profit_factor, expectancy_R, max_dd_R, max_consec_losses, sample_flag (`OK`/`INSUFFICIENT`) |
| regime_daily | symbol, date, trend, vol, context — PK(symbol, date), upserted |

Additions vs. the brief: `universe` and `run_type` on `runs` (keeps index vs stock-basket and IS vs OOS
cleanly separable for the selector), and net-of-cost columns on `trades`.

## Milestones

1. Fetch + cache + history probe + sample D/W/M bars  ✅
2. Regime timeline for NIFTY  ✅
2b. Edge-stability study (pre vs post 2020) → test window = 2020-12 onwards  ✅
3. Strategy #1: daily/weekly filter as bias + 3-min intraday trigger, replayed on ITM weekly calls  ✅ first run (opt01, run_options_strategy.py) — no robust edge yet
   (20% premium SL, ₹25k per trade, max 3 trades/day) → trades + metrics + 3 annotated trades
3c. Strategy 3: intraday Darvas box + trend regime (run_darvas.py) ✅ last-year runs 2025-12..2026-12 — v1 fixed width: no edge; v2 adaptive box + regime: counter-trend breaks lose even confirmed; best variants hinge on 1-3 trades
4. Grid, walk-forward (inside 2020-12+), DB, selector, reports, tests, README

Defaults for unspecified items: see `ASSUMPTIONS.md`.

## Options overlay (added 2026-12-15)

Signals come from **spot** (daily rules unchanged). The trade is replayed on **index options** using
Dhan's expired-options endpoint. Spot backtest keeps the full 2006+ history (regimes, selector);
the options replay runs on every signal from late 2020 on and is reported as its own table.

**Mode `intraday` (default)** — one CE trade per signal, opened and closed the same day:
- Contract: current weekly expiry (rolling `expiryCode 1`), strike ITM-1 (grid: ITM-1, ITM-2) fixed at entry.
  Intraday the expiry never changes, so no expiry calendar is needed.
- Entry: `next_open` → open of the 09:20 5-min bar on the day after the signal;
  `stop_order` → first 5-min bar whose spot trades through the base high, filled at the next bar's open.
- Exit, first hit wins: spot reaches the strategy's initial SL → premium stop (default −30%) →
  optional premium target (default none) → time exit at 15:15.
- Data: 5-min bars, fetched only for signal days and cached (`data/raw/options/`).
  A fixed strike is tracked by fetching just the ATM±N offsets the day's spot path needs.

**Mode `positional` (later, only if intraday shows potential trades)** — hold the option while the spot
trade is open, rolling expiry/strike; needs an expiry calendar and handles the ATM±10 data window.

New modules: `data/options_fetch.py`, `engine/options_replay.py`, `engine/option_costs.py`;
new table `option_trades` (run_id, trade_id, date, strike, offset, expiry_code, entry/exit time & premium,
exit_reason, pnl_per_unit, pnl_per_lot_net, mfe/mae of premium, spot entry/exit).

### Dhan expired-options API — observed behaviour (probed 2026-12-15)
| Item | Observed |
|---|---|
| Endpoint | `POST /charts/rollingoption`; payload is nested under `data.data.ce` / `data.data.pe` |
| Range per call | `fromDate` → `toDate` = 1 day apart returns 2 trading days; longer spans fail with DH-905 |
| History | NIFTY weekly & monthly present from 2020-12; empty in 2020-06 and earlier |
| Strikes | ATM±10 for both WEEK and MONTH (ATM+11 empty); each row reports the actual strike and spot |
| SENSEX | `securityId "51"`, `BSE_FNO` works |
| Intervals | 5-min = 75 bars/day, 60-min = 7 bars/day |
