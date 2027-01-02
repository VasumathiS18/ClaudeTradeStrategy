# Assumptions & defaults

Every choice not fixed by the brief is recorded here. All numeric values live in YAML.

## Data
| # | Item | Choice |
|---|---|---|
| D1 | History probe | Yearly chunks backwards from today; stop after **2 consecutive empty years** (guards against a single gap year). |
| D2 | Date conversion | Epoch → UTC → `Asia/Kolkata` → calendar date. |
| D3 | Rate limit | 0.25 s sleep between requests (≤ 4 req/s, under the 5 req/s data limit). |
| D4 | Incremental refresh | Re-fetch from the last cached date (inclusive, to replace a possibly provisional last bar) to today. |
| D5 | Weekly/monthly bar date | Each bar records `last_date` = last trading day in the period. `complete` = a later daily bar exists, or the period's calendar end has passed. |
| D6 | India VIX | Looked up in the security master (`IDX_I`, symbol containing "VIX"). If found it is cached; regime volatility still defaults to ATR%-percentile (setting `vol_source`), since VIX history starts later than index history. |
| D8 | API quirks (observed) | `to_date` is **exclusive** (code adds +1 day). An empty range returns failure `DH-907`, which is treated as "no data". |
| D9 | History found (2026-12-15) | NIFTY and SENSEX from 2006-01-02; India VIX from 2008-03-03 (85 VIX bars with zero/invalid prices dropped). No gaps over 6 days. |
| D7 | Bad bars | Rows with non-positive prices or high < low are dropped and counted in the fetch log. |

## Regimes
| # | Item | Choice |
|---|---|---|
| R1 | Indicator smoothing | ATR, ADX, RSI use Wilder smoothing, seeded with a simple mean. |
| R2 | 50-DMA slope | `SMA50[t] − SMA50[t−20] > 0` = rising, `< 0` = falling. |
| R3 | Vol percentile | Rank of today's ATR(14)/close within the trailing 252 bars **including today**. Default source is ATR% (VIX starts 2008 and flips labels more often). |
| R4 | Context ATH | Running max of daily **high** up to that bar; drawdown measured from the close. Boundaries: < 5% NEAR_ATH, 5–15% PULLBACK, > 15% CORRECTION. |
| R5 | Warm-up | Bars before SMA200 and the 252-bar vol window are ready are labelled `NA` and never traded or counted (NIFTY classified from 2007-01-22). |
| R6 | Label noise | Raw labels are **not** smoothed (median segment 4 bars). Trades use the raw label at entry. The "smoothed" timeline merges segments < 10 bars into the previous one, for reading only. |

## Strategy #1 (to be implemented in milestone 3)
| # | Item | Choice |
|---|---|---|
| S1 | "All-time high" | Highest monthly high in the data available up to that month (history-limited "life high"). |
| S2 | Oversold lookback | Any of the last `oversold_lookback_weeks` **completed** weeks with RSI ≤ threshold. |
| S3 | Base window | From the reversal candle through the signal bar; base high = max high in that window. |
| S4 | Base invalidation | A daily low below the reversal candle low cancels the base; scanning restarts. |
| S5 | Stop-order fill | Fill = max(open, base_high) on the day after the base is valid, if high ≥ base_high. |
| S6 | Same-bar stop | The stop is also checked on the entry bar (if low ≤ initial SL after the fill, exit at the SL). Conservative, since daily bars don't show intraday order. |

## Costs
| # | Item | Choice |
|---|---|---|
| C1 | Slippage | 2 pts/side for NIFTY; SENSEX scaled by price ratio SENSEX/NIFTY on the trade date. |
| C2 | Fixed cost | ₹0 per round trip in index points by default (options phase will add real costs). |

## Options overlay
| # | Item | Choice |
|---|---|---|
| O1 | Mode | `intraday` default (user trades index options mostly intraday); `positional` deferred until intraday shows potential. |
| O2 | Strike | ITM call, 1 strike in (grid: 1, 2). Strike fixed at entry from that bar's ATM. Step taken from data (NIFTY 50, SENSEX 100). |
| O3 | Expiry | Current weekly (rolling code 1). Option `avoid_expiry_day` (grid: false, true) switches to next weekly on expiry day. |
| O4 | Chart & entry time | 3-min bars (user's chart), built from Dhan 1-min data. Default entry at the 09:18 bar open; intraday trigger rule still to be confirmed. |
| O5 | Exits | Spot hits initial SL (checked on 5-min spot) → exit next bar open; premium stop **−20%** (user's fixed rule), filled at the stop or the bar open if gapped; optional premium target (default none); time exit 15:15. |
| O6 | Data window | Options replay only for signals from 2020-12 onwards (earliest found). Earlier signals are spot-only. |
| O7 | Costs | Per lot, configurable: brokerage ₹20/order, STT on sell premium, exchange txn charge, SEBI fee, stamp duty on buy, 18% GST on brokerage + txn; slippage 0.5 premium pts per side. Rates in settings.yaml are approximations, not a contract-note match. |
| O8 | Sizing | Lot sizes fixed at today's NIFTY 65 / SENSEX 20 for the whole test (user's sizing). Lots = floor(₹25,000 / (premium × lot size)); trade skipped if one lot costs more than ₹25,000. |
| O9 | Trade limits | Option **buying** only; at most 3 trades per day. |

## Test window (decided 2026-12-15, from the edge study)
| # | Item | Choice |
|---|---|---|
| W1 | Backtest & selector window | **2020-12-01 onwards** only (options-data era; market behaviour changed after COVID). |
| W2 | Pre-2020 data | Kept only as **context** (warm-up for SMA200, 252-day vol rank, weekly RSI, and the all-time-high reference). Never used for trade statistics, parameter choice or the selector. |
| W3 | Evidence | `run_edge_study`: no daily/weekly/monthly condition shows an edge with the same sign and t ≥ 2 in both 2007–2019 and 2020-12–2026 (NIFTY and SENSEX). Several flipped sign (momentum pre-2020 → mean reversion post-2020). |
| W4 | Intraday spot | 1-min / 60-min index data available from ~2017 (empty in 2015). 3-min bars are resampled from 1-min. |
| W5 | Stop proxy in the study | 25 bps of spot ≈ a 20% premium stop on an ITM-1 weekly call (rough; the options replay uses real premiums). |

## Options data & intraday edge study
| # | Item | Choice |
|---|---|---|
| E1 | Panel | NIFTY weekly (rolling code 1), ATM±10 strikes, CE+PE, 1-min, from 2020-12-01. One parquet per API window in `data/raw/options/NIFTY/WEEK1/`. |
| E2 | Expiry calendar | Thursday up to 2025-08-28, Tuesday from 2025-09-02; holiday → previous trading day. Checked against data: ATM straddle at 15:25 is ≤ 0.21% of spot on calendar expiry days and ≥ 0.62% on all others (first 106 days). Expiry time 15:30. |
| E3 | Greeks | Black-Scholes from Dhan's IV, r = 6.5%, no dividend. Theta per calendar day, vega per 1 IV point. IV ≤ 0.5% treated as missing. Model price is within ~2% (median) of market for ATM±3. |
| E4 | Chain features | Only the ATM±10 window is visible, so OI support/resistance, PCR and max pain are **within ±10 strikes** (approximate for max pain). A strike leaving the window keeps its last OI. "OI added" is measured per strike from its first print of the day. |
| E5 | Study entries | Every 15 min 09:30–14:30; ITM-1 call and ITM-1 put; buy at next 1-min open; strike fixed. Exits: "hold" = −20% stop else 15:15; "1to1" = +20% / −20% first, else 15:15. Same bar touching both = stop. Gross of costs. |
| E6 | Statistics | Bucket edge = avg R in bucket − baseline avg R (same option type and half). t-stat uses a day-clustered SE. Quintile cut-offs use the whole sample (descriptive). A bucket is "CONSISTENT" only if same sign and |t| ≥ 2 in both halves (2020-12..2023 and 2024..2026), each with ≥ 20 days. |
| E7 | Daily context | Regime and Strategy #1 gate (≤ 15% off ATH and weekly RSI ≤ 40 within 3 weeks) taken from the **previous** close. |
| E8 | Special sessions | Muhurat trading days and the 2024-03-02 DR drill (`SPECIAL_SESSIONS` in data/expiry.py) never hold an expiry and are excluded from option studies. Days after the last cached date are assumed weekday trading days so the final days map to their real expiry. Rate-limit lesson: Dhan returns DH-904 at ~4.5 req/s sustained; downloads now use ≤ 3 req/s. |

## Intraday options strategy opt01 (config/opt01.yaml, engine/options_intraday.py)
| # | Item | Default chosen |
|---|---|---|
| I1 | Chart contract | 3-min premium chart of the ITM-1 weekly call fixed at the 09:15 ATM; the chart switches to the new ITM-1 strike when ATM moves >= 2 steps (decided at 3-min closes). An open trade stays on its own strike. |
| I2 | Candle definitions | indicators/candles.py: hammer (lower wick >= 2x body, >= 50% of range, upper wick <= 25%), pin bar (lower wick >= 66% of range), engulfing, harami (rules in the module docstring). |
| I3 | Decline rule (3-min only) | Reversal low <= lowest low of the 5 candles before it. Not applied on the daily chart (the brief has none there; weekly RSI plays that role). |
| I4 | Base / breakout | >= 5 candles after the reversal with no lower low; signal = first 3-min close above the base high from the 6th candle on. No maximum base length. A signal clears all pending bases. |
| I5 | Signal window | Signal bar close between 09:30 and 14:30. One position or pending order at a time; max 3 fills a day. |
| I6 | Fills | Market = next 1-min open + 0.5 pt. Limit = signal close x (1 - 5/10/15%), rounded down to 0.05, fills at min(open, limit) on the first 1-min bar touching it, valid 30 min (not past 14:30). |
| I7 | Exits | Checked on 1-min bars; stop before target in one bar; on the fill bar only the stop. B trail = 80% of the highest high since entry once +1R traded (moves up only). D chandelier = 3-min HH(22) - 3 x ATR(22) (Wilder; needs 22 bars, ~10:21) from bars closing after the fill. Stops, gaps and time exits pay 0.5 pt slippage; targets none. |
| I8 | Filters | pcr = skip if chain PCR (ATM+-10) < 0.689 (20th pct of 2020-12..2023 only); trend = spot above the day's open. G1 = Strategy #1 monthly + weekly gate at the previous close; G2 = day after a full daily Strategy #1 signal. Expiry-day skip is a day filter. |

## Intraday regime (regimes/intraday.py, user spec 2026-12-15)
| # | Item | Choice |
|---|---|---|
| R-I1 | Spot source | Real 1-min NIFTY spot OHLC from `intraday_minute_data` (cached raw/NIFTY_1min.parquet, from 2020-10-01 for warm-up). Cleaned: only 09:15-15:29, only bars on the exact minute (~1.4k off-second duplicate prints dropped), only trading days (weekend junk days and special sessions dropped). Its close equals the option panel's spot column. |
| R-I2 | Expiry / DTE | The rolling option data carries no expiry-date field, so the contract's expiry comes from data/expiry.py: exchange weekday rule shifted for holidays, checked against the data's own expiry-day straddle collapse on every day 2020-12..2026-12 (E2/E8). DTE = calendar days. |
| R-I3 | Rank warm-up | A rank needs the full N prior observations (30 for NATR, 15 for ATM IV per HH:MM x DTE bucket); before that the label is 'NA'. Ranks use the prior N non-missing observations for that slot. |
| R-I4 | SessionAnchor | Running mean of the typical price of the session's 3-min bars. ATR, ADX and EMA run continuously across sessions. |
| R-I5 | IV at 50 delta | BS delta from each contract's own IV (r = 6.5%, expiry 15:30). If no adjacent strike pair brackets the target delta (or IV missing), ATM_IV is NaN -> label 'NA'. The straddle fallback is not needed (IV column present). |

## Strategy 2 — ORB (config/orb.yaml, engine/orb.py)
| # | Item | Default chosen |
|---|---|---|
| B1 | Box | NIFTY spot 1-min high/low: W1 09:15-09:29, W2 09:35-09:44. Signals from 3-min bars starting after the window (first closes 09:33 / 09:48), last close 14:45. |
| B2 | Breakout | 3-min close above the box -> CE, below -> PE. Disarmed after a breakout until a 3-min close back inside the box. |
| B3 | Reversal (user unsure how to define) | Rejection candle: trades beyond a box edge but closes back inside -> trade the opposite side. Tested alone and with breakouts (BOTH). |
| B4 | Contract | ITM-1 weekly at the signal minute: CE = ATM - step, PE = ATM + step; buy next 1-min open + 0.5 pt. |
| B5 | Targets | TP30/40/50/60 each a separate variant plus HOLD (stop or 15:15). "Reach" buckets: each HOLD trade counted once at the highest TP level touched before its exit. |
| B6 | Min 1 trade/day | Cannot be forced; days without a signal have no trade. Max 3 fills a day, one position at a time. |

## Strategy 3 — Darvas box + intraday trend regime (config/darvas.yaml v2, engine/darvas.py, run_darvas.py; user spec 2026-12-16)
Self-contained signal logic (no ORB / candle-pattern code); only the generic option trade mechanics are shared (engine/option_trade.py).
| # | Item | Default chosen |
|---|---|---|
| X1 | Chart | NIFTY spot 3-min bars and ATR(14) / trend_regime from regimes/intraday.py (same session only). |
| X2 | Box (v2, replaces fixed %-width v1) | Last 10 down to 5 candles; the **largest** qualifying window is the box. Edges = highest / lowest candle **body**, so wicks may extend beyond. Height <= k x ATR at the last box candle, grid k = 1.0 / 1.5 / 2.0. Touch = wick within 0.1 ATR of an edge or beyond it; grid min touches per edge = 1 (none required) / 2. |
| X3 | Breakout | 3-min close beyond the box body edge -> CE (up) / PE (down); next box only from later candles; close <= 14:45. |
| X4 | Regime relation | trend_regime of the last box candle (known before the breakout): with = up & UP or down & DOWN; counter = up & DOWN or down & UP; neutral = SIDEWAYS / warm-up. |
| X5 | Confirmation (user: "wait for confirmation" on counter-trend breaks) | C1 follow-through: a close beyond the breakout candle's high (low) within 3 candles. C2 retest-hold: a candle back to the box edge (within 0.1 ATR) that closes outside the box, within 5 candles. A close back inside the box first = failed, no trade. Entry at the confirming close. |
| X6 | Modes | ALL, WITH (with-trend only), NO_CT (skip counter), ALL_C1/C2 (confirm every break), CT_C1/C2 (confirm counter-trend, others immediate), CTONLY_C1/C2 (counter-trend only, confirmed). |
| X7 | Volume | Dropped in v2: the v1 option-volume spike filter (1.5x / 2x box average) did not improve any variant. |
| X8 | Contract & trade | ITM-1 weekly at the entry minute, buy next 1-min open + 0.5 pt; SL -20 % of fill; TP +30/40/50/60 % (RR 1:1.5 .. 1:3) + HOLD reference; same bar touching both = stop; time exit 15:15; one position at a time, max 3 trades/day; Rs 25k per trade in lots of 65; full costs. |
| X9 | Window | Last year, 2025-12-15 .. 2026-12-14 (246 sessions); halves split at 2026-06-15. |
| X10 | Box v3 (from user's 16-Dec-2026 SENSEX example, 11:03-11:33 box, PE break 11:36) | max_bars 12; `poke` = 1-2 candle bodies may stick out per side (edge = 2nd / 3rd most extreme body); `margin` = breakout close must clear the edge by > 0.25 / 0.5 ATR, a smaller close outside is a poke and the box stays (the 11:27 candle closed 0.26 ATR above the top: v2 called it a breakout and missed the real one). H1.5/P2/M0.50 reproduces the user's box (83,942-83,987, 12 candles) and the 11:39 PE signal. |
| X11 | Box features (engine/darvas.box_features) | body_mean_atr, doji_frac, atr_ratio (last/first box ATR), ema_in_box + ema_cross (EMA20 inside the close range, closes crossing it), ema_slope_atr, rsi_end, brk_body_atr, brk_close_pos, impulse_atr (10 candles before the box, signed toward the break). All known at the breakout close. |
| X12 | Stress-box filters | Thresholds set from the example before testing, loosened: compress = body <= 0.6 ATR & ATR ratio <= 0.95; balance = EMA in box & >= 3 crosses; stress = both; strong_brk = body >= 1 ATR; continue = impulse > 0; long_box >= 8 candles. Tested on NIFTY (not SENSEX: no SENSEX option data yet). |
| X13 | EMA track (user idea 2026-12-16) | Fast/slow EMA on 3-min spot at the last box candle; "with" = fast > slow for CE, fast < slow for PE. Tested 5/20, 9/21, 13/34, 20/50, 9/50 (+ slow-EMA slope). On all / tight boxes it makes results worse; on stress boxes it improves quality. |
| X14 | FINAL rule window (user decision 2026-12-16) | Fixed on calendar 2026 only (user: 2026 shows proper up and down moves). Guard: rules ranked on Jan-Jun 2026, checked untouched on Jul-Dec 2026 (19 of the top 20 stayed positive). Final = stress box + EMA track (9/21 primary, 13/34 alternative); filters stress_track_9_21 / stress_track_13_34 in darvas.yaml. Reference box H1.5 / poke 2 / margin 0.5 ATR; run_darvas defaults to 2026-01-01. |
| X15 | FINAL v2 (more trades, user 2026-12-16) | stress_loose_track: body <= 0.7 ATR, ATR ratio <= 1.0, EMA20 in box with >= 3 crosses, 9/21 track; signal from ANY of the box settings (union, each signal once). Exits: trailing (after +20% the stop follows peak -20%, never below entry) and half at +20% + trail. Chosen on NIFTY 2026; SENSEX 2026 used only as a check (not used to choose). |
| X16 | SENSEX | Weekly expiry Thursday in 2026 (validated: 50 expiries, ATM straddle 0.13% of spot vs 1.14% on other days). Option panel ATM+-3 only (ITM-1 needs no more). Lot 20; slippage 1.5 premium pts per side (premiums ~3x NIFTY). Bars built from 1-min spot (no IV regime). |
| X17 | Half exit costing | Half at leg A, half at leg B modelled as one trade at the mean exit price: one round trip of costs instead of 1.5 (slight underestimate, ~Rs 20-40 a trade). |
| X18 | Loser analysis -> v3 candidate slt_gap05 | 2026 NIFTY+SENSEX losers vs winners on ~20 pre-trade features; a rule had to lose in all 4 slices (symbol x half). Only a weak EMA(9/21) track qualified: require (ema_9 - ema_21) toward trade > 0.05 ATR at the last box candle. TRAIL: 317 -> 282 trades, win 44.8 -> 45.7%, PF 1.57 -> 1.71, net 3.17L -> 3.41L, DD 95k -> 78k; NIFTY both halves better, SENSEX H2 0.11 -> 0.07R (not better). Threshold plateau 0.03-0.10 on NIFTY, only 0.03-0.05 on SENSEX. User examples S16/N15 still pass. RSI band 51.6-54.6 also lost in all slices but is not direction-aware -> treated as noise. Losers are mostly the design: 102 full stops (36%), 22 breakeven scratches (-Rs 173 avg after costs), 27 small time-exit losses. |
| X19 | Option chart vs spot (python -m strategy_lab.opt_vs_spot SYMBOL) | Greeks from Black-Scholes on Dhan rolling IV (r=0, calendar time to 15:30 expiry). 2026: spot 3-min body <= 0.25 ATR with ITM-1 option >= +10% = 297 candles (6% of +10% candles), 94% on expiry days, 74% after 13:00; opposite option -12.6% in the same candle. No minute lead of options over index (same-minute corr 0.89 NIFTY / 0.75 SENSEX, +-1 min ~0). After such candles the option falls on average (NIFTY -13.6% in 15 min). Darvas: IV of the traded contract rising across the breakout candle = worse trades; slt_iv02 (rise <= 0.2 vol pt) improves all 4 slices (317 -> 262 trades, TRAIL win 47.3%, PF 1.85, net 3.54L), but blocks the user example N15 (IV +3.3) and most other examples -> not adopted, user to decide. |
| X20 | Option candle vs spot candle (python -m strategy_lab.opt_spot_lead) | 2026, 55k 3-min candles, ATM CE and PE of one strike. The part of the CE-PE move the spot did not make (resid_atr) and the options close-location vs spot close-location (clv_gap) both predict the next 3-15 min spot move in all 4 slices (corr 0.02-0.03 NIFTY, 0.05-0.10 SENSEX); spot candle itself ~0. Options-disagree candles (16-21%): spot follows the options 52-57% of the time, +0.04 ATR NIFTY, +0.10-0.14 ATR SENSEX. As a Darvas breakout filter (clv_gap_dir >= -0.1/-0.2/-0.3) it adds nothing after re-selection (TRAIL net flat, SENSEX H2 worse) -> not adopted. |

## ORB rule learning and capital scaling (run_orb_rules.py, analytics/portfolio.py)
| # | Item | Choice |
|---|---|---|
| L1 | Indicators | NIFTY spot 3-min (user): Supertrend(10,3) on Wilder ATR, SMA20, SMA50, RSI(14), ADX(14), ROC(5), breakout-bar body, distance beyond box in ATR(14). Continuous across sessions, read at the signal bar close. |
| L2 | Learning | Winners vs losers + L2 logistic regression (scipy; sklearn not installed) on 2020-12..2023; rule search over all <= 3-condition combinations of 13 pre-listed conditions x W1/W2 x HOLD/TP30-60 (3,780 variants) chosen by 2020-23 net profit (>= 150 trades), checked on 2024-26; yearly walk-forward 2022-26 (>= 50 trades per training year). |
| L3 | Capital scaling | Start Rs 2.5L; size = 10% of capital rounded down to the last Rs 50k level (up and down, floor Rs 50k); whole lots of 65; 20% stop of fill. Reports on scaled trades measure each day vs capital at that day's start. |

## NIFTY 500 momentum, shares only (strategy_lab/momentum500; rules from the user, 2027-01-02)
Rules and defaults: `momentum500/config.yaml`. Choices the rules left open:
| # | Item | Choice |
|---|---|---|
| M1 | Timing | Decide on closes up to the month's last session (weekly RSI: last finished week, Mon-Sun), fill at the next session's open. |
| M2 | Filter 2 | Three separate stretches (6 to 3 months ago, 3 months to 4 weeks ago, last 4 weeks), each positive. |
| M3 | Universe | NIFTY 500 members on the buy date, from NSE's change notices via marketcalls/india-index-pit-universe (names matched against the 2021-2026 reviews). A held stock that leaves the index stays until the exit rule sells it. |
| M4 | Size | A new stock gets 1/12 of the portfolio's value, or an equal part of the free cash if that is less. Holdings are not trimmed or topped up. Empty places can be filled by more than 2 buys in a month; sells never exceed 2. |
| M5 | Splits, bonuses | Factors from NSE's corporate actions (NSE's prev_close is never adjusted). CCAVENUE 2026-10-19 is a manual 10:1 consolidation. |
| M6 | Demergers, rights | Demerger factor = ex-date open / last close, as if the new company's shares were sold at the open and reinvested. Rights = theoretical price after the issue. |
| M7 | Costs | Dhan delivery charges, 0.2% slippage a side. No dividends (both sides), no income tax, cash earns nothing. |
| M8 | Buying more (off by default) | Checked at the monthly rebalance only. Each extra buy needs a 10% move from the last buy; first buy 50% of an equal share, then up to 2 of 25%, so money is kept back for them. New stocks get the cash first. Never into a stock whose exit rule is met or that left the index. The starting numbers are mine, not the user's. |
| M9 | Weak-market pause (off by default) | NIFTY 50 close below its 200-day average at the month's last session: no new stocks and no extra buys at that rebalance. Exits are unchanged. |
| M10 | Scores in Start today | Momentum: 6-month return 40, weekly RSI 30, weakest stretch per month 30. Quality: return on equity 40 (PB / PE), return on capital 30, debt 30; financial companies on return on equity only. My starting values. Information only: no effect on picks, quality not backtested (Dhan gives today's figures only). |
| M11 | My portfolios | Trades typed in by the user, in real shares and prices; splits and bonuses change the share count, demergers and rights only get a note. The monthly check is judged on the last close of the newest finished month for stocks held then; later buys wait for the next one. The check uses only prices known at that close, so it never changes later; when a holiday or a weekend session ends the week, it can differ from the backtest (3 of 60 months checked). Stocks over the sale limit are listed as waiting. Profit is before charges and dividends. Each free place gets an equal share of the portfolio, or an equal part of its cash if that is less. |
| M12 | My portfolios: trades from a file, and stocks outside the NIFTY 500 | Any NSE main-board share can be held; prices come from prices_<year>.parquet and never reach the backtest. Such stocks get profit, scores and the exit check, marked as outside, because the rules were tested only on NIFTY 500 stocks. They are never offered as replacements, and "sell when it leaves the index" applies only to stocks that were in it when bought. BSE-only and SME shares have no prices: counted at cost, no check. Each flagged stock is paired with the next best ranked stock, weakest first. Rows already adjusted for a later split are turned back into the original trade. |
