"""Loss diagnosis, whipsaw feature study, entry-time filters with an in-sample / out-of-sample check."""
import itertools
from dataclasses import dataclass

import numpy as np
import pandas as pd

from strategy_lab.quantman import engine as E

NUMERIC = ["entry_min", "gap_pct", "rsi", "rsi_chg", "dist_r1_pct", "dist_st_pct", "dist_st_atr", "bb_pctb", "vix",
           "atr_pct", "prev_range_pct", "day_move_pct", "body_atr", "range_atr", "st_age"]
LABEL = {"entry_min": "minutes from 09:15 to entry", "gap_pct": "% gap at open", "rsi": "RSI", "rsi_chg": "RSI change vs previous candle",
         "dist_r1_pct": "% above R1", "dist_st_pct": "% above SuperTrend", "dist_st_atr": "ATRs above SuperTrend",
         "bb_pctb": "BB %b", "vix": "VIX", "atr_pct": "3-min ATR % of spot", "prev_range_pct": "previous day range %",
         "day_move_pct": "% move since day open", "body_atr": "signal candle body / ATR", "range_atr": "signal candle range / ATR",
         "st_age": "candles since SuperTrend turned up", "dte": "DTE", "weekday": "weekday (0=Mon)", "r1_first_cross": "first close above R1 today"}


def entry_features(row: pd.Series, day: pd.Timestamp, m: E.Market) -> dict:
    exp = m.cal.get(day, pd.NaT)
    if pd.isna(exp):
        exp = m.cal[m.cal.index > day].iloc[0]
    f = {k: row[k] for k in ("gap_pct", "rsi", "rsi_chg", "dist_r1_pct", "dist_st_pct", "dist_st_atr", "bb_pctb", "atr_pct",
                             "prev_range_pct", "day_move_pct", "body_atr", "range_atr", "st_age")}
    f.update({"entry_min": row["mins_from_open"], "vix": E._vix(m, row["close_time"], day), "dte": (exp - day).days,
              "weekday": day.dayofweek, "r1_first_cross": bool(row["r1_first_cross"])})
    return f


def add_features(t: pd.DataFrame, m: E.Market) -> pd.DataFrame:
    f = pd.DataFrame([entry_features(m.bars.loc[ts], pd.Timestamp(d), m) for ts, d in zip(t["_sig_ts"], t["Date"])], index=t.index)
    return t.join(f.add_prefix("f_"))


# ------------------------------------------------------------------ loss comments
def comment(r: pd.Series) -> str:
    if r["Net P&L"] > 0:
        return ""
    why, n_c = [], round(r["Duration (min)"] / 3)
    reason, t_in = r["Exit reason"], r["Entry time"]
    if "PE_SL" in reason and "CE_SL" in reason:
        why.append("Both legs hit SL: sharp reversal")
    elif reason == "SignalExit" and r["Duration (min)"] <= 9:
        why.append(f"Whipsaw: SuperTrend flipped {n_c} candle{'s' if n_c != 1 else ''} after entry")
    elif "SignalExit" in reason and r["Duration (min)"] < 60:
        why.append(f"Quick reversal: SuperTrend flipped after {n_c} candles")
    elif "EOD" in reason:
        why.append("No follow-through, squared off at 15:14")
    elif "SignalExit" in reason:
        why.append(f"Trend held {r['Duration (min)']} min but gave back the move before the flip")
    if "PE_SL" in reason and "CE_SL" not in reason:
        why.append(f"PE SL hit (spot fell {r['Spot max down']:.0f} pts)")
    if "CE_SL" in reason and "PE_SL" not in reason:
        why.append("CE SL hit (premium -25%)")
    if t_in <= "09:24" and r["% gap at open"] > 0.3:
        why.append(f"Gap-up entry at {t_in} ({r['% gap at open']:.2f}% gap), faded")
    elif t_in <= "09:21":
        why.append(f"Opening-candle entry at {t_in}")
    if t_in >= "13:00":
        why.append("Late entry after 13:00")
    if r["DTE"] == 0:
        why.append("Expiry-day gamma")
    if r["RSI at entry"] >= 85:
        why.append(f"RSI {r['RSI at entry']:.0f}: exhausted")
    if r["Spot max up"] < 10:
        why.append(f"Spot never moved >10 pts in favour (max +{r['Spot max up']:.0f})")
    elif r["Spot at exit"] > r["Spot at entry"]:
        why.append(f"Spot ended {r['Spot at exit'] - r['Spot at entry']:+.0f} pts but premiums lost (decay / IV)")
    return "; ".join(why)


# ------------------------------------------------------------------ whipsaw study
def duration_table(t: pd.DataFrame) -> pd.DataFrame:
    b = pd.cut(t["Duration (min)"], [-1, 15, 30, 60, 120, 400], labels=["<=15", "16-30", "31-60", "61-120", ">120"])
    g = t.groupby(b, observed=False)["Net P&L"]
    return pd.DataFrame({"Duration (min)": g.size().index.astype(str), "Trades": g.size().values,
                         "Win %": (100 * g.apply(lambda x: (x > 0).mean())).round(1).values,
                         "Net P&L": g.sum().round().values, "Avg": g.mean().round().values})


def _auc(x: np.ndarray, y: np.ndarray) -> float:
    ok = np.isfinite(x)
    x, y = x[ok], y[ok]
    if y.all() or not y.any():
        return np.nan
    r = pd.Series(x).rank().to_numpy()
    return (r[y].sum() - y.sum() * (y.sum() + 1) / 2) / (y.sum() * (~y).sum())


def whipsaw_features(t: pd.DataFrame, periods: dict) -> pd.DataFrame:
    """Per feature: median for quick (<60 min) vs held trades, and AUC for 'quick' and for 'net loss' in each period."""
    rows = []
    for f in NUMERIC + ["dte", "weekday"]:
        c = f"f_{f}"
        row = {"Feature": LABEL[f], "Median quick (<60m)": t.loc[t["Duration (min)"] < 60, c].median(),
               "Median held (>=60m)": t.loc[t["Duration (min)"] >= 60, c].median()}
        for p, (a, b) in periods.items():
            s = t[(pd.to_datetime(t["Date"]) >= a) & (pd.to_datetime(t["Date"]) <= b)]
            row[f"AUC quick {p}"] = _auc(s[c].to_numpy(float), (s["Duration (min)"] < 60).to_numpy())
            row[f"AUC loss {p}"] = _auc(s[c].to_numpy(float), (s["Net P&L"] <= 0).to_numpy())
        rows.append(row)
    return pd.DataFrame(rows).round(3)


# ------------------------------------------------------------------ filters
@dataclass(frozen=True)
class Filt:
    feature: str
    op: str
    thr: float

    def blocks(self, v) -> bool:
        if v is None or (isinstance(v, float) and np.isnan(v)):
            return False
        return {">": v > self.thr, "<": v < self.thr, "==": v == self.thr, "<=": v <= self.thr}[self.op]

    def mask(self, t: pd.DataFrame) -> pd.Series:
        v = t[f"f_{self.feature}"]
        if self.op == "==":
            return v == self.thr
        return {">": v > self.thr, "<": v < self.thr, "<=": v <= self.thr}[self.op].fillna(False)

    @property
    def name(self) -> str:
        thr = f"{self.thr:g}" if not isinstance(self.thr, bool) else str(self.thr)
        return f"skip if {LABEL[self.feature]} {self.op} {thr}"


def candidate_filters(t_is: pd.DataFrame) -> list[Filt]:
    out = []
    for f in NUMERIC:
        v = t_is[f"f_{f}"].dropna()
        for q in np.arange(0.05, 0.96, 0.05):
            thr = float(np.round(v.quantile(q), 3))
            out += [Filt(f, ">", thr), Filt(f, "<", thr)]
    out += [Filt("weekday", "==", d) for d in range(5)] + [Filt("dte", "==", 0), Filt("dte", "<=", 1)]
    out += [Filt("r1_first_cross", "==", True), Filt("r1_first_cross", "==", False)]
    return list(dict.fromkeys(out))


def evaluate(t: pd.DataFrame, block: pd.Series, col: str = "Net P&L") -> dict:
    x = t[col]
    keep = x[~block]
    win, loss = x > 0, x <= 0
    pf = lambda s: s[s > 0].sum() / -s[s <= 0].sum() if (s <= 0).any() else np.nan
    return {"Losses removed": int((block & loss).sum()), "Losses removed Rs": round(-x[block & loss].sum()),
            "Winners removed": int((block & win).sum()), "Winners removed Rs": round(x[block & win].sum()),
            "Winner Rs removed %": round(100 * x[block & win].sum() / x[win].sum(), 1) if x[win].sum() else 0,
            "Net change": round(-x[block].sum()), "Base PF": round(pf(x), 3), "New PF": round(pf(keep), 3),
            "Base win %": round(100 * (x > 0).mean(), 1), "New win %": round(100 * (keep > 0).mean(), 1),
            "Trades left": int((~block).sum())}


def accepted(e: dict, max_win_pct: float) -> bool:
    return e["Net change"] > 0 and e["New PF"] > e["Base PF"] and e["Winner Rs removed %"] <= 100 * max_win_pct


def screen(t: pd.DataFrame, cfg: dict, min_blocked: int = 10) -> tuple[pd.DataFrame, list, list]:
    """Choose on in-sample, check out-of-sample. Returns (table, IS-accepted singles, chosen set)."""
    a = cfg["analysis"]
    d = pd.to_datetime(t["Date"])
    t_is = t[(d >= a["in_sample"][0]) & (d <= a["in_sample"][1])]
    t_oos = t[(d >= a["out_sample"][0]) & (d <= a["out_sample"][1])]
    best: dict[tuple, tuple] = {}
    for fl in candidate_filters(t_is):
        m = fl.mask(t_is)
        if m.sum() < min_blocked:
            continue
        e = evaluate(t_is, m)
        if accepted(e, a["max_winner_rs_removed"]):
            key = (fl.feature, fl.op if fl.op in (">", "<") else f"{fl.op}{fl.thr}")
            if key not in best or e["Net change"] > best[key][1]["Net change"]:
                best[key] = (fl, e)
    singles = sorted(best.values(), key=lambda z: -z[1]["Net change"])
    rows = []
    for fl, e in singles:
        o = evaluate(t_oos, fl.mask(t_oos))
        f = evaluate(t, fl.mask(t))
        rows.append({"Filter": fl.name, **{f"IS {k}": v for k, v in e.items()},
                     **{f"OOS {k}": v for k, v in o.items()}, **{f"ALL {k}": v for k, v in f.items()},
                     "OOS improves": o["Net change"] > 0 and o["New PF"] > o["Base PF"]})
    # pairs of IS-accepted filters (different features), still judged on IS only
    pairs = []
    for (f1, _), (f2, _) in itertools.combinations(singles[:15], 2):
        if f1.feature == f2.feature:
            continue
        m = f1.mask(t_is) | f2.mask(t_is)
        e = evaluate(t_is, m)
        if accepted(e, a["max_winner_rs_removed"]):
            pairs.append(((f1, f2), e))
    pairs.sort(key=lambda z: -z[1]["Net change"])
    for (f1, f2), e in pairs[:5]:
        o = evaluate(t_oos, f1.mask(t_oos) | f2.mask(t_oos))
        f = evaluate(t, f1.mask(t) | f2.mask(t))
        rows.append({"Filter": f"{f1.name} OR {f2.name}", **{f"IS {k}": v for k, v in e.items()},
                     **{f"OOS {k}": v for k, v in o.items()}, **{f"ALL {k}": v for k, v in f.items()},
                     "OOS improves": o["Net change"] > 0 and o["New PF"] > o["Base PF"]})
    table = pd.DataFrame(rows)
    # selection protocol: IS-best pair, else IS-best single; kept only if it also improves OOS
    chosen = []
    if pairs and table.loc[table["Filter"] == f"{pairs[0][0][0].name} OR {pairs[0][0][1].name}", "OOS improves"].iloc[0]:
        chosen = list(pairs[0][0])
    elif singles and table.loc[table["Filter"] == singles[0][0].name, "OOS improves"].iloc[0]:
        chosen = [singles[0][0]]
    return table, [s[0] for s in singles], chosen


def predicate(filters: list[Filt]):
    def keep(row, day, m):
        f = entry_features(row, day, m)
        return not any(fl.blocks(f[fl.feature]) for fl in filters)
    return keep


def verdict(cfg: dict, m: E.Market, base: pd.DataFrame, filtered: pd.DataFrame, chosen: list[Filt],
            is_accepted: list[Filt]) -> pd.DataFrame:
    rows = []
    fdays = {str(d): r for d, r in zip(filtered["Date"].astype(str), filtered.to_dict("records"))} if len(filtered) else {}
    pos = {ts: i for i, ts in enumerate(m.bars.index)}
    for _, r in base[base["Net P&L"] <= 0].iterrows():
        day = pd.Timestamp(r["Date"])
        feats = {k[2:]: r[k] for k in r.index if k.startswith("f_")}
        hit = [fl for fl in chosen if fl.blocks(feats[fl.feature])]
        other = [fl for fl in is_accepted if fl not in chosen and fl.blocks(feats[fl.feature])]
        blocked_winner = ""
        if hit:
            cands = E.candidates(cfg, m, day)
            wins = []
            for ts, row in cands.iterrows():
                if ts == r["_sig_ts"]:
                    continue
                f = entry_features(row, day, m)
                if any(fl.blocks(f[fl.feature]) for fl in chosen):
                    tr = E.simulate(cfg, m, day, pos[ts])
                    if tr is not None:
                        wins.append(tr["Net P&L"] > 0)
            blocked_winner = "Y" if any(wins) else "N"
        rep = fdays.get(str(r["Date"]))
        rows.append({"T.Id": r["T.Id"], "Date": r["Date"], "Entry time": r["Entry time"], "Loss Rs": r["Net P&L"],
                     "Comment": r["Comment"],
                     "Avoidable?": f"Yes by filter: {' + '.join(fl.name for fl in hit)}" if hit else "No - normal cost of trend system",
                     "Filter blocked a winning signal that day? (Y/N)": blocked_winner,
                     "Filtered run trade that day": "" if not hit else ("none" if rep is None else f"{rep['Entry time']} net {rep['Net P&L']:,.0f}"),
                     "Also caught by IS-only filters (rejected OOS)": "; ".join(fl.name for fl in other[:3])})
    return pd.DataFrame(rows)
