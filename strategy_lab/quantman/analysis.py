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


entry_features = E.entry_features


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


def _eval2(t: pd.DataFrame, block: pd.Series) -> dict:
    """Evaluate a block mask on Net Rs and on lot-normalised Net Pts."""
    r, p = evaluate(t, block, "Net P&L"), evaluate(t, block, "Net Pts")
    out = {f"{k}": v for k, v in r.items()}
    out.update({"Pts " + k.replace(" Rs", ""): v for k, v in p.items()
                if k in ("Losses removed Rs", "Winners removed Rs", "Winner Rs removed %", "Net change", "Base PF", "New PF")})
    return out


def _passes(e: dict, max_win_pct: float) -> bool:
    """Accepted on Rs AND on lot-normalised points."""
    pts = {"Net change": e["Pts Net change"], "New PF": e["Pts New PF"], "Base PF": e["Pts Base PF"],
           "Winner Rs removed %": e["Pts Winner removed %"]}
    return accepted(e, max_win_pct) and accepted(pts, max_win_pct)


def _oos_ok(e: dict) -> bool:
    return e["Pts Net change"] > 0 and e["Pts New PF"] > e["Pts Base PF"]


def screen(t: pd.DataFrame, cfg: dict, min_blocked: int = 10, top_n: int = 3) -> dict:
    """v2 protocol: every single filter that passes the IS rule (on Rs and Pts) goes to the OOS check; OOS passers
    are ranked by OOS PF on lot-normalised points; the best pair is built from OOS passers (different features).
    Note: ranking on OOS makes 2024-26 a selection period, no longer an independent test."""
    a = cfg["analysis"]
    d = pd.to_datetime(t["Date"])
    t_is = t[(d >= a["in_sample"][0]) & (d <= a["in_sample"][1])]
    t_oos = t[(d >= a["out_sample"][0]) & (d <= a["out_sample"][1])]
    best: dict[tuple, tuple] = {}
    for fl in candidate_filters(t_is):
        m = fl.mask(t_is)
        if m.sum() < min_blocked:
            continue
        e = _eval2(t_is, m)
        if _passes(e, a["max_winner_rs_removed"]):
            key = (fl.feature, fl.op if fl.op in (">", "<") else f"{fl.op}{fl.thr}")
            if key not in best or e["Pts Net change"] > best[key][1]["Pts Net change"]:
                best[key] = (fl, e)
    singles = sorted(best.values(), key=lambda z: -z[1]["Pts Net change"])
    rows, oos_pass = [], []
    for rank, (fl, e) in enumerate(singles, 1):
        o, f = _eval2(t_oos, fl.mask(t_oos)), _eval2(t, fl.mask(t))
        ok = _oos_ok(o)
        if ok:
            oos_pass.append((fl, o))
        rows.append({"Filter": fl.name, "IS rank": rank, **{f"IS {k}": v for k, v in e.items()},
                     **{f"OOS {k}": v for k, v in o.items()}, **{f"ALL {k}": v for k, v in f.items()}, "OOS improves": ok})
    oos_pass.sort(key=lambda z: -z[1]["Pts New PF"])
    pairs = []
    for (f1, _), (f2, _) in itertools.combinations(oos_pass, 2):
        if f1.feature == f2.feature:
            continue
        o = _eval2(t_oos, f1.mask(t_oos) | f2.mask(t_oos))
        e = _eval2(t_is, f1.mask(t_is) | f2.mask(t_is))
        if _oos_ok(o) and _passes(e, a["max_winner_rs_removed"]):
            pairs.append(((f1, f2), e, o))
    pairs.sort(key=lambda z: -z[2]["Pts New PF"])
    for (f1, f2), e, o in pairs[:5]:
        f = _eval2(t, f1.mask(t) | f2.mask(t))
        rows.append({"Filter": f"{f1.name} OR {f2.name}", "IS rank": None, **{f"IS {k}": v for k, v in e.items()},
                     **{f"OOS {k}": v for k, v in o.items()}, **{f"ALL {k}": v for k, v in f.items()}, "OOS improves": True})
    return {"table": pd.DataFrame(rows), "is_accepted": [s[0] for s in singles],
            "oos_ranked": [f for f, _ in oos_pass], "top": [f for f, _ in oos_pass[:top_n]],
            "best_pair": list(pairs[0][0]) if pairs else []}


def predicate(filters: list[Filt]):
    def keep(row, day, m):
        f = entry_features(row, day, m)
        return not any(fl.blocks(f[fl.feature]) for fl in filters)
    return keep


def verdict(cfg: dict, m: E.Market, base: pd.DataFrame, filtered: pd.DataFrame, chosen: list[Filt],
            is_accepted: list[Filt]) -> pd.DataFrame:
    rows = []
    fdays = {str(d): r for d, r in zip(filtered["Date"].astype(str), filtered.to_dict("records"))} if len(filtered) else {}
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
                    tr = E.simulate(cfg, m, day, row)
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
