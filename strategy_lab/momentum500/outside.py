"""NSE shares that were never in the NIFTY 500, for real portfolios only. The backtest never sees them.

prices_<year>.parquet holds every NSE share (main board). Only the companies somebody holds are read, and they join a copy of the market with member = False.
"""
import re
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from strategy_lab.momentum500.data import factors
from strategy_lab.momentum500.engine import Market

ISIN = re.compile(r"IN[A-Z0-9]{9}\d")
PRICES = "prices_[0-9]*.parquet"


def directory(g) -> dict:
    """Every company in the price files: ISIN -> latest ticker, any ticker -> latest ticker, latest ticker -> its ISINs. Made once per set of prices."""
    if "directory" in g.report:
        return g.report["directory"]
    parts = [pq.read_table(f, columns=["symbol", "isin", "date"]).group_by(["symbol", "isin"]).aggregate([("date", "min"), ("date", "max")]).to_pandas() for f in sorted(Path(g.folder).glob(PRICES))]
    out = {"isin": {}, "symbol": {}, "isins": {}, "last": {}}
    if parts:
        d = pd.concat(parts).groupby(["symbol", "isin"], as_index=False).agg(first=("date_min", "min"), last=("date_max", "max")).sort_values("first").reset_index(drop=True)
        top = list(range(len(d)))                                               # union of rows that are one company

        def root(i):
            while top[i] != i:
                i = top[i]
            return i
        for column in ("isin", "symbol"):
            for _, rows in d.groupby(column):
                for a, b in zip(rows.index, rows.index[1:]):
                    if column == "isin" or d["first"][b] - d["last"][a] < pd.Timedelta(days=400):             # a ticker unused for longer may be another company
                        top[root(b)] = root(a)
        d["who"] = [root(i) for i in d.index]
        names = d.sort_values("last").groupby("who").agg(name=("symbol", "last"), last=("last", "max"))
        for r in d.join(names[["name"]], on="who").sort_values("last").itertuples():                          # the newest user of a ticker wins
            out["isin"][r.isin] = out["symbol"][r.symbol] = r.name
        isins = d.groupby("who")["isin"].unique()
        for r in names.sort_values("last").itertuples():
            out["isins"][r.name], out["last"][r.name] = list(isins[r.Index]), r.last
    g.report["directory"] = out
    return out


def plain(name: str) -> str:
    return re.sub(r"[^a-z0-9]", "", re.sub(r"\b(limited|ltd|the)\b", "", str(name).lower().replace("&", "and")))


def companies(g) -> dict:
    """Full company name -> ticker, from NSE's list."""
    if "companies" not in g.report:
        f = Path(g.folder) / "EQUITY_L.csv"
        d = pd.read_csv(f, dtype=str).rename(columns=str.strip) if f.exists() else pd.DataFrame()
        g.report["companies"] = {plain(n): s.strip() for n, s in zip(d["NAME OF COMPANY"], d["SYMBOL"])} if "NAME OF COMPANY" in d else {}
    return g.report["companies"]


def latest(g, s: str) -> str:
    """Today's ticker of a stock that was saved under an older one."""
    return s if s in g.market.symbols else g.report.get("tickers", {}).get(s, s)


def find(g, text: str, isin: str = "") -> str | None:
    """Today's ticker for what a person or a broker's file calls a stock; None when there are no NSE prices for it."""
    s = re.sub(r"^(NSE|BSE)\s*:\s*|(-(EQ|BE|BZ)|\.(NS|BO|NSE|BSE))$", "", str(text or "").strip().upper())
    isin = str(isin or "").strip().upper() or (s if ISIN.fullmatch(s) else "")
    d = directory(g)
    if isin in d["isin"]:
        return latest(g, d["isin"][isin])
    for x in (s, companies(g).get(plain(text or ""))):
        if x and latest(g, x) in g.market.symbols:
            return latest(g, x)
        if x in d["symbol"]:
            return latest(g, d["symbol"][x])
    return None


def wide(g, cfg: dict, names) -> object:
    """g with the prices of these stocks added. g itself is not changed."""
    m = g.market
    missing = sorted({x for x in names if latest(g, x) not in m.symbols})
    if not missing:
        return g
    d = directory(g)
    keys = tuple(sorted({d["symbol"][x] for x in missing if x in d["symbol"] and latest(g, d["symbol"][x]) not in m.symbols}))
    if not keys:
        return g
    kept = g.report.setdefault("wide", {})
    if keys not in kept:
        company = {i: k for k in keys for i in d["isins"][k]}
        px = pd.concat([pd.read_parquet(f, filters=[("isin", "in", list(company))]) for f in sorted(Path(g.folder).glob(PRICES))], ignore_index=True)
        px["date"] = px["date"].astype("datetime64[ns]")
        px["key"] = px["isin"].map(company)
        px = px[px["date"].isin(m.dates)].sort_values(["date", "key", "turnover_inr"]).drop_duplicates(["date", "key"], keep="last")
        grid = {c: px.pivot(index="date", columns="key", values=c).reindex(index=m.dates, columns=list(keys)).to_numpy(float) for c in ("open", "close")}
        factor, report = factors(cfg, Path(g.folder), px, m.dates, list(keys), grid)
        acts = report["actions"]
        acts["j"] = acts["j"] + len(m.symbols)
        both = Market(m.dates, m.symbols + list(keys), np.hstack([m.open, grid["open"] * factor]), np.hstack([m.close, grid["close"] * factor]), np.hstack([m.factor, factor]),
                      np.hstack([m.member, np.zeros(factor.shape, bool)]), m.bench)
        kept.clear()                                       # one set at a time is enough
        kept[keys] = replace(g, market=both, report={**g.report, "wide": {}, "tickers": {**g.report.get("tickers", {}), **{s: n for s, n in d["symbol"].items() if n in keys and s not in m.symbols}},
                                                     "actions": pd.concat([g.report["actions"], acts], ignore_index=True), "odd": report["odd_moves"]})
    return kept[keys]
