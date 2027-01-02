"""Saved NSE files -> Market: one column per company through renames, prices adjusted, and who was in the NIFTY 500 each day.

NSE's prices (and its prev_close) are never adjusted, so every factor comes from the corporate actions list:
split and bonus exactly; demerger = open on the ex-date / last close before it; rights = the theoretical price after the issue.
A company's ISIN changes at most splits and its ticker at renames, so rows are joined ISIN -> symbol_map -> latest ticker.
"""
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from strategy_lab.momentum500.engine import Market
from strategy_lab.quantman.data import raw_dir

NUM = r"(\d+(?:\.\d+)?)"
BONUS = re.compile(rf"bonus\D*?{NUM}\s*:\s*{NUM}", re.I)
SPLIT = re.compile(rf"(?:split|splt|sub-?division).*?{NUM}.*?\bto\b.*?{NUM}", re.I)
RIGHTS = re.compile(rf"rights\D*?{NUM}\s*:\s*{NUM}(?:.*?(?:premium|@)\D*{NUM})?", re.I)


@dataclass
class Loaded:
    market: Market
    first: str                                             # earliest start date that has a year of prices before it
    folder: str
    notes: dict
    report: dict = field(default_factory=dict)             # what was adjusted or looks odd, for checking


def exact_factor(purpose: str) -> float | None:
    """Price factor of a split and/or bonus; None when the action is something else (also bonus debentures and preference shares)."""
    if re.search(r"ncrps|debenture|preference", purpose, re.I):
        return None
    f, b, s = 1.0, BONUS.search(purpose), SPLIT.search(purpose)
    if b:
        f *= float(b[2]) / (float(b[1]) + float(b[2]))
    if s and float(s[1]) > 0:
        f *= float(s[2]) / float(s[1])
    return f if b or s else None


def rights_factor(purpose: str, last: float, face: float) -> float | None:
    """Value left per share after new shares are offered below the market price."""
    m = RIGHTS.search(purpose)
    if not m or "debenture" in purpose.lower():
        return None
    new, old, price = float(m[1]), float(m[2]), float(m[3] or 0) + face
    return (old * last + new * price) / ((old + new) * last) if price < last else None


def folder_of(cfg: dict) -> Path:
    given = cfg["data"]["folder"]
    return Path(given) if given else raw_dir({"data": {"raw_dir": None}}) / "equity"


def price_files(folder: Path) -> list[Path]:
    """The unbroken run of yearly files that ends with the newest."""
    years = {int(f.stem[-4:]): f for f in folder.glob("universe_prices_*.parquet")}
    if not years:
        raise FileNotFoundError(f"No universe_prices_<year>.parquet in {folder}")
    y, out = max(years), []
    while y in years:
        out.append(years[y])
        y -= 1
    return out[::-1]


def company_keys(px: pd.DataFrame, smap: pd.DataFrame) -> pd.Series:
    """Latest known ticker of the company behind each price row."""
    known = smap.drop_duplicates("isin", keep="last").set_index("isin")["current_or_last_symbol"]
    key = px["isin"].map(known)
    lost = key.isna()
    if lost.any():                                         # an ISIN newer than the map: follow the ticker, else the ticker is the company
        ticker = px[~lost].assign(key=key[~lost]).sort_values("date").drop_duplicates("symbol", keep="last").set_index("symbol")["key"]
        key[lost] = px.loc[lost, "symbol"].map(ticker).fillna(px.loc[lost, "symbol"])
    return key


def spells(folder: Path, by_isin: dict) -> pd.DataFrame:
    """key, start, end (first day out; NaT = still in), with the changes made after the dataset's last day."""
    iv = pd.read_csv(folder / "membership" / "intervals_NIFTY500.csv", parse_dates=["start", "end"])
    new = []                                               # joined after the dataset's last day, still in
    s = iv.rename(columns={"current_symbol": "key"})[["key", "start", "end"]]
    for f in sorted((folder / "membership").glob("changes_NIFTY500_after_*.csv")):
        for c in pd.read_csv(f, parse_dates=["effective_date"]).sort_values("effective_date").itertuples():
            names = [k for k in (by_isin.get(c.isin), c.current_symbol, c.symbol) if isinstance(k, str)]
            if c.action == "add":
                new.append((names[0], c.effective_date))
                continue
            if any(k in names for k, _ in new):
                raise ValueError(f"{c.symbol} joins and leaves after the dataset's last day: extend spells()")
            row = s[s["key"].isin(names) & s["end"].isna()]
            if len(row) != 1:
                raise ValueError(f"{c.symbol} leaves on {c.effective_date.date()} but {len(row)} open spells match")
            s.loc[row.index, "end"] = c.effective_date
    for key, start in new:
        s.loc[len(s), ["key", "start"]] = [key, start]
    return s


def load(cfg: dict) -> Loaded:
    folder = folder_of(cfg)
    px = pd.concat([pd.read_parquet(f) for f in price_files(folder)], ignore_index=True)
    px["date"] = px["date"].astype("datetime64[ns]")
    smap = pd.read_csv(folder / "membership" / "symbol_map.csv")
    px["key"] = company_keys(px, smap)
    px = px.sort_values(["date", "key", "turnover_inr"])
    twice = int(px.duplicated(["date", "key"]).sum())
    px = px.drop_duplicates(["date", "key"], keep="last")
    newest = px.drop_duplicates("key", keep="last").set_index("key")["symbol"]                       # ticker shown on the page
    sp = spells(folder, {**dict(zip(smap["isin"], smap["current_or_last_symbol"])), **dict(zip(px["isin"], px["key"]))})

    bench = pd.read_parquet(folder / "benchmarks.parquet").pivot(index="date", columns="name", values="close")
    dates = pd.DatetimeIndex(np.sort(px["date"].unique()))
    sp = sp[sp["end"].isna() | (sp["end"] > dates[0])]
    missing = sorted(set(sp["key"]) - set(px["key"]))
    keys = sorted(set(sp["key"]) & set(px["key"]))
    col = {k: j for j, k in enumerate(keys)}
    px = px[px["key"].isin(col)]
    tickers = {r.symbol: newest[r.key] for r in px.drop_duplicates("symbol", keep="last").itertuples()}       # any ticker a company had -> the one shown
    grid = {c: px.pivot(index="date", columns="key", values=c).reindex(index=dates, columns=keys).to_numpy(float) for c in ("open", "close")}
    member = np.zeros((len(dates), len(keys)), bool)
    for k, a, b in sp[sp["key"].isin(col)].itertuples(index=False):
        member[dates.searchsorted(a):len(dates) if pd.isna(b) else dates.searchsorted(b), col[k]] = True

    factor, report = factors(cfg, folder, px, dates, keys, grid)
    m = Market(dates, [newest[k] for k in keys], grid["open"] * factor, grid["close"] * factor, factor, member,
               {n: bench[n].reindex(dates).ffill().to_numpy(float) for n in ("NIFTY 500", "NIFTY 50")})
    report.update(no_prices=missing, same_day_twice=twice, members=member.sum(1), tickers=tickers)
    lines = ["A demerger is treated as if the new company's shares were sold at the opening price that day and the money put back into the same stock.",
             f"{len(missing)} names that were in the index have no usable share prices and are never bought: {', '.join(missing)}." if missing else None]
    first = dates[0] + pd.DateOffset(years=1)
    return Loaded(m, str(first.date()), str(folder), {"lines": [x for x in lines if x]}, report)


def factors(cfg: dict, folder: Path, px: pd.DataFrame, dates: pd.DatetimeIndex, keys: list[str], grid: dict) -> tuple[np.ndarray, dict]:
    """Sessions x stocks factors that turn traded prices into adjusted ones, and a record of each."""
    col = {k: j for j, k in enumerate(keys)}
    ticker = px.sort_values("date").drop_duplicates("symbol", keep="last").set_index("symbol")["key"].to_dict()      # NSE files actions under the latest ticker
    listed = pd.read_csv(folder / "EQUITY_L.csv").rename(columns=str.strip)
    face = dict(zip(listed["SYMBOL"], listed["FACE VALUE"].astype(float)))
    last = pd.DataFrame(grid["close"]).ffill().to_numpy()
    out, done = np.ones((len(dates), len(keys))), []
    ca = pd.read_parquet(folder / "corporate_actions.parquet").drop_duplicates()
    acts = [(pd.Timestamp(a.ex_date), a.symbol, a.purpose, None) for a in ca.itertuples()]
    acts += [(pd.Timestamp(d), s, why, f) for d, s, f, why in cfg["data"].get("manual_factors", [])]
    for when, symbol, purpose, f in acts:
        j = col.get(ticker.get(symbol, symbol))
        if j is None or not dates[0] < when <= dates[-1]:
            continue
        i = dates.searchsorted(when)
        before, kind = last[i - 1, j], "manual"
        opens = grid["open"][i:i + 5, j]
        opens = opens[~np.isnan(opens)]
        if np.isnan(before) or not len(opens):
            continue
        if f is None:
            f, kind = exact_factor(purpose), "split/bonus"
        if f is None and re.search(r"demerger", purpose, re.I):
            f, kind = min(opens[0] / before, 1.0), "demerger"
        if f is None:
            f, kind = rights_factor(purpose, before, face.get(symbol, 0.0)), "rights"
        if f is None or f == 1:
            continue
        out[:i, j] *= f
        done.append({"date": str(when.date()), "symbol": symbol, "kind": kind, "purpose": purpose, "j": j, "factor": f, "move": opens[0] / before})
    table = pd.DataFrame(done, columns=["date", "symbol", "kind", "purpose", "j", "factor", "move"])
    table["gap"] = table["move"] / table.groupby(["date", "symbol"])["factor"].transform("prod") - 1                     # same-day actions count together
    move = pd.DataFrame(grid["close"] * out).ffill().pct_change().to_numpy()
    odd = [(str(dates[i].date()), keys[j], round(float(move[i, j]), 3)) for i, j in zip(*np.where(np.abs(np.nan_to_num(move)) > 0.35))]
    return out, {"actions": table, "odd_moves": odd}


def main() -> None:
    """Print what the loader did, for checking."""
    from strategy_lab.momentum500 import load_config
    g = load(load_config())
    m, r = g.market, g.report
    print(f"{g.folder}\n{len(m.dates)} sessions {m.dates[0].date()} to {m.dates[-1].date()}, {len(m.symbols)} companies, earliest test start {g.first}")
    n = pd.Series(r["members"], index=m.dates)
    print("Members with prices per session, lowest and highest by year:\n", n.groupby(n.index.year).agg(["min", "max"]).to_string())
    print("No prices:", r["no_prices"], "| same company twice in a day:", r["same_day_twice"])
    a = r["actions"]
    print(a["kind"].value_counts().to_string())
    print("Opening more than 15% from the expected price:\n", a[a["gap"].abs() > 0.15].to_string())
    print("Adjusted one-day moves beyond 35%:", r["odd_moves"])


if __name__ == "__main__":
    main()
