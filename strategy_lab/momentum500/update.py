"""Bring the saved NSE files up to date: new daily prices, index closes and corporate actions. Nothing is replaced until all of it is fetched, built and loads.

Membership files are never edited; differences from NSE's own list are only reported. Run: python -m strategy_lab.momentum500.update
"""
import io
import json
import re
import shutil
import threading
import time
import zipfile
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from strategy_lab.momentum500.data import Loaded, exact_factor, folder_of, load, price_files

ARCHIVE = "https://nsearchives.nseindia.com/content/"
ACTIONS_PAGE = "https://www.nseindia.com/companies-listing/corporate-filings-actions"
ACTIONS = "https://www.nseindia.com/api/corporates-corporateActions?index=equities&from_date={:%d-%m-%Y}&to_date={:%d-%m-%Y}"
INDEX = "https://www.niftyindices.com/BackPage/"
PRICE_COLUMNS = dict(TradDt="date", TckrSymb="symbol", ISIN="isin", SctySrs="series", OpnPric="open", HghPric="high", LwPric="low", ClsPric="close",
                     PrvsClsgPric="prev_close", TtlTradgVol="volume", TtlTrfVal="turnover_inr")
SHARES = ["EQ", "BE", "BZ"]                                # ordinary shares; other series under the same ticker are warrants, bonds and the like
KEPT_ACTIONS = (r"split|splt|\bfv\b|face value|divided|sub-?\s?division|consolidation|bonus|rights|demerger|de-merger|scheme|arrangement|spin"
                r"|dividend|\bdiv\b|dividen|divdend|dividned|distribution|capital reduction|reduction")
busy = threading.Lock()


class Refused(RuntimeError):
    """The site does not want this request. Never retried or worked around."""


def polite_get():
    """get(url, form=None) -> bytes, or None when there is no such file. One request at a time with a pause between them."""
    s, last = requests.Session(), 0.0
    s.headers["User-Agent"] = "Mozilla/5.0"

    def get(url: str, form: str | None = None) -> bytes | None:
        nonlocal last
        host = url.split("/")[2]
        for again in (5, 15, 0):
            time.sleep(max(0.0, last + (3 if host == "www.nseindia.com" else 0.7) - time.time()))
            try:
                r = s.post(url, data=form, headers={"Content-Type": "application/json; charset=utf-8"}, timeout=60) if form else s.get(url, timeout=60)
                code = r.status_code
            except requests.RequestException:
                code = 0
            last = time.time()
            if code in (401, 403, 429):
                raise Refused(f"{host} refused the download (code {code}). Nothing was changed. Please try again later.")
            if code in (200, 404):
                return r.content if code == 200 else None
            time.sleep(again)
        raise ConnectionError(f"Could not download from {host}. Nothing was changed. Check the internet connection and try again.")
    return get


def nice(d) -> str:
    return f"{d:%a} {d.day} {d:%b %Y}"


def unusable(what: str) -> ValueError:
    return ValueError(f"{what} came back empty or in an unexpected form. Nothing was changed. Please try again later.")


def rows_of(raw: bytes | None, what: str) -> list[dict]:
    try:
        x = json.loads(raw)
        x = json.loads(x["d"]) if isinstance(x, dict) else x
    except (TypeError, ValueError, KeyError):
        x = None
    if not isinstance(x, list):
        raise unusable(what)
    return x


def day_prices(raw: bytes, day: date) -> pd.DataFrame:
    try:
        z = zipfile.ZipFile(io.BytesIO(raw))
        d = pd.read_csv(io.BytesIO(z.read(z.namelist()[0])), keep_default_na=False, low_memory=False).rename(columns=PRICE_COLUMNS)[list(PRICE_COLUMNS.values())]
    except (zipfile.BadZipFile, KeyError, ValueError):
        raise unusable(f"The price file for {nice(day)}") from None
    for c in ("symbol", "isin", "series"):
        d[c] = d[c].astype(str).str.strip()
    d = d[d["series"].isin(SHARES)].copy()
    if set(pd.to_datetime(d["date"]).dt.date) != {day}:
        raise unusable(f"The price file for {nice(day)}")
    d["date"] = pd.Timestamp(day)
    numbers = list(d.columns[4:])
    d[numbers] = d[numbers].apply(pd.to_numeric, errors="coerce")
    if d.isna().any(axis=None):
        raise unusable(f"The price file for {nice(day)}")
    return d


def index_closes(get, years: range, today: date) -> pd.DataFrame:
    out = []
    for y in years:
        for name in ("NIFTY 50", "NIFTY 500"):
            for suffix, page, when, value in (("", "getHistoricaldatatabletoString", "HistoricalDate", "CLOSE"),
                                              (" TRI", "getTotalReturnIndexString", "Date", "TotalReturnsIndex")):
                form = json.dumps({"cinfo": f"{{'name':'{name}','startDate':'01-Jan-{y}','endDate':'{min(today, date(y, 12, 31)):%d-%b-%Y}','indexName':'{name}'}}"})
                for x in rows_of(get(INDEX + page, form), f"The {name} closes"):
                    out.append((pd.to_datetime(x[when], format="%d %b %Y"), name + suffix, float(str(x[value]).replace(",", ""))))
    return pd.DataFrame(out, columns=["date", "name", "close"]).drop_duplicates(["date", "name"])


def actions_between(get, start: date, end: date) -> pd.DataFrame:
    get(ACTIONS_PAGE)                                      # the list is only served to a visitor of its page
    out, a = [], start
    while a <= end:
        b = min((a.replace(day=1) + timedelta(days=32)).replace(day=1) - timedelta(days=1), end)
        out += [(x.get("exDate"), x["symbol"].strip(), (x.get("subject") or "").strip()) for x in rows_of(get(ACTIONS.format(a, b)), "The corporate actions list")
                if x.get("series") in SHARES]
        a = b + timedelta(days=1)
    d = pd.DataFrame(out, columns=["ex_date", "symbol", "purpose"])
    d["ex_date"] = pd.to_datetime(d["ex_date"], format="%d-%b-%Y", errors="coerce")
    return d[d["ex_date"].notna() & d["purpose"].str.contains(KEPT_ACTIONS, case=False, regex=True)]


def ours(folder: Path, rows: pd.DataFrame, known: pd.DataFrame) -> pd.Series:
    """Which new price rows belong to a company that was ever in the NIFTY 500.

    By ISIN, so a reused ticker cannot leak in. An ISIN never seen before counts when its ticker was ours within a year."""
    m = folder / "membership"
    smap, later = pd.read_csv(m / "symbol_map.csv"), [pd.read_csv(f) for f in sorted(m.glob("changes_NIFTY500_after_*.csv"))]
    names = set(pd.read_csv(m / "intervals_NIFTY500.csv")["current_symbol"]).union(*(x["current_symbol"] for x in later))
    isins = set(smap.loc[smap["current_or_last_symbol"].isin(names), "isin"]).union(known["isin"], *(x["isin"] for x in later))
    recent = known[known["date"] > rows["date"].min() - pd.DateOffset(years=1)]
    return rows["isin"].isin(isins) | (~rows["isin"].isin(smap["isin"]) & rows["symbol"].isin(recent["symbol"]))


def put_back(work: Path, folder: Path) -> None:
    """Undo a replacement that did not finish, also one cut short by a power failure."""
    old = work / "old"
    if old.exists():
        for name in json.loads((old / "files.json").read_text()):
            if (old / name).exists():
                shutil.copy2(old / name, folder / name)
            else:
                (folder / name).unlink(missing_ok=True)
        old.rename(work / "undone")                        # a half-deleted backup must never be used again
    shutil.rmtree(work, ignore_errors=True)


def replace_and_load(cfg: dict, folder: Path, work: Path, new: dict) -> Loaded:
    """Swap in the new files, and put the old ones back unless everything then loads."""
    for sub in ("new", "saving"):
        (work / sub).mkdir(parents=True, exist_ok=True)
    for name, d in new.items():
        d.to_csv(work / "new" / name, index=False) if name.endswith(".csv") else d.to_parquet(work / "new" / name, index=False)
        if (folder / name).exists():
            shutil.copy2(folder / name, work / "saving" / name)
    (work / "saving" / "files.json").write_text(json.dumps(list(new)))
    (work / "saving").rename(work / "old")                 # from here until "done", put_back() restores the old files
    try:
        for name in new:
            (work / "new" / name).replace(folder / name)
        g = load(cfg)
        (work / "old").rename(work / "done")
    except BaseException:
        put_back(work, folder)
        raise
    shutil.rmtree(work, ignore_errors=True)
    return g


def update(cfg: dict, say=print, get=None, today: date | None = None) -> tuple[Loaded, list[str]]:
    """Fetch what is new, and return the loaded data and what the reader should know."""
    if not busy.acquire(blocking=False):
        raise RuntimeError("An update is already running.")
    try:
        return _update(cfg, say, get or polite_get(), today or date.today())
    finally:
        busy.release()


def _update(cfg: dict, say, get, today: date) -> tuple[Loaded, list[str]]:
    folder = folder_of(cfg)
    work = folder / "_update"
    put_back(work, folder)
    known = pd.concat([pd.read_parquet(f, columns=["date", "symbol", "isin"]) for f in price_files(folder)], ignore_index=True)
    have = set(known["date"].dt.date)
    newest = max(have)
    new, lines = {}, []

    say("Index closes…")
    bench = pd.read_parquet(folder / "benchmarks.parquet")
    since = pd.Timestamp(min(newest, bench["date"].max().date()).year, 1, 1)
    fresh = index_closes(get, range(since.year, today.year + 1), today)
    was = bench[bench["date"] >= since]
    if len(was.merge(fresh, on=["date", "name"])) < len(was):
        raise unusable("The list of index closes")
    merged = pd.concat([bench[bench["date"] < since], fresh.astype(bench.dtypes)]).sort_values(["name", "date"]).reset_index(drop=True)
    if not merged.equals(bench):
        new["benchmarks.parquet"] = merged

    say("Daily prices…")
    opened = {d.date() for d in merged.loc[merged["name"] == "NIFTY 500", "date"] if d.date() > min(have)}
    weekdays = {d.date() for d in pd.bdate_range(newest + timedelta(days=1), today)}
    got, absent = [], []
    for day in sorted((opened - have) | weekdays):         # the index list also knows weekend sessions and gaps left by an earlier update
        raw = get(f"{ARCHIVE}cm/BhavCopy_NSE_CM_0_0_0_{day:%Y%m%d}_F_0000.csv.zip")
        if raw is None:
            absent.append(day)
            continue
        say(f"Daily prices: {nice(day)}")
        got.append(day_prices(raw, day))
    days = sorted(d["date"].iloc[0] for d in got)
    last = max([newest, *(d.date() for d in days)])
    if got:
        usual = (known["date"] == pd.Timestamp(newest)).sum()
        rows = pd.concat(got, ignore_index=True)
        mine = ours(folder, rows, known)
        for day, n in mine.groupby(rows["date"]).sum().items():
            if n < usual / 2:
                raise unusable(f"The price file for {nice(day)}")
        for year in sorted({d.year for d in days}):
            for stem, part in (("prices", rows), ("universe_prices", rows[mine])):
                f = folder / f"{stem}_{year}.parquet"
                shape = f if f.exists() else max(folder.glob(f"{stem}_*.parquet"))
                old = pd.read_parquet(shape)
                part = part[part["date"].dt.year == year].astype(old.dtypes)
                both = pd.concat([old, part]) if f.exists() else part
                new[f.name] = both.sort_values(["date", "symbol", "series"]).reset_index(drop=True)
        lines.append(f"Prices now run to {nice(last)}. Added {len(days)} {'day' if len(days) == 1 else 'days'}.")
    else:
        lines.append(f"No new prices. They run to {nice(last)}.")
    for day in absent:
        if day in opened and day < last:
            lines.append(f"Prices for {nice(day)} are missing although the market was open and later days are in. Update again later to retry.")
        elif day in opened or day > last:
            why = "the market was open, so" if day in opened else "a market holiday, or"
            lines.append(f"No price file for {nice(day)}: {why} NSE has yet to publish it.")
    lines += [f"The NIFTY close for {nice(d)} is not published yet, so the close before it is used." for d in days if d.date() not in opened]

    say("Corporate actions…")
    start = min(newest, today).replace(day=1)
    end = ((today.replace(day=1) + timedelta(days=32)).replace(day=1) + timedelta(days=31)).replace(day=1) - timedelta(days=1)
    acts = pd.read_parquet(folder / "corporate_actions.parquet")
    spell = acts["ex_date"].between(pd.Timestamp(start), pd.Timestamp(end))
    found = actions_between(get, start, end)
    if spell.any() and found.empty:
        raise unusable("The corporate actions list")
    order = ["ex_date", "symbol", "purpose"]
    found = found.astype(acts.dtypes).drop_duplicates().sort_values(order).reset_index(drop=True)
    if not found.equals(acts[spell].sort_values(order).reset_index(drop=True)):
        new["corporate_actions.parquet"] = pd.concat([acts[~spell], found]).sort_values(["ex_date", "symbol"], kind="stable").reset_index(drop=True)

    say("NSE's list of companies…")
    official, listed = (get(ARCHIVE + x) for x in ("indices/ind_nifty500list.csv", "equities/EQUITY_L.csv"))
    if listed:
        text = dict(dtype=str, keep_default_na=False)
        old, listed = pd.read_csv(folder / "EQUITY_L.csv", **text), pd.read_csv(io.BytesIO(listed), **text)
        if list(listed) != list(old) or len(listed) < len(old) / 2:
            raise unusable("NSE's list of companies")
        extra = listed[~listed["SYMBOL"].isin(old["SYMBOL"])]
        if len(extra):                                     # known companies keep their saved face value: past rights issues were priced with it
            new["EQUITY_L.csv"] = pd.concat([old, extra])

    say("Checking…")
    g = replace_and_load(cfg, folder, work, new) if new else load(cfg)
    return g, lines + checks(g, known, pd.concat(got) if got else None, days, found, official, listed)


def checks(g: Loaded, known: pd.DataFrame, rows: pd.DataFrame | None, days: list, acts: pd.DataFrame, official: bytes | None, listed: pd.DataFrame | None) -> list[str]:
    """Things a person should look at. Only the new days, except the comparison with NSE's current list."""
    m, out = g.market, []
    members = {m.symbols[j] for j in np.flatnonzero(m.member[-1])}
    if rows is not None:
        at = [m.dates.get_loc(d) for d in days]
        for i in at:
            gone = [m.symbols[j] for j in np.flatnonzero(m.member[i] & np.isnan(m.close[i]))]
            if gone:
                out.append(f"No trade on {nice(m.dates[i])} in these NIFTY 500 shares: {', '.join(gone)}.")
        seen = known.sort_values("date")
        ticker, isin = (seen.drop_duplicates(k, keep="last").set_index(k)[v].to_dict() for k, v in (("isin", "symbol"), ("symbol", "isin")))
        for r in rows.sort_values("date").drop_duplicates(["symbol", "isin"]).itertuples():
            if r.symbol in members and ticker.get(r.isin, r.symbol) != r.symbol:
                out.append(f"{ticker[r.isin]} now trades as {r.symbol}.")
            elif r.symbol in members and isin.get(r.symbol, r.isin) != r.isin:
                out.append(f"{r.symbol} has a new ISIN, {r.isin}, often after a split. Check that its price is adjusted.")
        for a in acts[acts["ex_date"].isin(days)].itertuples():
            if a.symbol in m.symbols and re.search(r"sch?eme|arr?angement|de-merger", a.purpose, re.I) and exact_factor(a.purpose) is None:
                out.append(f"{a.symbol} filed \"{a.purpose}\" for {nice(a.ex_date)}. If it is a demerger, its price is not adjusted yet.")
        when = {str(d.date()) for d in days}
        out += [f"{s} moved {x:+.0%} on {d} after known splits and bonuses. Check for a missing one."
                for d, s, x in g.report["odd_moves"] if d in when]
    if official:
        try:
            now = pd.read_csv(io.BytesIO(official)).rename(columns=str.strip)
        except ValueError:                                 # the new prices are already in place: say so below instead of failing
            now = pd.DataFrame()
        if "Symbol" not in now or len(now) < 400:
            return out + ["NSE's NIFTY 500 list could not be read, so the members were not compared."]
        joined, left = sorted(set(now["Symbol"]) - members - set(g.report["no_prices"])), sorted(members - set(now["Symbol"]))
        if joined:
            out.append(f"In NSE's NIFTY 500 list but not in our members: {', '.join(joined)}.")
        if left:
            out.append(f"In our members but not in NSE's NIFTY 500 list: {', '.join(left)}.")
        if joined or left:
            out.append("The membership file was not changed. Add these with their dates from the NSE notice.")
    else:
        out.append("NSE's NIFTY 500 list was not available, so the members were not compared.")
    if listed is not None:
        unlisted = sorted(members - set(listed["SYMBOL"]))
        if unlisted:
            out.append(f"Members whose ticker is not in NSE's list of companies, perhaps renamed: {', '.join(unlisted)}.")
    return out


def main() -> None:
    from strategy_lab.momentum500 import load_config
    try:
        _, lines = update(load_config())
    except (RuntimeError, OSError, ValueError) as e:
        raise SystemExit(str(e)) from None
    print(*lines, sep="\n")


if __name__ == "__main__":
    main()
