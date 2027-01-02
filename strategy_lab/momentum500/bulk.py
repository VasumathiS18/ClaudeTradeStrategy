"""Read a CSV or Excel file of buys and sales, as typed by the user or saved by a broker, into plain rows. Nothing is saved here."""
import csv
import io
import math
import re
import zipfile
from datetime import date, datetime

# heading, letters and digits only -> field. The first match in a file wins.
HEADINGS = {
    "s": ["symbol", "nsesymbol", "tradingsymbol", "ticker", "stock", "stockname", "stocksymbol", "scrip", "script", "scriptname", "scripname", "scripsymbol", "name", "company", "companyname", "security", "securityname", "instrument"],
    "isin": ["isin", "isincode", "isinoptional", "isinno", "isinnumber"],
    "date": ["date", "tradedate", "buydate", "purchasedate", "transactiondate", "dateofpurchase", "orderdate", "exchangetime"],
    "side": ["buyorsell", "buysell", "side", "type", "tradetype", "transactiontype", "action", "transaction", "bs"],
    "shares": ["shares", "quantity", "qty", "noofshares", "numberofshares", "quantitylot", "tradedquantity", "buyqty", "buyquantity"],
    "price": ["price", "pricepershare", "tradeprice", "buyprice", "rate", "averageprice", "avgprice", "purchaseprice", "averagebuyprice", "pricers", "tradedprice"],
}
NEEDED = {"date": "Date", "shares": "Shares", "price": "Price per share"}
SIDES = {**dict.fromkeys(("b", "buy", "bought", "purchase", "purchased"), "buy"), **dict.fromkeys(("s", "sell", "sold", "sale"), "sell")}
ROWS = 5000


class Unreadable(ValueError):
    pass


def sheets(raw: bytes, name: str) -> list[list[list]]:
    if name.lower().endswith((".xlsx", ".xlsm")):
        try:
            from openpyxl import load_workbook
        except ImportError:
            raise Unreadable("Excel files need a part that is not installed here. Save the sheet as CSV and choose that file.") from None
        try:
            book = load_workbook(io.BytesIO(raw), read_only=True, data_only=True)
            return [[list(r) for _, r in zip(range(ROWS + 40), s.iter_rows(values_only=True))] for s in book.worksheets]
        except (zipfile.BadZipFile, KeyError, ValueError, OSError):
            raise Unreadable("This Excel file cannot be read. It may have a password. Save the sheet as CSV and choose that file.") from None
    if name.lower().endswith(".xls") or raw[:2] == b"PK":
        raise Unreadable("Save the sheet as .xlsx or CSV and choose that file.")
    for code in ("utf-16",) if raw[:2] in (b"\xff\xfe", b"\xfe\xff") else ("utf-8-sig", "cp1252"):
        try:
            text = raw.decode(code)
            break
        except UnicodeError:
            continue
    else:
        raise Unreadable("This file cannot be read. Choose a CSV or .xlsx file.")
    head = text[:4000]
    return [[r for _, r in zip(range(ROWS + 40), csv.reader(io.StringIO(text), delimiter=max(",;\t|", key=head.count)))]]


def heading(row: list) -> dict:
    keys = [re.sub(r"[^a-z0-9]", "", str(x or "").lower()) for x in row]
    found = {}
    for f, names in HEADINGS.items():
        at = next((keys.index(n) for n in names if n in keys), None)
        if at is not None:
            found[f] = at
    return found


def day_first(texts: list[str]) -> bool:
    """Indian order unless the file itself shows the other one."""
    pairs = [(int(a), int(b)) for a, b in (m.groups() for m in (re.match(r"(\d{1,2})[-/. ](\d{1,2})[-/. ]\d{2,4}", t) for t in texts) if m)]
    return any(a > 12 for a, _ in pairs) or not any(b > 12 for _, b in pairs)


def to_date(x, first: bool) -> str | None:
    if isinstance(x, (datetime, date)):
        return x.strftime("%Y-%m-%d")
    t = re.sub(r"[T ]\d{1,2}:\d{2}.*$", "", str(x or "").strip())
    m = re.fullmatch(r"(\d{1,2})[-/. ](\d{1,2})[-/. ](\d{2}|\d{4})", t)
    try:
        if m:
            a, b, y = (int(v) for v in m.groups())
            return str(date(y + 2000 if y < 100 else y, *((b, a) if first else (a, b))))
        for form in ("%Y-%m-%d", "%Y/%m/%d", "%d-%b-%Y", "%d-%b-%y", "%d-%B-%Y", "%b-%d-%Y", "%B-%d-%Y"):
            try:
                return str(datetime.strptime(re.sub(r"[ ,]+", "-", t) if form[1] in "dbB" else t, form).date())
            except ValueError:
                continue
    except ValueError:
        pass
    return None


def to_number(x) -> float | None:
    if isinstance(x, (int, float)) and not isinstance(x, bool):
        return float(x) if math.isfinite(x) else None
    t = re.sub(r"(?i)[,\s₹]|^rs\.?|inr", "", str(x or ""))
    try:
        return float(t) if math.isfinite(float(t)) else None
    except ValueError:
        return None


def parse(raw: bytes, name: str) -> tuple[list[dict], list[str]]:
    """(rows with their line in the file, things to tell the reader)."""
    best, start, body = {}, 0, []
    for rows in sheets(raw, name):
        for i, r in enumerate(rows[:40]):
            h = heading(r)
            if len(h) > len(best) and ("s" in h or "isin" in h):
                best, start, body = h, i, rows
    lost = [v for k, v in NEEDED.items() if k not in best] + ([] if "s" in best or "isin" in best else ["Symbol"])
    if lost:
        raise Unreadable(f"No column found for: {', '.join(lost)}. The first row must hold the column names, as in the template.")
    if len(body) - start - 1 > ROWS:
        raise Unreadable(f"The file has more than {ROWS} rows. Split it into smaller files.")
    cell = lambda r, f: r[best[f]] if f in best and best[f] < len(r) else None
    body = [(n, r) for n, r in enumerate(body[start + 1:], start + 2) if any(str(x if x is not None else "").strip() for x in r)]
    texts = [str(cell(r, "date") or "") for _, r in body]
    first, out = day_first(texts), []
    for n, r in body:
        side = re.sub(r"[^a-z]", "", str(cell(r, "side") or "").lower())
        row = {"n": n, "s": str(cell(r, "s") or "").strip(), "isin": str(cell(r, "isin") or "").strip().upper(), "date": to_date(cell(r, "date"), first),
               "side": SIDES.get(side) if "side" in best else "buy", "shares": to_number(cell(r, "shares")), "price": to_number(cell(r, "price"))}
        bad = []
        if not row["s"] and not row["isin"]:
            bad.append("no stock")
        if row["date"] is None:
            bad.append("the date cannot be read")
        if row["side"] is None:
            bad.append("write Buy or Sell")
        if row["shares"] is None:
            bad.append("no number of shares")
        if row["price"] is None:
            bad.append("no price")
        out.append({**row, "bad": bad})
    if not out:
        raise Unreadable("The file has column names but no rows.")
    notes = [] if "side" in best else ["There is no Buy or sell column, so every row is taken as a buy."]
    if any(re.match(r"\d{1,2}[-/. ]\d{1,2}[-/. ]", t) for t in texts):
        notes.append(f"Dates are read as {'day, month, year' if first else 'month, day, year'}.")
    return out, notes
