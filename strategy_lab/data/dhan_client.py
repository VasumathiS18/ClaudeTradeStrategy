"""Dhan client from environment + response checking. Data APIs only — no order calls."""
import os

from dotenv import load_dotenv
from dhanhq import DhanContext, dhanhq

from strategy_lab.config import ROOT

PLAN_INACTIVE_CODES = ("DH-902", "806")


class DataPlanInactive(RuntimeError):
    pass


class DhanDataError(RuntimeError):
    pass


def get_client() -> dhanhq:
    load_dotenv(ROOT / ".env")
    cid, tok = os.getenv("DHAN_CLIENT_ID"), os.getenv("DHAN_ACCESS_TOKEN")
    if not cid or not tok:
        raise SystemExit("Set DHAN_CLIENT_ID and DHAN_ACCESS_TOKEN in .env (see .env.example).")
    return dhanhq(DhanContext(cid, tok))


def check_response(resp: dict) -> dict | None:
    """Return the data payload, None for 'no data', raise for anything else."""
    if resp.get("status") == "success":
        return resp.get("data") or None
    remarks = str(resp.get("remarks", "")) + " " + str(resp.get("data", ""))
    if any(code in remarks for code in PLAN_INACTIVE_CODES):
        raise DataPlanInactive("Data API plan inactive — check dataPlan in Dhan profile.")
    # Dhan reports an empty range as a failure: DH-907 "...or no data present"
    if "DH-907" in remarks or "no data" in remarks.lower():
        return None
    raise DhanDataError(f"Dhan data request failed: {remarks.strip()[:300]}")
