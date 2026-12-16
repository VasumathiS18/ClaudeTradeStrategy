"""Download the rolling options panel (ATM±N, CE+PE, 1-min) for a symbol. Resumable.

    python -m strategy_lab.run_options_download --symbol NIFTY --start 2020-12-01
"""
import argparse

from strategy_lab.data.dhan_client import DataPlanInactive
from strategy_lab.data.options_fetch import download


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--symbol", default="NIFTY")
    ap.add_argument("--start", default="2020-12-01")
    ap.add_argument("--end")
    ap.add_argument("--flag", default="WEEK", choices=["WEEK", "MONTH"])
    ap.add_argument("--code", type=int, default=1)
    ap.add_argument("--strikes", type=int, default=10)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--rps", type=float, default=3.0)
    a = ap.parse_args()
    try:
        download(a.symbol, a.start, a.end, a.flag, a.code, a.strikes, a.workers, a.rps)
    except DataPlanInactive as e:
        raise SystemExit(str(e))


if __name__ == "__main__":
    main()
