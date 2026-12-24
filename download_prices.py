#!/usr/bin/env python3
"""Download the same price series from Yahoo Finance (optional).

The paper uses data/frozen_snapshot_2026.pkl. Yahoo revises its adjusted prices, so a new
download will not match that file exactly. Use this only to test on fresh or longer data;
run_experiments.py accepts only the frozen snapshot unless you change SNAPSHOT_SHA256.

  pip install yfinance
  python download_prices.py data/new_snapshot.pkl --end 2026-05-15
"""

import argparse
import pickle
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import yfinance as yf

ASSETS = ["SPY", "QQQ", "IWM", "AAPL", "MSFT", "GOOGL", "JPM", "XLF", "BTC-USD", "ETH-USD",
          "EWJ", "EWG", "EEM", "GLD", "TLT"]
COLUMNS = ["Open", "High", "Low", "Close", "Volume"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out", type=Path)
    ap.add_argument("--start", default="2015-01-01")
    ap.add_argument("--end", default="2026-05-15")
    args = ap.parse_args()

    raw = {}
    for ticker in ASSETS:
        df = yf.download(ticker, start=args.start, end=args.end, auto_adjust=True, multi_level_index=False, progress=False)
        raw[ticker] = df[COLUMNS].replace([np.inf, -np.inf], np.nan).dropna()
        print(f"{ticker:8s}{len(raw[ticker]):6d} days")
    snapshot = {"raw_data": raw, "assets": ASSETS, "start_date": args.start, "end_date": args.end,
                "download_date": datetime.now(timezone.utc).strftime("%Y-%m-%d"), "yfinance_version": yf.__version__}
    args.out.write_bytes(pickle.dumps(snapshot, protocol=pickle.HIGHEST_PROTOCOL))
    print("wrote", args.out)


if __name__ == "__main__":
    main()
