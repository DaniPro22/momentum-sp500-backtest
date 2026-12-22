"""Download SPY (dividend-adjusted) and the 13-week T-bill yield from Yahoo Finance.

Writes data/reference.csv with columns date, spy_adj_close and tbill_yield (percent).
"""

from __future__ import annotations

import json
import urllib.request
from pathlib import Path

import pandas as pd

URL = "https://query1.finance.yahoo.com/v8/finance/chart/{symbol}?period1={start}&period2={end}&interval=1d"
OUTPUT = Path(__file__).resolve().parents[1] / "data" / "reference.csv"


def download(symbol: str, field: str, start: str = "2013-12-01", end: str = "2026-02-28"):
    seconds = [int(pd.Timestamp(day, tz="UTC").timestamp()) for day in (start, end)]
    url = URL.format(symbol=symbol, start=seconds[0], end=seconds[1])
    request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(request, timeout=60) as response:
        chart = json.load(response)["chart"]["result"][0]
    block = chart["indicators"][field][0]
    stamps = pd.to_datetime(chart["timestamp"], unit="s", utc=True)
    dates = stamps.tz_convert("America/New_York").tz_localize(None).normalize()
    return pd.Series(block["adjclose" if field == "adjclose" else "close"], index=dates)


def main() -> None:
    table = pd.DataFrame(
        {
            "spy_adj_close": download("SPY", "adjclose"),
            "tbill_yield": download("%5EIRX", "quote"),
        }
    ).dropna(subset=["spy_adj_close"])
    table.index.name = "date"
    OUTPUT.parent.mkdir(exist_ok=True)
    table.to_csv(OUTPUT)
    print(f"{len(table):,} days written to {OUTPUT}: {table.index[0]:%F} to {table.index[-1]:%F}")


if __name__ == "__main__":
    main()
