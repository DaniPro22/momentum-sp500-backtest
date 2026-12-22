# Data

The market data are **not distributed** with this repository. Two files are expected here.

## `sp500_history.parquet`

Daily bars for every past and present S&P 500 member, 1990 to January 2026 (7,250,110 rows, 1,289 symbols). It was provided as course material and may be subject to a vendor licence. Any survivorship-free source with the same columns will work:

| Column | Type | Meaning |
|---|---|---|
| `date` | datetime | Trading day |
| `symbol` | string | Ticker, unique per company (delisted ones carry a date suffix) |
| `security_name` | string | Used to detect several share classes of one issuer |
| `sector` | string | GICS sector |
| `in_sp500` | 0 / 1 | Index membership **on that day** |
| `open`, `high`, `low`, `close` | float | Adjusted for splits and dividends |
| `volume` | float | Shares traded |
| `unadjusted_close` | float | Only used in notebook 1 to check the adjustment |

## `reference.csv`

SPY adjusted close and the 13-week Treasury bill yield, from Yahoo Finance. Create it with:

```bash
python scripts/fetch_reference.py
```

Yahoo revises adjusted prices after every dividend, so the last decimals may differ from the published results.
