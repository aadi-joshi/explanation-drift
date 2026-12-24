# Price data

`frozen_snapshot_2026.pkl` holds the daily prices behind every result in the paper. Yahoo Finance revises its adjusted
prices over time, so the results are tied to this file and not to a live download.

| | |
|---|---|
| Source | Yahoo Finance, through `yfinance` 1.2.0, adjusted prices |
| Downloaded | 7 July 2026 |
| Period | 2 January 2015 to 14 May 2026 (BTC-USD from 1 January 2015, ETH-USD from 9 November 2017) |
| Columns | Open, High, Low, Close, Volume |
| Size | 2,858 trading days per stock or ETF, 4,152 days for BTC-USD, 3,109 for ETH-USD |
| SHA-256 | `a50f6a8de2f9435f5ac265fe485064c714a75b0f382f2245840e315754b73e90` |

| Group | Tickers |
|---|---|
| U.S. equity | SPY, QQQ, IWM, AAPL, MSFT, GOOGL, JPM, XLF |
| Crypto | BTC-USD, ETH-USD |
| International equity | EWJ, EWG, EEM |
| Gold | GLD |
| U.S. Treasuries | TLT |

`run_experiments.py` checks the hash before it opens the file. To read it yourself:

```python
import pandas as pd
snapshot = pd.read_pickle("data/frozen_snapshot_2026.pkl")
spy = snapshot["raw_data"]["SPY"]      # DataFrame indexed by date
```

The prices are included only so that the results can be reproduced. They belong to their providers, are subject to Yahoo's
terms of use, and are not covered by the MIT License of the code.
