"""Download daily adjusted prices for the current S&P 500 members plus SPY.

Note: using *current* members introduces survivorship bias (companies that
went bankrupt or were removed are missing). We handle this by benchmarking
against an equal-weight portfolio of the same universe, which carries the
same bias, so the model's *excess* return over it is the fair number.
"""
import io
import urllib.request

import pandas as pd
import yfinance as yf

START = "2000-01-01"
OUT = "data/prices.parquet"


def sp500_tickers():
    url = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    html = urllib.request.urlopen(req, timeout=30).read().decode()
    table = pd.read_html(io.StringIO(html))[0]
    added = pd.DataFrame({
        "ticker": [t.replace(".", "-") for t in table["Symbol"]],
        "added": pd.to_datetime(table["Date added"], errors="coerce"),
    })
    import os
    os.makedirs("data", exist_ok=True)
    added.to_csv("data/added.csv", index=False)
    return sorted(added["ticker"])


def main():
    tickers = sp500_tickers() + ["SPY"]
    print(f"{len(tickers)} tickers")
    df = yf.download(tickers, start=START, auto_adjust=True, progress=False,
                     threads=True, group_by="column")
    close = df["Close"].astype("float32")
    volume = df["Volume"].astype("float32")
    long = (pd.concat({"close": close, "volume": volume}, axis=1)
              .stack(level=1, future_stack=True)
              .dropna(subset=["close"]))
    long.index.names = ["date", "ticker"]
    long = long.reset_index()
    long["ticker"] = long["ticker"].astype("category")
    import os
    os.makedirs("data", exist_ok=True)
    long.to_parquet(OUT)
    print(long.shape, long["date"].min(), long["date"].max(),
          long["ticker"].nunique(), "tickers with data")


if __name__ == "__main__":
    main()
