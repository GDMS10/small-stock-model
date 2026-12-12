"""Weekly paper-trading tracker.

Each run:
  1. Refreshes price data.
  2. Scores past weeks' holdings whose 1-week window has finished
     (enter next trading day's close, exit 5 trading days later, same rule as
     the backtest) and appends them to tracking/results.csv.
  3. Retrains on all labelled data, ranks stocks at the latest weekly close,
     applies the same top-20 / keep-while-in-top-60 rule, and appends the new
     holdings to tracking/holdings.csv.
  4. Prints the running scoreboard: model vs SPY vs equal-weight universe.

This is paper trading only. Nothing is bought or sold.
"""
import os
import subprocess
import sys
from datetime import datetime

import numpy as np
import pandas as pd

import model as m

DIR = "tracking"
HOLD = os.path.join(DIR, "holdings.csv")
RES = os.path.join(DIR, "results.csv")


def log(msg):
    print(f"[{datetime.now():%Y-%m-%d %H:%M}] {msg}", flush=True)


def read(path, cols):
    if os.path.exists(path):
        return pd.read_csv(path, parse_dates=[c for c in cols if "date" in c])
    return pd.DataFrame(columns=cols)


def window_return(close, tickers, signal_date):
    """Return from close of next trading day to 5 trading days later."""
    idx = close.index
    pos = idx.searchsorted(signal_date, side="right")  # first day after signal
    if pos + m.REBAL_H >= len(idx):
        return None
    entry, exit_ = idx[pos], idx[pos + m.REBAL_H]
    px = close[[t for t in tickers if t in close.columns]]
    r = (px.loc[exit_] / px.loc[entry] - 1).dropna()
    return entry, exit_, r


def score_finished(close, spy, panel, hold, res):
    done = set(res["signal_date"]) if len(res) else set()
    rows = []
    dates = sorted(hold["signal_date"].unique())
    for i, d in enumerate(dates):
        if d in done:
            continue
        held = list(hold.loc[hold["signal_date"] == d, "ticker"])
        out = window_return(close, held, d)
        if out is None:
            continue                        # window not finished yet
        entry, exit_, r = out
        prev = set(hold.loc[hold["signal_date"] == dates[i - 1], "ticker"]) \
            if i > 0 else set()
        turnover = len(set(held) ^ prev) / m.TOP_N if prev else 1.0
        cost = turnover * m.COST_BPS / 1e4
        universe = list(panel.loc[panel["date"] == d, "ticker"])
        ew = window_return(close, universe, d)[2].mean() if universe else np.nan
        spy_r = spy.loc[exit_] / spy.loc[entry] - 1
        rows.append(dict(signal_date=d, entry_date=entry, exit_date=exit_,
                         model_ret=r.mean() - cost, spy_ret=spy_r, ew_ret=ew,
                         turnover=turnover / 2, n_held=len(r)))
    if rows:
        res = pd.concat([res, pd.DataFrame(rows)], ignore_index=True)
        log(f"scored {len(rows)} finished week(s)")
    return res


def new_picks(panel, hold):
    latest = panel["date"].max()
    if latest.to_period("W") >= pd.Timestamp.today().to_period("W"):
        log(f"week of {latest.date()} not finished yet, no new picks")
        return hold
    if len(hold) and latest in set(hold["signal_date"]):
        log(f"picks for {latest.date()} already logged, skipping")
        return hold
    tr = panel[panel["label"].notna()]
    booster = m.train(tr)
    now = panel[panel["date"] == latest].copy()
    now["score"] = booster.predict(now[m.FEATURES].values.astype("float32"))
    now = now.sort_values("score", ascending=False)
    ranked = list(now["ticker"])

    prev = set()
    if len(hold):
        last = hold["signal_date"].max()
        prev = set(hold.loc[hold["signal_date"] == last, "ticker"])
    keep = [t for t in ranked[:m.BUFFER] if t in prev][:m.TOP_N]
    new = [t for t in ranked if t not in keep][:m.TOP_N - len(keep)]
    picks = keep + new

    sel = now[now["ticker"].isin(picks)][["ticker", "score"]].copy()
    sel["rank"] = [ranked.index(t) + 1 for t in sel["ticker"]]
    sel["status"] = ["kept" if t in prev else "new" for t in sel["ticker"]]
    sel.insert(0, "signal_date", latest)
    log(f"new holdings for week after {latest.date()}: "
        f"{(sel['status'] == 'new').sum()} new, {(sel['status'] == 'kept').sum()} kept")
    print(sel.to_string(index=False))
    return pd.concat([hold, sel], ignore_index=True)


def scoreboard(res):
    if not len(res):
        log("no finished weeks yet: first results appear after one full week")
        return
    r = res.sort_values("signal_date")
    tot = {c: (1 + r[c]).prod() - 1 for c in ("model_ret", "spy_ret", "ew_ret")}
    beat = (r["model_ret"] > r["spy_ret"]).mean()
    log(f"scoreboard over {len(r)} live week(s) "
        f"({r['entry_date'].min().date()} -> {r['exit_date'].max().date()}):")
    print(f"  model (after costs) {tot['model_ret']:+.2%}\n"
          f"  SPY                 {tot['spy_ret']:+.2%}\n"
          f"  equal-weight        {tot['ew_ret']:+.2%}\n"
          f"  weeks model beat SPY: {beat:.0%}")
    last = r.iloc[-1]
    print(f"  last week: model {last['model_ret']:+.2%}, SPY {last['spy_ret']:+.2%}")


def main():
    os.makedirs(DIR, exist_ok=True)
    log("refreshing prices")
    subprocess.run([sys.executable, "download.py"], check=True)

    close, volume = m.load()
    panel, spy, close = m.build_panel(close, volume)
    del volume

    hold = read(HOLD, ["signal_date", "ticker", "score", "rank", "status"])
    res = read(RES, ["signal_date", "entry_date", "exit_date", "model_ret",
                     "spy_ret", "ew_ret", "turnover", "n_held"])

    res = score_finished(close, spy, panel, hold, res)
    res.to_csv(RES, index=False)
    hold = new_picks(panel, hold)
    hold.to_csv(HOLD, index=False)
    scoreboard(res)
    log(f"peak RAM {m.peak_mb():.0f} MB")


if __name__ == "__main__":
    main()
