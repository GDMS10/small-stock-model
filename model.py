"""Weekly cross-sectional stock ranker (LightGBM), walk-forward tested.

Pipeline
  1. Features at each weekly rebalance date t use only data up to close t.
  2. Trades execute one day later (close t+1) to avoid same-bar cheating.
  3. Label = forward return from close t+1 to close t+1+H, ranked across stocks.
  4. Walk-forward: for each test year Y, train on all weeks whose label
     window ends before Y starts (embargo), predict weeks in year Y.
  5. Portfolio: equal-weight top N stocks, rebalanced weekly, costs charged
     on turnover.

Modes
  python model.py dev      -> test years 2008-2022 (used for any tuning)
  python model.py holdout  -> test years 2023-now (run once, never tuned on)
  python model.py picks    -> train on everything, score the latest date
"""
import resource
import sys

import lightgbm as lgb
import numpy as np
import pandas as pd

H = 20                # label horizon in trading days (~4 weeks)
REBAL_H = 5           # rebalance every week; realised return over 5 days
BUFFER = 60           # keep a holding while its rank stays within top BUFFER
TOP_N = 20            # stocks held
COST_BPS = 10         # cost per side, in basis points, applied to turnover
DEV_YEARS = range(2008, 2023)
HOLDOUT_START = 2023
MIN_TRAIN_YEARS = 5

FEATURES = [
    "ret_5", "ret_21", "ret_63", "ret_126", "mom_12_1",
    "vol_21", "vol_63", "dist_52w_high", "ma50_ma200", "rsi_14",
    "vol_ratio", "log_dollar_vol", "beta_126",
    "mkt_ret_21", "mkt_vol_21",
]
PARAMS = dict(
    objective="regression", learning_rate=0.03, num_leaves=31,
    min_data_in_leaf=500, feature_fraction=0.8, bagging_fraction=0.7,
    bagging_freq=1, lambda_l2=10.0, max_bin=63, verbose=-1, num_threads=4,
    seed=42,
)
NUM_ROUNDS = 300


# ---------------------------------------------------------------- features
def load():
    df = pd.read_parquet("data/prices.parquet")
    today = pd.Timestamp.today().normalize()
    df = df[df["date"] < today]            # drop possibly-incomplete today bar
    close = df.pivot(index="date", columns="ticker", values="close")
    volume = df.pivot(index="date", columns="ticker", values="volume")
    close.columns = close.columns.astype(str)
    volume.columns = volume.columns.astype(str)
    return close.astype("float32"), volume.astype("float32")


def rsi(close, n=14):
    d = close.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    return 100 - 100 / (1 + up / dn)


def build_panel(close, volume):
    spy = close.pop("SPY")
    volume = volume.drop(columns="SPY")
    r1 = close.pct_change(fill_method=None)
    spy_r1 = spy.pct_change()

    f = {}
    for n in (5, 21, 63, 126):
        f[f"ret_{n}"] = close.pct_change(n, fill_method=None)
    f["mom_12_1"] = close.shift(21) / close.shift(252) - 1
    f["vol_21"] = r1.rolling(21).std()
    f["vol_63"] = r1.rolling(63).std()
    f["dist_52w_high"] = close / close.rolling(252).max() - 1
    f["ma50_ma200"] = close.rolling(50).mean() / close.rolling(200).mean() - 1
    f["rsi_14"] = rsi(close)
    f["vol_ratio"] = volume.rolling(21).mean() / volume.rolling(63).mean()
    f["log_dollar_vol"] = np.log1p((close * volume).rolling(21).mean())
    cov = r1.rolling(126).cov(spy_r1)
    f["beta_126"] = cov.div(spy_r1.rolling(126).var(), axis=0)

    # label: enter close t+1, exit close t+1+H; realised weekly return for P&L
    fwd_label = close.shift(-(1 + H)) / close.shift(-1) - 1
    fwd = close.shift(-(1 + REBAL_H)) / close.shift(-1) - 1

    # weekly rebalance dates = last trading day of each week
    dates = close.index.to_series()
    rebal = dates.groupby(dates.dt.to_period("W")).last().values

    rows = []
    for name in list(f):
        frame = f.pop(name)
        rows.append(frame.loc[rebal].astype("float32")
                    .stack(future_stack=True).rename(name))
        del frame
    panel = pd.concat(rows, axis=1)
    panel["fwd"] = fwd.loc[rebal].stack(future_stack=True)
    panel["fwd_label"] = fwd_label.loc[rebal].stack(future_stack=True)
    del fwd, fwd_label
    panel.index.names = ["date", "ticker"]
    panel = panel.reset_index()

    mkt_ret = spy.pct_change(21).loc[rebal]
    mkt_vol = spy_r1.rolling(21).std().loc[rebal]
    panel["mkt_ret_21"] = panel["date"].map(mkt_ret)
    panel["mkt_vol_21"] = panel["date"].map(mkt_vol)

    # point-in-time universe: a stock only counts once it joined the index
    # (removes "rose into the index" bias; removed/bankrupt members are still
    # missing because free data does not carry delisted tickers)
    added = pd.read_csv("data/added.csv", parse_dates=["added"])
    panel = panel.merge(added, on="ticker", how="left")
    panel = panel[panel["added"].notna() & (panel["date"] >= panel["added"])]
    panel = panel.drop(columns="added")

    # need a full year of history for the stock features
    panel = panel.dropna(subset=[c for c in FEATURES if not c.startswith("mkt")])
    panel = panel.replace([np.inf, -np.inf], np.nan)

    # cross-sectional rank normalisation of stock features (stationarity)
    stock_feats = [c for c in FEATURES if not c.startswith("mkt")]
    g = panel.groupby("date")
    for c in stock_feats:
        panel[c] = g[c].rank(pct=True).astype("float32") - 0.5
    panel["label"] = g["fwd_label"].rank(pct=True).astype("float32") - 0.5

    # label window end date (for embargo): rebal date + H+1 trading days
    idx = close.index
    pos = idx.get_indexer(panel["date"])
    end_pos = np.minimum(pos + H + 1, len(idx) - 1)
    panel["label_end"] = idx[end_pos]
    panel.loc[pos + H + 1 >= len(idx), "label"] = np.nan
    panel.loc[pos + REBAL_H + 1 >= len(idx), "fwd"] = np.nan
    return panel, spy, close


# ------------------------------------------------------------ walk-forward
def train(df):
    ds = lgb.Dataset(df[FEATURES].values.astype("float32"),
                     label=df["label"].values, free_raw_data=True)
    return lgb.train(PARAMS, ds, num_boost_round=NUM_ROUNDS)


def walk_forward(panel, years):
    preds = []
    for y in years:
        start = pd.Timestamp(f"{y}-01-01")
        end = pd.Timestamp(f"{y + 1}-01-01")
        tr = panel[(panel["label_end"] < start) & panel["label"].notna()]
        if tr["date"].dt.year.nunique() < MIN_TRAIN_YEARS:
            continue
        te = panel[(panel["date"] >= start) & (panel["date"] < end)
                   & panel["fwd"].notna()]
        if te.empty:
            continue
        model = train(tr)
        out = te[["date", "ticker", "fwd", "mom_12_1"]].copy()
        out["score"] = model.predict(te[FEATURES].values.astype("float32"))
        preds.append(out)
        print(f"  {y}: train {len(tr):,} rows, test {len(te):,} rows")
    return pd.concat(preds), model


# --------------------------------------------------------------- backtest
def portfolio(preds, score_col):
    """Weekly equal-weight top-N portfolio with turnover costs."""
    rets, prev = [], set()
    for d, g in preds.groupby("date"):
        ranked = list(g.sort_values(score_col, ascending=False)["ticker"])
        keep = [t for t in ranked[:BUFFER] if t in prev][:TOP_N]
        new = [t for t in ranked if t not in keep][:TOP_N - len(keep)]
        picks = set(keep) | set(new)
        turnover = len(picks.symmetric_difference(prev)) / TOP_N  # buys+sells
        cost = turnover * COST_BPS / 1e4 if prev else COST_BPS / 1e4
        gross = g[g["ticker"].isin(picks)]["fwd"].mean()
        rets.append((d, gross - cost, turnover / 2))
        prev = picks
    s = pd.DataFrame(rets, columns=["date", "ret", "turnover"]).set_index("date")
    return s


def stats(r, name, periods=52):
    r = r.dropna()
    eq = (1 + r).cumprod()
    years = len(r) / periods
    cagr = eq.iloc[-1] ** (1 / years) - 1
    vol = r.std() * np.sqrt(periods)
    sharpe = r.mean() / r.std() * np.sqrt(periods)
    dd = (eq / eq.cummax() - 1).min()
    return dict(strategy=name, CAGR=f"{cagr:6.1%}", vol=f"{vol:5.1%}",
                sharpe=f"{sharpe:5.2f}", max_dd=f"{dd:6.1%}",
                total=f"{eq.iloc[-1] - 1:8.0%}")


def report(preds, spy, close, label):
    model_p = portfolio(preds, "score")
    mom_p = portfolio(preds, "mom_12_1")
    ew = preds.groupby("date")["fwd"].mean()           # equal-weight universe
    spy_fwd = (spy.shift(-(1 + REBAL_H)) / spy.shift(-1) - 1).reindex(ew.index)

    rows = [stats(model_p["ret"], "Model top-20 (after costs)"),
            stats(mom_p["ret"], "Momentum 12-1 top-20 (after costs)"),
            stats(ew, "Equal-weight universe"),
            stats(spy_fwd, "SPY buy & hold")]
    print(f"\n=== {label}: {ew.index.min().date()} -> {ew.index.max().date()}"
          f" ({len(ew)} weeks) ===")
    print(pd.DataFrame(rows).to_string(index=False))

    ex = (model_p["ret"] - ew).dropna()
    t = ex.mean() / ex.std() * np.sqrt(len(ex))
    lo, hi = (ex.mean() - 2 * ex.std() / np.sqrt(len(ex))) * 52, \
             (ex.mean() + 2 * ex.std() / np.sqrt(len(ex))) * 52
    print(f"\nExcess vs equal-weight: {ex.mean() * 52:+.1%}/yr, "
          f"t-stat {t:.2f}, ~95% CI [{lo:+.1%}, {hi:+.1%}]/yr, "
          f"weekly win rate {(ex > 0).mean():.1%}")
    print(f"Avg weekly turnover: {model_p['turnover'].mean():.0%} of book")

    # rank IC: correlation of score with forward return, per week
    ic = preds.groupby("date").apply(
        lambda g: g["score"].corr(g["fwd"], method="spearman"))
    print(f"Mean rank IC: {ic.mean():.4f} (t {ic.mean() / ic.std() * np.sqrt(len(ic)):.2f})")

    yearly = pd.DataFrame({
        "model": model_p["ret"], "eq_wt": ew, "spy": spy_fwd,
    }).groupby(lambda d: d.year).apply(lambda x: (1 + x).prod() - 1)
    print("\nYearly returns:")
    print(yearly.map(lambda v: f"{v:6.1%}").to_string())
    return model_p


def peak_mb():
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return r / 1e6 if sys.platform == "darwin" else r / 1e3


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "dev"
    print("Loading + building features...")
    close, volume = load()
    panel, spy, close = build_panel(close, volume)
    del volume
    print(f"Panel: {len(panel):,} rows, {panel['date'].nunique()} weeks, "
          f"{panel['ticker'].nunique()} tickers")

    if mode == "dev":
        preds, _ = walk_forward(panel, DEV_YEARS)
        report(preds, spy, close, "DEV (2008-2022)")
    elif mode == "holdout":
        last = panel["date"].max().year
        preds, _ = walk_forward(panel, range(HOLDOUT_START, last + 1))
        report(preds, spy, close, f"HOLDOUT ({HOLDOUT_START}-now)")
        preds.to_csv("holdout_preds.csv", index=False)
    elif mode == "picks":
        tr = panel[panel["label"].notna()]
        model = train(tr)
        model.save_model("model.txt")
        latest = panel["date"].max()
        now = panel[panel["date"] == latest].copy()
        now["score"] = model.predict(now[FEATURES].values.astype("float32"))
        top = now.nlargest(TOP_N, "score")[["ticker", "score"]]
        top.to_csv("current_picks.csv", index=False)
        print(f"\nModel's top {TOP_N} for week after {latest.date()} "
              f"(trained on {len(tr):,} rows through "
              f"{tr['label_end'].max().date()}):")
        print(top.to_string(index=False))
        imp = pd.Series(model.feature_importance("gain"), index=FEATURES)
        print("\nFeature importance (gain share):")
        print((imp / imp.sum()).sort_values(ascending=False)
              .map(lambda v: f"{v:.1%}").to_string())

    print(f"\nPeak RAM: {peak_mb():.0f} MB (limit 2048 MB)")


if __name__ == "__main__":
    main()
