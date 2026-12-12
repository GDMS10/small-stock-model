# Small stock-picking model (≤2 GB RAM)

A LightGBM model that ranks S&P 500 stocks every week and holds the top 20.
No language model, no pretrained knowledge: it learns only from price and
volume data, and every test year is predicted by a model that never saw it.

![Locked test results: the model had the highest return, SPY had the best return for its risk](docs/results.svg)

## How to run

```bash
pip install -r requirements.txt
python download.py        # refresh prices (~3M rows, 2000 → today), needed first
python model.py dev       # walk-forward test 2008–2022 (tuning period)
python model.py holdout   # locked test 2023 → now
python model.py picks     # train on everything, print this week's top 20
```

Peak memory: about **1.1 GB** (measured with `/usr/bin/time -l`), under the 2 GB limit.

## Design

| Piece | Choice |
|---|---|
| Universe | Current S&P 500 members, each counted only from its index "date added" |
| Features (15) | 5/21/63/126-day returns, 12-1 momentum, 21/63-day volatility, distance from 52-week high, MA50/MA200, RSI-14, volume ratio, dollar volume, beta to SPY, market 21-day return and volatility |
| Normalisation | Stock features ranked across stocks each week |
| Label | Rank of the next ~4-week return (enter at the *next* day's close) |
| Training | Walk-forward: model for year Y trains only on labels that finish before Y starts |
| Portfolio | Equal-weight top 20, rebalanced weekly; a holding is kept while it stays in the top 60 (cuts turnover) |
| Costs | 10 basis points per side on every buy and sell |

## Results

### Tuning period, 2008–2022 (783 weeks)

| Strategy | CAGR | Volatility | Sharpe | Max drawdown |
|---|---|---|---|---|
| Model top 20 (after costs) | 20.9% | 33.0% | 0.74 | −60.3% |
| Momentum 12-1 top 20 | 8.2% | 25.3% | 0.44 | −55.6% |
| Equal-weight universe | 15.1% | 21.8% | 0.75 | −43.4% |
| SPY buy & hold | 10.2% | 20.1% | 0.58 | −46.6% |

Excess return vs equal-weight: +7.9%/yr, t-stat 1.90 (95% interval −0.4% to +16.2%).

### Locked holdout, 2023 → Nov 2026 (204 weeks, run once)

| Strategy | CAGR | Volatility | Sharpe | Max drawdown |
|---|---|---|---|---|
| Model top 20 (after costs) | 27.1% | 23.2% | 1.15 | −23.8% |
| Momentum 12-1 top 20 | 20.6% | 33.3% | 0.73 | −48.0% |
| Equal-weight universe | 16.5% | 13.5% | 1.20 | −15.6% |
| SPY buy & hold | 20.0% | 14.5% | 1.34 | −17.7% |

Excess return vs equal-weight: +10.5%/yr, t-stat 1.32 (95% interval −5.4% to +26.4%).
Mean weekly rank correlation between score and next-week return: 0.0245 (t 2.11).

### What this means

- The model beat SPY and the equal-weight universe on **raw return** in both periods.
- It did **not** beat them on **risk-adjusted return** (Sharpe). Much of the extra
  return comes from holding more volatile stocks.
- The edge is **not statistically proven**: both confidence intervals include zero.
- The rank correlation is small but positive in both periods, so there is
  probably some real signal, just a weak one.
- The most important features are the market's own recent volatility and return,
  together with beta. The model mostly learned *when* to lean into high-beta stocks.

## Known biases and limits

1. **Survivorship bias remains.** Companies that were removed from the index or
   went bankrupt are missing because free data has no delisted tickers. The
   date-added filter removes the "rose into the index" part of the bias; that
   filter alone cut the tuning-period CAGR from 40.8% to 20.9%.
2. **Tuning history.** Three configurations were run on the 2008–2022 period:
   the first version (1-week label, no buffer), the 4-week label with buffer, then
   the same with the membership filter. The holdout was run once, after freezing.
3. **Fills.** Close-to-close fills with a flat cost. Real fills, taxes and
   market impact would lower the returns.
4. `picks` output is the model's ranking, not investment advice.

## Paper tracking

`python track.py` refreshes prices, scores last week's picks, then logs the new top 20 against SPY and the equal-weight universe. It is meant to run once a week and trades no real money.

Price data is not included here; `download.py` fetches it. Built with AI coding help from Claude. This is a learning project, not investment advice.
