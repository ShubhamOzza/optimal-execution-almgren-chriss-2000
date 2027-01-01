# How fast should you sell a large block? A replication of Almgren and Chriss (2000), tested on real prices

<!-- README.md is generated from README.template.md by tools/render.py. Edit the template, not README.md. -->

A replication of Almgren and Chriss (2000), "Optimal execution of portfolio transactions" (Journal of Risk 3(2), 5-39),
done as an independent project for my portfolio. The idea came from a set of quant project posts that listed optimal
execution among the classic models; no code was taken from them.

Selling a large position fast costs market impact; selling slowly leaves it exposed to price moves. With linear impact
and a random-walk price, the paper solves the trade-off in closed form, builds an efficient frontier of expected cost
against variance, defines a liquidity-adjusted VaR, and argues that drift and serial correlation are worth very little.
I reproduced every number it gives and then ran the model, with the paper's own calibration rule, on
13,720 five-day liquidations of 28 Dow stocks from 2016-03-30 to
2025-12-17.

Start with the notebook: [`notebooks/Almgren_Chriss_Replication.ipynb`](notebooks/Almgren_Chriss_Replication.ipynb). Every
number here and there is read from `reports/results.json`; the tests fail if either document falls out of date.

## Results in one table

13 of 14 pre-registered claims hold.

| Claim | Value | Result |
|---|---|---|
| Table 1: sigma, alpha, eta, gamma and epsilon from the paper's rules, within 1% | largest gap 0.14% | pass |
| Section 3.4: kappa about 0.6 per day and kappa T about 3 | kappa 0.607/day, kappa T 3.04 | pass |
| Section 3.4: sigma sqrt(T) = 2.12, hold sd $2.12M, twice the straight line's sd (within 5%) | 2.124, $2.124M, ratio 2.041 | pass |
| Equation (25): static holding x-bar within 5% of Table 1's 11,000 shares | 11,080 shares | pass |
| Equations (17) and (20) equal a direct minimisation and direct sums | path gap 3.5e-10 shares, E/V gap 2.2e-16 | pass |
| Section 3.1: re-optimising at every date gives the same path | largest gap 2.9e-11 shares | pass |
| Frontier slope dE/dV equals -lambda, and 0 at the naive strategy | slope error 0.00%, naive slope 3.2e-16 | pass |
| Table 2: all 12 serial-correlation gains within $1 or 1% | largest gap $0.75 | pass |
| Figure 4: the pre-event path differs from the no-event path by over 1% of X | 5.3% of X | pass |
| Appendix A.4: security 1's path within 2% of X of its single-security path | 1.21% of X | pass |
| Real prices: AC beats TWAP on realised E + lambda Var in at least 80% of stocks | 54% of stocks | fail |
| Real prices: TWAP's shortfall z-scores have sd between 0.85 and 1.15 | sd 1.127 | pass |
| Real prices: 95% L-VaR exceeded in 3.5% to 6.5% of windows (AC and TWAP) | AC 4.99%, TWAP 5.37% | pass |
| Real 10-minute bars: serial-correlation gain under 1% of impact cost in 90% of stocks | 100% of stocks | pass |

## Table 1 from the paper's rules

| Parameter | From the paper's rule | Table 1 | Gap |
|---|---|---|---|
| Volatility sigma, $/share/day^0.5 | 0.9487 | 0.95 | 0.14% |
| Drift alpha, $/share/day | 0.02 | 0.02 | 0.00% |
| Fixed cost epsilon, $/share | 0.0625 | 0.0625 | 0.00% |
| Temporary impact eta | 2.5e-06 | 2.5e-06 | 0.00% |
| Permanent impact gamma | 2.5e-07 | 2.5e-07 | 0.00% |

## The frontier on the paper's test case

| Strategy | Expected cost | Cost sd | Sold on day 1 |
|---|---|---|---|
| A, lambda = 2e-6 | $1,140,715 | $449,368 | 57.1% |
| Tangent, lambda = 1e-6 | $911,227 | $603,431 | 45.8% |
| B, naive, lambda = 0 | $662,500 | $1,040,673 | 20.0% |
| C, lambda = -2e-7 | $717,958 | $1,258,654 | 9.0% |

## Table 2: gain from serial correlation, $ per day

| rho | Source | 1% of volume | 2% of volume | 5% of volume | 10% of volume |
|---|---|---|---|---|---|
| -0.1 | paper | 19 | 38 | 96 | 192 |
| -0.1 | mine, stationary DP | 19.1 | 38.2 | 95.6 | 191.2 |
| -0.1 | mine, one day closed out | 17.8 | 35.6 | 89.1 | 178.2 |
| -0.1 | equation (28) | 23.1 | 46.3 | 115.7 | 231.4 |
| -0.2 | paper | 64 | 129 | 321 | 643 |
| -0.2 | mine, stationary DP | 64.3 | 128.6 | 321.4 | 642.8 |
| -0.2 | mine, one day closed out | 60.8 | 121.6 | 303.9 | 607.8 |
| -0.2 | equation (28) | 92.6 | 185.1 | 462.8 | 925.6 |
| -0.5 | paper | 257 | 514 | 1,286 | 2,571 |
| -0.5 | mine, stationary DP | 257.1 | 514.2 | 1,285.6 | 2,571.2 |
| -0.5 | mine, one day closed out | 251.9 | 503.8 | 1,259.4 | 2,518.8 |
| -0.5 | equation (28) | 578.5 | 1,157.1 | 2,892.6 | 5,785.3 |

## Real prices: predicted and realised shortfall, pooled over all windows

| Strategy | Predicted mean, bp | Realised mean, bp | Predicted sd, bp | Realised sd, bp | z sd | Above 95% L-VaR |
|---|---|---|---|---|---|---|
| Immediate (all at the first close) | 697.85 | 697.85 | 0.0 | 1034.0 |  |  |
| TWAP (lambda = 0) | 180.42 | 167.39 | 188.2 | 323.4 | 1.127 | 5.37% |
| AC, 0.1 x registered lambda | 182.16 | 172.80 | 148.9 | 300.0 | 1.120 | 5.23% |
| AC, 0.3 x registered lambda | 186.35 | 178.90 | 132.8 | 297.1 | 1.115 | 5.08% |
| AC, 1 x registered lambda | 204.17 | 198.84 | 107.7 | 319.4 | 1.109 | 4.99% |
| AC, 3 x registered lambda | 253.99 | 250.55 | 77.7 | 404.6 | 1.104 | 4.85% |
| AC, 10 x registered lambda | 361.98 | 360.26 | 45.2 | 581.0 | 1.099 | 4.67% |

## Real ten-minute serial correlation and its value

| Stock | 10-min rho | Gain, $/day | Impact cost, $/day | Gain / cost |
|---|---|---|---|---|
| AAPL | -0.012 | 6.55 | 9,356,743 | 7.00e-07 |
| AXP | -0.003 | 0.02 | 870,862 | 1.74e-08 |
| BA | -0.010 | 0.90 | 1,405,323 | 6.43e-07 |
| CAT | 0.010 | 0.72 | 461,403 | 1.57e-06 |
| CSCO | 0.008 | 0.15 | 1,029,112 | 1.47e-07 |
| CVX | -0.010 | 0.52 | 725,700 | 7.13e-07 |
| DIS | -0.008 | 0.16 | 1,054,383 | 1.54e-07 |
| GE | -0.013 | 0.57 | 1,038,398 | 5.49e-07 |
| GS | -0.022 | 3.05 | 960,045 | 3.18e-06 |
| HD | -0.014 | 0.91 | 687,323 | 1.33e-06 |
| IBM | -0.032 | 6.40 | 386,638 | 1.66e-05 |
| INTC | 0.026 | 14.28 | 3,142,800 | 4.54e-06 |
| JNJ | -0.023 | 2.60 | 449,731 | 5.79e-06 |
| JPM | -0.021 | 2.44 | 1,721,545 | 1.42e-06 |
| KO | -0.019 | 0.80 | 414,621 | 1.92e-06 |
| MCD | -0.029 | 3.92 | 263,312 | 1.49e-05 |
| MMM | -0.014 | 0.61 | 300,193 | 2.02e-06 |
| MRK | 0.009 | 0.35 | 864,753 | 4.00e-07 |
| MSFT | -0.039 | 44.95 | 6,538,202 | 6.87e-06 |
| NKE | 0.010 | 0.72 | 1,049,484 | 6.87e-07 |
| PFE | -0.011 | 0.52 | 690,475 | 7.56e-07 |
| PG | -0.034 | 3.43 | 543,560 | 6.30e-06 |
| TRV | -0.043 | 2.32 | 170,831 | 1.36e-05 |
| UNH | -0.029 | 14.26 | 1,328,263 | 1.07e-05 |
| V | -0.032 | 3.55 | 1,741,017 | 2.04e-06 |
| VZ | 0.012 | 0.45 | 424,872 | 1.06e-06 |
| WMT | -0.020 | 2.01 | 866,802 | 2.32e-06 |
| XOM | 0.010 | 0.50 | 1,383,132 | 3.61e-07 |

## What matched and what did not

- The schedule (17) equals a direct numerical minimisation to 3e-10 shares; kappa is
  0.607 a day and kappa T 3.04 (paper: about 0.6 and 3).
- Table 2 reproduces to $0.75 with a dynamic programme, whose gain is the paper's equation (28)
  divided by (1 - rho)^2. Equation (28) itself does not give the table, and only the table's negative correlations fit.
- Slips in the paper: Section 4.1's static holding of 1,100 shares is 11,080
  (Table 1 has it right); holding is 2.041 times as risky as the straight line, not "precisely
  twice"; Figure 5 was drawn for 1 million shares of each security, not the 10 million in the text.
- On real closes the model's risk forecast holds on average, the 95% L-VaR is exceeded in
  4.99% (Almgren-Chriss) and 5.37% (TWAP) of windows, and
  ten-minute serial correlation is worth at most 1.7e-05 of the daily impact cost.
- Claim 11 fails: on realised E + lambda Var across windows the risk-averse schedule beats TWAP in only
  54% of stocks. That variance mixes known differences in expected cost with risk. Post hoc,
  measuring risk as realised minus predicted shortfall, it beats TWAP in 100% of stocks.

## Changes after pre-registration

None to the registered design. The residual risk measure and the Figure 5 axis check are post hoc; see `HISTORY.md`.

## What is in the repo

| Path | What it is |
|---|---|
| `notebooks/Almgren_Chriss_Replication.ipynb` | the write-up, executed, every step explained |
| `src/optexec/` | the single-security model (`model.py`), the serial-correlation dynamic programme (`serial.py`), the event strategy (`shift.py`), several securities (`multi.py`), Alpaca data, the real-data backtest (`real.py`), figures, runner |
| `config.yaml` | every setting, committed before any data, plus the labelled post hoc block |
| `paper/targets.json` | the paper's numbers with pages, read from its text by `tools/extract_targets.py` |
| `reports/results.json` | every result |
| `figures/` | the nine figures |
| `docs/proposal.md`, `docs/index.html` | the plan written first; the project page |
| `HISTORY.md`, `MODEL_CARD.md` | research log; what the model is for and not for |
| `tests/` | closed form against direct minimisation, equations (10) to (13), time consistency, the drift bound, the dynamic programme against simulation, the spread estimator on simulated quotes, stored results, sync tests |

## How to run it

```
pip install -r requirements.txt
export APCA_API_KEY_ID=...  APCA_API_SECRET_KEY=...      # free Alpaca account, market data only
PYTHONPATH=src python -m optexec.run_all                   # about 7 seconds once data are cached
python tools/render.py                                     # README.md, MODEL_CARD.md and docs/index.html
python tools/make_notebook.py && jupyter nbconvert --to notebook --execute --inplace notebooks/*.ipynb
pytest -q
```

## Data

Daily and 10-minute bars from the Alpaca market data API (consolidated feed, adjusted for splits and dividends), downloaded
on first run into `data/` and not committed. The paper's computations need no data.

## Limitations

- Market impact cannot be observed for trades that never happened; it is the model's formula throughout.
- The spread is estimated from daily bars (Abdi and Ranaldo 2017) and sits at the one-cent floor in
  46% of windows.
- Execution at the daily close; Figure 4's outcome probabilities and Table 3's covariance reading are my assumptions.

## References

- Almgren, R. and Chriss, N. (2000). Optimal execution of portfolio transactions. Journal of Risk 3(2), 5-39.
- Abdi, F. and Ranaldo, A. (2017). A simple estimation of bid-ask spreads from daily close, high, and low prices.
  Review of Financial Studies 30(12), 4437-4480.

Project page: https://shubhamozza.github.io/optimal-execution-almgren-chriss-2000/.
Portfolio: https://shubhamozza.github.io/shubhamoza.github.io/.
