# Model card: Almgren-Chriss optimal execution

<!-- MODEL_CARD.md is generated from MODEL_CARD.template.md by tools/render.py. -->

Almgren and Chriss's (2000) schedule for selling X shares over T days: minimise expected implementation shortfall plus
lambda times its variance, with linear permanent and temporary impact and an arithmetic random-walk price. The solution
is x_j = X sinh(kappa (T - t_j)) / sinh(kappa T). Parameters come from the paper's rule: half spread, one spread of
impact at 1% of daily volume (temporary) and at 10% (permanent).

## Intended use

Studying the cost-risk trade-off in execution, building a baseline schedule, and computing a liquidity-adjusted VaR.

## Out of scope

Live trading. The impact model is the paper's linear rule, not calibrated to real trades, and my tests cannot observe
impact.

## Data

The paper's test case; Alpaca daily bars for 28 Dow stocks, 2016-03-30 to
2025-12-17, and 10-minute bars for 2024 to 2025.

## Evaluation

All pass bars were fixed in config.yaml before any data existed. 13 of 14 claims hold. On
13,720 real windows the standardised shortfall errors of TWAP have a standard deviation of
1.127, and the 95% L-VaR is exceeded in 4.99% of windows for the
registered schedule.

## Limitations

Linear impact makes the schedule independent of position size, which the paper itself calls unrealistic for large
blocks. The risk forecast uses 60 days of history and misses volatility clustering window by window.
