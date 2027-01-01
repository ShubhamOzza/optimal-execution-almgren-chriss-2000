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

The paper's test case; Alpaca daily bars for {{results.real.n_stocks}} Dow stocks, {{results.real.first_date}} to
{{results.real.last_date}}, and 10-minute bars for 2024 to 2025.

## Evaluation

All pass bars were fixed in config.yaml before any data existed. {{results.n_pass}} of {{results.n_claims}} claims hold. On
{{results.real.n_windows:,}} real windows the standardised shortfall errors of TWAP have a standard deviation of
{{results.real.pooled.m0.z_sd:.3f}}, and the 95% L-VaR is exceeded in {{results.real.pooled.m1.var95_exceed:.2%}} of windows for the
registered schedule.

## Limitations

Linear impact makes the schedule independent of position size, which the paper itself calls unrealistic for large
blocks. The risk forecast uses {{config.real.calib_days}} days of history and misses volatility clustering window by window.
