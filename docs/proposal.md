# Proposal: does the Almgren-Chriss execution model hold up, on its own numbers and on real prices?

Written before downloading any price data or running any backtest.

## Question

Almgren and Chriss (2000) treat selling a large block as a trade-off between market impact, which rewards selling
slowly, and price risk, which rewards selling fast. With linear impact and an arithmetic random walk they solve the
problem in closed form: for each level of risk aversion there is one optimal schedule, and together these schedules
form an efficient frontier of expected cost against variance. They also argue that adapting the schedule to serial
correlation or drift gains very little. I want to check every number the paper gives, and then run the model, with
the paper's own calibration rule, on real stock prices to see whether its cost and risk forecasts hold.

## Design

1. Table 1 and Section 3.4: rebuild the test case's parameters from the paper's rules (volatility, spread, volume).
2. Sections 1-2: the closed-form schedule (17) and its mean and variance (20), checked against a direct numerical
   minimisation, and the frontier of Figures 1 to 3 with trajectories A, B and C.
3. Section 3.1: the time-consistency theorem, by re-optimising at every trading date.
4. Section 4.2 and Table 2: the gain from trading on serial correlation, by dynamic programming.
5. Section 4.3 and Figure 4: the two-branch strategy around a scheduled volatility event.
6. Appendix A.4: the two-security example.
7. Real data: the Dow 30 members of January 2016, daily prices 2016 to 2025 from Alpaca. In each stock and each
   non-overlapping 5-day window I calibrate the model on the previous 60 days (volatility, median volume, and the
   Abdi-Ranaldo spread estimate), sell 20% of median daily volume at the closes, and compare the realised shortfall of
   the immediate sale, the naive straight line (TWAP) and the Almgren-Chriss schedule with the model's predictions.
   Ten-minute bars from 2024 to 2025 give the serial correlation for the Section 4.2 test.

Market impact cannot be observed in public prices, because my simulated sales never happened. The real-data part
therefore tests the price-risk side of the model on real paths, with impact added by the model's own formula. That
limit will be stated wherever the real results appear.

## Known weaknesses

- The paper's calibration rule ties impact to the bid-ask spread. Spreads in 2000 were in eighths of a dollar;
  today's large-cap spreads are a cent or two, so the rule will give much smaller impact than in the paper.
- Figure 4's event probabilities and Table 3's covariance entry are not stated clearly; config.yaml records my
  readings.
- The universe is chosen by its 2016 membership, not by later success, but two members are dropped for ticker history
  problems.

## Pass bars

All fixed in config.yaml before any data existed.
