# Research log

One entry per commit, mistakes included.

## 1. Pre-registration (config.yaml, paper targets and the proposal)

Read the December 2000 version of the paper (42 pages) and wrote tools/extract_targets.py, which reads every target
number from the text by pattern, with its page, into paper/targets.json. The first run failed on "or 0.1." because the
number pattern took the sentence's full stop; the second left floating-point noise in 2.5e-6, which I now round.

Reading the paper turned up four things I have to decide on before building:

- Section 4.1 says the static holding x-bar is about 1,100 shares (0.11% of the position); Table 1 says 11,000.
  Claim 4 tests the formula against Table 1 and reports the text's number next to it.
- Table 2 labels its rows rho = -0.1, -0.2 and -0.5, while the text describes correlations of 0.5, 0.2 and 0.1.
- Figure 4 does not give the probabilities of the two volatility outcomes. I assume one half each.
- Table 3's covariance matrix mixes volatilities and a 10% off-diagonal entry; I read the diagonal as volatilities and
  the off-diagonal as the square root of the covariance (correlation about 0.22).

Before writing config.yaml I checked one thing that is not a result, on the paper's model only: the paper's
one-period heuristic (28) does not reproduce Table 2, and the stationary dynamic programme of the same problem gives a
closed form with an extra factor 1 / (1 - rho)^2, which only fits the table with the table's negative signs. That
decided `method: stationary_dp` and tau = 1/39 of a day (the paper prints 0.0256 and says 39 periods a day). No price
data was downloaded and no backtest was run before this commit.
