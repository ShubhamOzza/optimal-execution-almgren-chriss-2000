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

## 2. Code, the paper's computations, the real-data test and the first results

Wrote the package: the closed-form schedule and its cost and variance (`model.py`), the serial-correlation dynamic
programme (`serial.py`), the two-regime event strategy (`shift.py`), the two-security model (`multi.py`), Alpaca data
(`data.py`) and the backtest (`real.py`). Thirteen of the fourteen registered claims pass.

Two mistakes on the way, both caught by the direct minimiser that checks equation (17). I first built the paper's test
case with Table 1's drift switched on, but Sections 2 and 3 have no drift, so the cost differed from equation (10).
Then the direct minimiser disagreed with the closed form by thousands of shares: it reads the objective off as an exact
quadratic, and the fixed cost epsilon times |n| has a kink when a probe point reverses a trade. For a sell-only schedule
that term is the constant epsilon X, so I left it out of the read-off, as Appendix A.3 itself suggests.

My first Monte Carlo check of the stationary dynamic programme was ill-posed: without a risk penalty the optimal
deviation is a random walk, so its sample average never settles. I replaced it with a check of the one-day version,
where the deviation is closed at the end of the day; its Monte Carlo agrees with the recursion, and long days converge
to the stationary gain.

Everything the paper computes reproduces. The Table 2 numbers need the dynamic programme, not the paper's own
equation (28), and they fit only with the table's negative correlations. Section 4.1's "1,100 shares" is a slip for
Table 1's 11,000.

Real data: all 28 stocks have complete daily bars, no window had a move above the 30% filter, and the GE and 3M
spin-offs are adjusted in Alpaca's prices. About half the windows sit at the one-cent spread floor, because the
Abdi-Ranaldo estimate is zero when its average product is negative.

Claim 11 fails as registered. I measured each strategy's risk as the variance of realised shortfall across a stock's
windows, but that variance also contains the window-to-window differences in expected cost, and those are larger for
the Almgren-Chriss schedule because it trades more on day 1, when impact is largest. Post hoc (config.yaml, post_hoc),
I measured risk as the variance of realised minus predicted shortfall. On that measure the registered schedule beats
TWAP in every stock, and the realised risk of each schedule is close to the model's forecast. This scores no claim.

A second post hoc check: Appendix A.4 says 10 million shares of each security, but Figure 5's axes, read from the PDF
text by the extractor, only hold the frontier for 1 million. The trajectories are the same for both sizes, because the
linear model scales with the position.

The ten-minute download was slow, and one of the three download processes I ran in parallel died on a connection
timeout; I added retries for connection errors.

## 3. Notebook, documents, tests and the portfolio card

Wrote the notebook builder and executed the notebook, rendered README.md, MODEL_CARD.md and docs/index.html from
templates, and added tests for stored results and document sync next to the model tests. Twelve tests pass.

Checking the prose against the stored results caught four sentences that said more than the data showed. I had written
that A, B and C sit where Figure 1 puts them (the figure's points cannot be read from the PDF text, only its axes); that
realised costs were below forecast for every schedule (not for the immediate sale, which has no price risk); that
security 2 is sold almost at once (a quarter is still held after day 1); and that the risk-averse schedule costs "the
extra the model predicted" (the realised extra cost is larger than the forecast). The ratio formula for "twice" was
missing its factor of 3. All are fixed.

One printed list showed NumPy's `np.float64(...)` wrappers; the cell now converts to plain floats.
