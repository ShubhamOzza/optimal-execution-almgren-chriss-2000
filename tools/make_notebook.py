"""Write notebooks/Almgren_Chriss_Replication.ipynb (executed afterwards with nbconvert).

The paper's computations run live in the notebook; the real-data backtest and the 10-minute statistics are read from
reports/, written by `python -m optexec.run_all`. Numbers in the prose are {{tokens}} filled from reports/results.json,
paper/targets.json and config.yaml by tools/render.py.

    python tools/make_notebook.py           write the notebook
    python tools/make_notebook.py --check   exit 1 if the notebook's text is out of date (used by the tests)
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from render import load_context, render_text  # noqa: E402

OUT = ROOT / "notebooks" / "Almgren_Chriss_Replication.ipynb"

CELLS = [
("md", """# How fast should you sell a large block? Replicating Almgren and Chriss (2000) and testing it on real prices

Replication of Almgren, R. and Chriss, N. (2000), "Optimal execution of portfolio transactions", Journal of Risk 3(2),
5-39, using the December 2000 version of the paper. An independent project for my portfolio; the idea came from a set of
quant project posts that listed optimal execution among the classic models to build.

Short version. Selling a big position fast pushes the price down (market impact); selling slowly leaves the position
exposed to price moves for longer (risk). With linear impact and a random-walk price, the paper solves the trade-off in
closed form: each level of risk aversion gives one schedule, and together they form an efficient frontier of expected
cost against its variance. The paper also argues that trading on serial correlation or drift adds almost nothing.

Main results. Everything the paper computes reproduces: the schedule, the frontier, kappa of {{results.paper.kappa:.2f}}
a day, the value-at-risk optimum, the time-consistency theorem, the two-security example, and all twelve cells of Table 2
(largest gap ${{results.table2.worst_abs:.2f}}), which need a dynamic programme rather than the paper's own shortcut formula.
I then ran the model with the paper's calibration rule on {{results.real.n_stocks}} Dow stocks from
{{results.real.first_date}} to {{results.real.last_date}}. Its risk forecasts held up on real price paths, the 95%
liquidity-adjusted VaR was exceeded about as often as it should be, and ten-minute serial correlation turned out to be
worth almost nothing. One registered claim failed because of how I measured risk, and a post hoc fix is labelled as
such. {{results.n_pass}} of my {{results.n_claims}} pre-registered claims hold."""),

("md", """## 0. Setup

The package `optexec` in `src/` holds the code. `config.yaml` holds every setting and was committed before any price
was downloaded. `paper/targets.json` holds the paper's numbers, read from its text by `tools/extract_targets.py` with
page references, and `reports/results.json` holds what the run produced."""),

("code", """import json, sys
from pathlib import Path
ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(ROOT / "src"))
import numpy as np, pandas as pd
from IPython.display import Image, display
from optexec import model as M, serial, shift, multi, data, real
from optexec.config import load_config, load_targets
cfg, tg = load_config(), load_targets()
res = json.loads((ROOT / "reports" / "results.json").read_text(encoding="utf-8"))
tab = lambda name: pd.DataFrame(res["tables"][name]["rows"])
fig = lambda name: display(Image(str(ROOT / "figures" / name)))
pd.set_option("display.width", 220, "display.max_columns", 20)"""),

("md", """## 1. The paper in one page

Sell X shares over T days in N equal periods of length tau. Holdings are x_0 = X, ..., x_N = 0 and the trades are
n_k = x_{k-1} - x_k.

```
Price (eq. 1-2)      S_k = S_{k-1} + sigma sqrt(tau) xi_k - gamma n_k        permanent impact, xi_k ~ iid (0, 1)
                     sale k fills at S_{k-1} - eps - eta n_k / tau           temporary impact
Shortfall            X S_0 - sum n_k * fill price_k                          Perold's implementation shortfall
Mean (eq. 8)         E = gamma X^2 / 2 + eps X + (eta - gamma tau / 2) / tau * sum n_k^2
Variance (eq. 5)     V = sigma^2 tau * sum x_k^2
Problem (eq. 15)     minimise E + lambda V                                   lambda = risk aversion in 1/$
Solution (eq. 17)    x_j = X sinh(kappa (T - t_j)) / sinh(kappa T),  2/tau^2 (cosh(kappa tau) - 1) = lambda sigma^2 / eta~
Half-life            theta = 1 / kappa, independent of T
VaR (eq. 22)         L-VaR = min over the frontier of E + lambda_v sqrt(V), lambda_v = 1.645 at 95%
Section 4            value of drift, serial correlation (Table 2) and a scheduled volatility event (Figure 4)
Appendix A           several securities with a covariance matrix
```

Paper against this replication:

| | Paper | This replication |
|---|---|---|
| Test case | Table 1: $50 stock, 1M shares, 5 days, 30% volatility, spread 1/8, 5M shares a day | Same, numbers read from the paper's text |
| Frontier and schedules | Closed form, Figures 1 to 3 | Closed form, checked against a direct numerical minimisation |
| Table 2 | "Exact formula from a dynamic programming computation", not shown | My own dynamic programme for the paper's setup, derived and checked by simulation |
| Figure 4 | Outcome probabilities not stated | One half each (my assumption) |
| Appendix A.4 | Table 3 mixes volatilities and a 10% off-diagonal entry | Read as volatilities 30% and 15% with covariance 0.10 squared (correlation {{results.two_sec.corr:.2f}}) |
| Real data | None | {{results.real.n_stocks}} Dow stocks, Alpaca daily bars {{config.real.daily.start}} to {{config.real.daily.end}}, 10-minute bars for 2024 to 2025 |

Design choices that are mine, with the reason:

| Choice | What I did | Why |
|---|---|---|
| Universe | Dow members on 2016-01-04, less DD and UTX | Chosen by membership before the sample, not by later success; DD and UTX changed company through mergers |
| Calibration | The paper's own rule: eps = half spread, eta = one spread at 1% of volume, gamma = one spread at 10% | Tests the paper's recipe as written, not a modern impact model |
| Spread | Abdi and Ranaldo (2017) estimate from 60 days of highs, lows and closes, floored at one cent | Historical quotes are not in the free data; the estimator needs only daily bars |
| Position | 20% of median daily volume, risk aversion times position value = 50 | The paper's 1M of 5M shares and its 1e-6 times $50M, so each stock faces the paper's setting |
| Execution | Trade k at close k-1, less the model's impact | Price risk then enters exactly as in equation (3) |
| Windows | Non-overlapping 5-day blocks, calibrated on the 60 days before | No look-ahead, and no shared days between windows |"""),

("md", """## 2. Table 1: the test case from the paper's rules

Section 3.4 derives every model parameter from four market numbers. The cell applies those rules and compares them with
Table 1."""),

("code", """t1 = tg["table1"]
rule = M.paper_rule(t1["S0"], t1["annual_vol"], t1["days_per_year"], t1["spread"], t1["adv"],
                    t1["temp_participation"], t1["perm_participation"], t1["annual_growth"])
print({k: float(f"{v:.4g}") for k, v in rule.items()})
tab("table1")"""),

("md", """The rules give Table 1 back. The only gap is volatility, {{results.paper.rule.sigma:.4f}} against the printed
{{targets.table1.sigma}}, because the paper rounds 0.3 / sqrt(250) to 0.019 before multiplying by $50 (claim 1). From here on
I use Table 1's printed values."""),

("md", """## 3. The optimal schedule and the efficient frontier

Equation (17) gives the schedule for any lambda. To check it without the paper's algebra, `M.qp_direct` builds E + lambda V
from the primitive cost terms, reads off its gradient and Hessian (the objective is exactly quadratic), and solves for the
minimum. The cell runs both for the four lambdas the paper uses."""),

("code", """p = M.Params(X=t1["X"], T=t1["T"], N=int(t1["N"]), sigma=t1["sigma"], eps=t1["epsilon"], eta=t1["eta"], gamma=t1["gamma"])
for lam in cfg["model"]["qp_check_lambdas"]:
    x, q = M.trajectory(p, lam), M.qp_direct(p, lam)
    E, V = M.ev(p, x)
    print(f"lambda {lam:>8g}: holdings {np.round(x / 1e3).astype(int)} thousand | gap to direct {np.abs(x - q).max():.1e} shares"
          f" | E ${E:,.0f}, sd ${np.sqrt(V):,.0f}")
k, _ = M.kappa(p, t1["lambda_u"])
print("kappa", round(k, 4), "per day; kappa T", round(k * p.T, 3), "| closed-form E and V (eq. 20):", [f"{v:,.0f}" for v in M.ev_closed(p, t1["lambda_u"])])"""),

("md", """The closed form and the direct minimiser agree to {{results.paper.qp_maxdiff_all:.0e}} shares, and equation (20)'s mean and
variance equal the direct sums to machine precision (claim 5). At lambda = 1e-6, kappa is {{results.paper.kappa:.3f}} a day and
kappa T is {{results.paper.kappaT:.2f}}, the paper's "about 0.6" and "about 3" (claim 2). The paper's small-tau shortcut
sqrt(lambda sigma^2 / eta) gives {{results.paper.kappa_tilde:.3f}}; the exact discrete kappa is a little smaller."""),

("code", """fig("fig1_frontier.png")
fig("fig2_trajectories.png")
tab("frontier")"""),

("md", """The frontier has the shape of Figure 1 and fits inside its printed axes. The naive straight line B costs
${{results.paper.ev.B.E:,.0f}} on average with a standard deviation of ${{results.paper.ev.B.sd:,.0f}}. The lambda = 1e-6 schedule
sells {{results.paper.day1_share.tangent:.0%}} on the first day, cuts the variance by {{results.paper.variance_cut_vs_naive:.0%}} and
raises the expected cost by {{results.paper.cost_rise_vs_naive:.0%}}. C, the risk lover, is worse than B on both counts, which is
why the dashed part of the curve is not efficient.

Section 3.3's argument rests on the slope of the frontier. The slope dE/dV equals -lambda along the frontier and is zero
at the naive point, so the first small step away from B buys a variance cut at almost no cost. Numerically the slope
matches -lambda to {{results.paper.envelope_rel_err:.0e}} and is {{results.paper.slopes.0:.0e}} at B (claim 7)."""),

("md", """## 4. Time consistency (Section 3.1)

The paper proves that a trader who re-optimises halfway through, with the same lambda, keeps following the original plan.
The cell re-solves the problem from each later date, starting from the holdings the plan says it should have."""),

("code", """x = M.trajectory(p, t1["lambda_u"])
for j in range(1, p.N):
    print(f"re-optimised at day {j}: largest gap {np.abs(M.reoptimised(p, t1['lambda_u'], j) - x[j:]).max():.1e} shares")"""),

("md", """The re-optimised plans equal the rest of the original to {{results.paper.reopt_maxdiff:.0e}} shares (claim 6). The reason
is the random walk: a later date brings no information about future moves that the first date did not have."""),

("md", """## 5. How much risk is in holding, and the value-at-risk choice

Section 3.4 says that holding the whole position for five days has a standard deviation of $2.12 a share and $2.12M in
total, precisely twice the straight line's. Figure 3 then picks the schedule that minimises the 95% value at risk."""),

("code", """print("hold sd per share", round(p.sigma * np.sqrt(p.T), 4), "| hold sd $", f"{p.sigma * np.sqrt(p.T) * p.X:,.0f}",
      "| straight line sd $", f"{np.sqrt(M.ev(p, M.trajectory(p, 0.0))[1]):,.0f}")
fig("fig3_lvar.png")"""),

("md", """Holding gives {{results.paper.sigma_sqrtT:.3f}} a share and ${{results.paper.hold_sd:,.0f}} in total. The straight line's standard
deviation is ${{results.paper.linear_sd:,.0f}}, so the ratio is {{results.paper.hold_to_linear:.3f}}, not exactly two; it is exactly
sqrt(3 / ((1 - 1/N)(1 - 1/(2N)))) for N = 5 periods. I registered a 5% band around two and the claim passes (claim 3), but
"precisely" is too strong.

The 95% L-VaR optimum sits at lambda = {{results.paper.lvar.lambda_u:.2e}}, with expected cost ${{results.paper.lvar.E:,.0f}} and
standard deviation ${{results.paper.lvar.sd:,.0f}}. The L-VaR itself is ${{results.paper.lvar.L_VaR:,.0f}}, or
{{results.paper.lvar.value_share:.2%}} of the $50M position. The paper shows the tangent but prints no numbers for it."""),

("md", """## 6. Drift (Section 4.1)

With a drift alpha the schedule holds back a small static position x-bar = alpha / (2 lambda sigma^2). The paper says this is
about 1,100 shares, or 0.11% of the position, while Table 1 says 11,000."""),

("code", """pa = p.with_(alpha=t1["alpha"])
print("x-bar", round(M.xbar(pa, t1["lambda_u"])), "shares | most a known drift can add: $", round(M.drift_gain_bound(pa, t1["lambda_u"]), 2))"""),

("md", """The formula gives {{results.paper.xbar:,.0f}} shares, {{results.paper.xbar_pct_X:.2f}}% of the position. Table 1 is right and the
text's {{targets.xbar_text.shares:,.0f}} ({{targets.xbar_text.pct_of_X}}%) is off by a factor of ten (claim 4 tests Table 1's
number). The paper's conclusion survives either way: the most a correctly known drift can add is
${{results.paper.drift_gain_bound:,.0f}}, which is {{results.paper.drift_bound_to_cost:.3%}} of the expected cost of the sale."""),

("md", """## 7. Serial correlation and Table 2 (Section 4.2)

If consecutive ten-minute returns are correlated, a trader can lean against them. The paper's one-shift heuristic,
equation (28), gives rho^2 sigma^2 tau^2 / (4 eta) a period, and Table 2 reports the "exact" result from a dynamic
programme it does not show. I wrote the programme for the paper's setup (permanent impact off, as footnote 18 says, no
risk penalty): the state is the deviation from the base schedule and last period's shock. The Riccati equation has a
simple solution. Holding a deviation costs nothing without a risk penalty, so the trader moves it by a fixed multiple
of each shock. The long-run gain is then rho^2 sigma^2 tau^2 / (4 eta (1 - rho)^2) a period, equation (28) divided by
(1 - rho)^2."""),

("code", """tau, per = cfg["serial_correlation"]["tau_day"], tg["table2"]["periods_per_day"]
for r in tg["table2"]["rows"]:
    mine = [per * serial.gain_per_period(r["rho"], t1["sigma"], eta, tau) for eta in tg["table2"]["eta"]]
    print(f"rho {r['rho']:+.1f}  paper {r['gain']}  mine {[round(float(v), 1) for v in mine]}")
print("one-day version, rho -0.5 at 1%: recursion", round(serial.finite_day(-0.5, t1['sigma'], 2.5e-6, tau, per)['gain'], 2),
      "| Monte Carlo", round(serial.simulate_day(-0.5, t1['sigma'], 2.5e-6, tau, per, 100_000, 1), 2))"""),

("code", """fig("fig5_table2.png")
tab("table2")"""),

("md", """All twelve cells match, the largest gap being ${{results.table2.worst_abs:.2f}} (claim 8). Equation (28) does not reproduce
the table: at rho = -0.5 it gives ${{results.table2.rows.2.heuristic.0:,.0f}} where the paper has
${{targets.table2.rows.2.gain.0:,.0f}}. The sign matters too. The table's rows are labelled -0.1, -0.2 and -0.5 while the
text speaks of correlations of 0.5, 0.2 and 0.1; only the negative signs fit, since positive correlation would give
${{results.table2.rows.2.positive_rho.0:,.0f}} at rho = 0.5. The one-day version, with the deviation closed at the end of each
day, gives {{results.table2.finite_to_stationary:.0%}} of the stationary gain at rho = -0.1, so the paper's numbers are the
long-run version.

The paper's conclusion is that these gains are small for institutional trading unless the stock is very liquid and the
correlation very strong. Section 11 tests that on real ten-minute data."""),

("md", """## 8. A scheduled event (Section 4.3, Figure 4)

Volatility is 10% a year until the close of day 2, when an announcement moves it to 5% or 40%. The trader follows one
schedule to the event and then one of two, and picks the holdings at the event to minimise E + lambda V of the whole
strategy, with the paper's mixture variance for the two branches."""),

("code", """S = res["shift"]
print("holdings at the event:", f"{S['x_star']:,.0f}", "| plan that ignores the event:", f"{S['no_event_at_event']:,.0f}")
fig("fig4_parameter_shift.png")"""),

("md", """The optimal strategy arrives at the event holding {{results.shift.x_star:,.0f}} shares, against {{results.shift.no_event_at_event:,.0f}}
for the plan that assumes 10% throughout: {{results.shift.diff_pct_X:.1f}}% of the position sold earlier (claim 9). The trader sells
ahead of the news because one of the outcomes is much riskier. Knowing about the event lowers E + lambda V by
${{results.shift.gain:,.0f}}. This rests on my assumption of even odds, since the paper does not give them."""),

("md", """## 9. Two securities (Appendix A.4)

Security 2 is twice the price, four times as liquid and half as volatile. The paper says security 1's path barely changes
when security 2 is added."""),

("code", """fig("fig6_two_securities.png")
print({k: round(v["sec1_vs_single_pct_X"], 3) for k, v in res["two_sec"].items() if k.startswith("X")}, "% of X, largest gap to the single-security path")"""),

("md", """Security 1's path stays within {{results.two_sec.X10M.sec1_vs_single_pct_X:.2f}}% of the position of its single-security path
(claim 10). Security 2, cheaper to trade, is sold mostly on the first day, and under lambda = 1e-6 it dips briefly short (its low
is {{results.two_sec.X10M.sec2_min:.2%}} of the position), a small version of the hedge the appendix describes.

A post hoc check on the printed example: the text says 10 million shares of each security, but Figure 5's axes stop at
${{results.post_hoc.figure5_axes.E_max:,.0f}} of expected cost. With 10 million shares the three schedules cost up to
${{results.post_hoc.figure5_fit.X10M.E_max:,.0f}}; with 1 million, up to ${{results.post_hoc.figure5_fit.X1M.E_max:,.0f}}. The figure was drawn
for 1 million shares. The paths in Figure 6 do not depend on the size, because everything in the linear model scales
with the position."""),

("md", """## 10. Real prices: does the model's forecast hold?

The paper never meets data. Here the model, calibrated by its own rule, sells blocks of real Dow stocks. The test has a
limit: my sales never happened, so real prices cannot show their impact; the impact is the model's
formula. What real data does test is the risk side: whether the variance the model forecasts from 60 days of history
matches what happens on the next five days of real closes. The cell loads the daily data and profiles it."""),

("code", """d = data.daily(cfg)
d, prof = real.universe(d, cfg)
print(len(prof["kept"]), "stocks kept,", prof["n_days"], "trading days, dropped for coverage:", prof["coverage_dropped"] or "none")
g = d.sort_values(["symbol", "date"]).assign(ret=lambda x: x.groupby("symbol")["close"].pct_change())
print("largest daily move:", f"{g['ret'].abs().max():.1%}", "| windows:", res["real"]["n_windows"], "| dropped by the 30% filter:", res["real"]["n_dropped"])"""),

("md", """All {{results.real.n_stocks}} stocks have complete data, no window tripped the 30% move filter, and the GE and 3M spin-offs
appear in Alpaca's adjusted prices without jumps. That gives {{results.real.n_windows:,}} liquidation windows from
{{results.real.first_date}} to {{results.real.last_date}}.

The calibration comes out close to the paper's setting. The median estimated spread is {{results.real.median_rel_spread_bp:.1f}}
basis points, near the paper's 25 (1/8 on $50), and the median kappa T is {{results.real.median_kappaT:.2f}} against the paper's 3. But
{{results.real.share_spread_floor:.0%}} of windows sit at the one-cent floor, because the Abdi-Ranaldo estimate is zero whenever its
average product is negative. The median block is worth ${{results.real.median_participation_value_musd:,.0f}}M."""),

("code", """tab("real")"""),

("md", """The model's cost forecast is close: TWAP's realised mean is {{results.real.pooled.m0.mean_bp:.0f}} bp against a predicted
{{results.real.pooled.m0.pred_mean_bp:.0f}}. Realised costs are a little lower than forecast for every schedule that spreads the sale,
most likely because these stocks rose over the sample and a seller who waits gains from that.

The risk forecast is close on average but misses window by window. TWAP's standardised errors have a standard deviation
of {{results.real.pooled.m0.z_sd:.3f}}, inside my registered band of 0.85 to 1.15 (claim 12), but on the high side: volatility
clusters, so 60 days of history understate risk in some windows and overstate it in others.

The 95% L-VaR is exceeded in {{results.real.pooled.m1.var95_exceed:.2%}} of windows for the registered schedule and
{{results.real.pooled.m0.var95_exceed:.2%}} for TWAP, both inside 3.5% to 6.5% (claim 13)."""),

("code", """fig("fig8_zscores.png")"""),

("md", """The standardised errors are more peaked than a normal curve and have fatter tails, the usual shape of stock returns.
The two effects appear to cancel near the 95% line, which would explain why the L-VaR coverage comes out right even though the normal
assumption is not."""),

("md", """### Claim 11 and a post hoc correction

I registered claim 11 as: the Almgren-Chriss schedule has a lower realised E + lambda Var than TWAP in at least 80% of
stocks, with Var the variance of realised shortfall across a stock's windows. It holds in only
{{results.real.ac_beats_twap_share:.0%}} of stocks, so the claim fails. The measure was wrong for the question. Across windows,
expected cost itself varies a lot, because the spread estimate jumps between the floor and tens of basis points. The
front-loaded schedule pays more impact, so its expected cost varies more: a standard deviation of
{{results.post_hoc.resid.ac_sd_pred_mean_bp:.0f}} bp across windows against TWAP's {{results.post_hoc.resid.twap_sd_pred_mean_bp:.0f}}. That
spread is not risk, because it is known before trading starts.

Post hoc, and scoring no claim, I measured risk as the variance of realised minus predicted shortfall. On that measure
the registered schedule beats TWAP in {{results.post_hoc.resid.ac_beats_twap:.0%}} of stocks. Its unexpected shortfall has a standard deviation
of {{results.post_hoc.resid.ac_resid_sd_bp:.0f}} bp against a forecast {{results.post_hoc.resid.ac_pred_sd_bp:.0f}}, and TWAP's
{{results.post_hoc.resid.twap_resid_sd_bp:.0f}} bp against {{results.post_hoc.resid.twap_pred_sd_bp:.0f}}."""),

("code", """fig("fig7_real_frontier.png")"""),

("md", """On real closes the frontier traced by the six risk aversions lies on the model's forecast curve. Realised mean costs sit
a little below the forecast, from the rising prices, and realised risk sits almost on it."""),

("md", """## 11. Real ten-minute serial correlation

Section 4.2's claim, tested with real numbers: for each stock I estimate the lag-1 autocorrelation of ten-minute returns
within the day, over 2024 and 2025, then value it with the dynamic programme above, using the stock's own calibrated sigma
and eta. I compare that gain with the daily impact cost of the registered liquidation."""),

("code", """intr = data.intraday(cfg, "AAPL")
print("AAPL:", len(intr), "regular-session bars,", intr["time"].dt.date.nunique(), "days")
fig("fig9_serial.png")
tab("serial")"""),

("md", """The autocorrelations are tiny: the median is {{results.real.rho_median:.3f}}, the range {{results.real.rho_min:.3f}} to
{{results.real.rho_max:.3f}}, and {{results.real.n_rho_negative}} of the {{results.real.n_stocks}} are negative (bid-ask bounce). Valued with the
paper's own programme, the gain is never more than {{results.real.serial_max_ratio:.1e}} of the daily impact cost (claim 14). On these
stocks, trading on ten-minute serial correlation is not worth the effort, as the paper argued."""),

("md", """## 12. Re-evaluation

### Claims

Each claim is scored as registered."""),

("code", """tab("claims")"""),

("md", """### What replicates

Everything the paper computes: the calibration, the schedule and its cost and risk, the frontier and its slope, the
time-consistency theorem, the L-VaR tangent, the drift bound, all of Table 2, the event strategy and the two-security
example. On real prices the model's cost and risk forecasts and its L-VaR coverage hold, and serial correlation is
worth nothing, as the paper says.

### What does not, and why, most likely cause first

1. Claim 11 fails because of my risk measure, not the model. The variance across windows mixed known differences in
   expected cost with risk. The post hoc measure, which removes the forecast, reverses the result.
2. Smaller mismatches inside the paper, none of which breaks a claim: Section 4.1's x-bar is off by ten; Table 2's signs
   contradict the text and its values contradict equation (28); "precisely twice" is {{results.paper.hold_to_linear:.3f}}; and Figure 5 was
   drawn for 1 million shares, not the 10 million in the text.

### What I got wrong

Claim 11's measure. I wrote it as the textbook mean-variance score without noticing that the calibration changes every
window, so the score was not measuring risk. I also built the test case with drift switched on at first, and my first
check of the dynamic programme was a simulation that could not converge. HISTORY.md has the details.

### Against my proposal

I expected modern spreads of a cent or two to make the paper's impact rule useless. The daily-bar spread estimator gives
spreads near the paper's 25 bp instead, so the calibrated schedules look like the paper's. Whether those estimates are
right for Dow stocks is the weakest link in the real-data part.

### Changes after pre-registration

None to the registered design. The residual risk measure and the Figure 5 axis check are post hoc.

### If I took this further

Calibrate impact from real trade data instead of the spread rule (the square-root law of Almgren, Thum, Hauptmann and Li
2005 is the natural next step); use intraday execution at VWAP instead of closes; and use quoted spreads instead of the
daily estimator.

### Limitations

Impact is the model's formula, not observed. Risk is tested on real closes only. The spread estimator is noisy and
floored in almost half the windows."""),

("md", """## 13. Wrap up

How fast should you sell a large block? In the paper's model the answer is a closed-form schedule that front-loads the
sale more the more you fear risk, and every number the paper gives for it reproduces, including Table 2 once the
dynamic programme is written out. On {{results.real.n_windows:,}} real liquidations of Dow stocks, with the paper's own calibration
rule, the model's cost and risk forecasts held, its 95% L-VaR was exceeded in {{results.real.pooled.m1.var95_exceed:.1%}} of windows, and trading on
ten-minute serial correlation was worth close to nothing. Against the straight line, the risk-averse schedule cut
unexpected risk in every stock, at a higher average cost, as the model predicts. Those impact costs come from the paper's
formula, not from real trades.

## References

- Almgren, R. and Chriss, N. (2000). Optimal execution of portfolio transactions. Journal of Risk 3(2), 5-39.
- Abdi, F. and Ranaldo, A. (2017). A simple estimation of bid-ask spreads from daily close, high, and low prices.
  Review of Financial Studies 30(12), 4437-4480.
- Almgren, R., Thum, C., Hauptmann, E. and Li, H. (2005). Direct estimation of equity market impact. Risk 18(7), 58-62.
- Bertsimas, D. and Lo, A. W. (1998). Optimal control of execution costs. Journal of Financial Markets 1(1), 1-50.
- Perold, A. F. (1988). The implementation shortfall: paper versus reality. Journal of Portfolio Management 14(3), 4-9.
- Alpaca Markets. Market data API v2, historical stock bars."""),
]

CURRENCY = re.compile(r"(?<![\\$])\$(?=\d[\d,]*(?:\.\d+)?(?![\d\\^_{}]))")


def escape_dollars(md: str) -> str:
    """Write "$5" as "\\$5" so Jupyter and GitHub do not read two amounts as one formula.

    Code and any paragraph with real math (a backslash, ^, _ or braces between dollar signs) are left as they are.
    """
    chunks = re.split(r"(```.*?```)", md, flags=re.S)
    for i, chunk in enumerate(chunks):
        if chunk.startswith("```"):
            continue
        paras = re.split(r"(\n\s*\n)", chunk)
        for j, para in enumerate(paras):
            if re.search(r"\$[^$\n]*[\\^_{}][^$\n]*\$", re.sub(r"`[^`\n]*`", "", para)):
                continue
            bits = re.split(r"(`[^`\n]*`)", para)
            paras[j] = "".join(b if b.startswith("`") else CURRENCY.sub(r"\\$", b) for b in bits)
        chunks[i] = "".join(paras)
    return "".join(chunks)


def build(ctx: dict) -> nbf.NotebookNode:
    cells = []
    for kind, text in CELLS:
        if kind == "md":
            cells.append(nbf.v4.new_markdown_cell(escape_dollars(render_text(text, ctx))))
        else:
            cells.append(nbf.v4.new_code_cell(text))
    nb = nbf.v4.new_notebook(cells=cells)
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    return nb


def markdown_of(nb) -> list[str]:
    return [c["source"] for c in nb["cells"] if c["cell_type"] == "markdown"]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    nb = build(load_context(ROOT))
    if args.check:
        current = nbf.read(OUT, as_version=4) if OUT.exists() else None
        if current is None or markdown_of(current) != markdown_of(nb):
            print("out of date:", OUT.relative_to(ROOT))
            sys.exit(1)
        print("up to date")
    else:
        OUT.parent.mkdir(exist_ok=True)
        nbf.write(nb, OUT)
        print(OUT.relative_to(ROOT))
