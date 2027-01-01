# How fast should you sell a large block? A replication of Almgren and Chriss (2000), tested on real prices

<!-- README.md is generated from README.template.md by tools/render.py. Edit the template, not README.md. -->

A replication of Almgren and Chriss (2000), "Optimal execution of portfolio transactions" (Journal of Risk 3(2), 5-39),
done as an independent project for my portfolio. The idea came from a set of quant project posts that listed optimal
execution among the classic models; no code was taken from them.

Selling a large position fast costs market impact; selling slowly leaves it exposed to price moves. With linear impact
and a random-walk price, the paper solves the trade-off in closed form, builds an efficient frontier of expected cost
against variance, defines a liquidity-adjusted VaR, and argues that drift and serial correlation are worth very little.
I reproduced every number it gives and then ran the model, with the paper's own calibration rule, on
{{results.real.n_windows:,}} five-day liquidations of {{results.real.n_stocks}} Dow stocks from {{results.real.first_date}} to
{{results.real.last_date}}.

Start with the notebook: [`notebooks/Almgren_Chriss_Replication.ipynb`](notebooks/Almgren_Chriss_Replication.ipynb). Every
number here and there is read from `reports/results.json`; the tests fail if either document falls out of date.

## Results in one table

{{results.n_pass}} of {{results.n_claims}} pre-registered claims hold.

{{table:claims}}

## Table 1 from the paper's rules

{{table:table1}}

## The frontier on the paper's test case

{{table:frontier}}

## Table 2: gain from serial correlation, $ per day

{{table:table2}}

## Real prices: predicted and realised shortfall, pooled over all windows

{{table:real}}

## Real ten-minute serial correlation and its value

{{table:serial}}

## What matched and what did not

- The schedule (17) equals a direct numerical minimisation to {{results.paper.qp_maxdiff_all:.0e}} shares; kappa is
  {{results.paper.kappa:.3f}} a day and kappa T {{results.paper.kappaT:.2f}} (paper: about {{targets.kappa.kappa}} and {{targets.kappa.kappaT}}).
- Table 2 reproduces to ${{results.table2.worst_abs:.2f}} with a dynamic programme, whose gain is the paper's equation (28)
  divided by (1 - rho)^2. Equation (28) itself does not give the table, and only the table's negative correlations fit.
- Slips in the paper: Section 4.1's static holding of {{targets.xbar_text.shares:,.0f}} shares is {{results.paper.xbar:,.0f}}
  (Table 1 has it right); holding is {{results.paper.hold_to_linear:.3f}} times as risky as the straight line, not "precisely
  twice"; Figure 5 was drawn for 1 million shares of each security, not the 10 million in the text.
- On real closes the model's risk forecast holds on average, the 95% L-VaR is exceeded in
  {{results.real.pooled.m1.var95_exceed:.2%}} (Almgren-Chriss) and {{results.real.pooled.m0.var95_exceed:.2%}} (TWAP) of windows, and
  ten-minute serial correlation is worth at most {{results.real.serial_max_ratio:.1e}} of the daily impact cost.
- Claim 11 fails: on realised E + lambda Var across windows the risk-averse schedule beats TWAP in only
  {{results.real.ac_beats_twap_share:.0%}} of stocks. That variance mixes known differences in expected cost with risk. Post hoc,
  measuring risk as realised minus predicted shortfall, it beats TWAP in {{results.post_hoc.resid.ac_beats_twap:.0%}} of stocks.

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
PYTHONPATH=src python -m optexec.run_all                   # about {{results.runtime_s:.0f}} seconds once data are cached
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
  {{results.real.share_spread_floor:.0%}} of windows.
- Execution at the daily close; Figure 4's outcome probabilities and Table 3's covariance reading are my assumptions.

## References

- Almgren, R. and Chriss, N. (2000). Optimal execution of portfolio transactions. Journal of Risk 3(2), 5-39.
- Abdi, F. and Ranaldo, A. (2017). A simple estimation of bid-ask spreads from daily close, high, and low prices.
  Review of Financial Studies 30(12), 4437-4480.

Project page: https://shubhamozza.github.io/optimal-execution-almgren-chriss-2000/.
Portfolio: https://shubhamozza.github.io/shubhamoza.github.io/.
