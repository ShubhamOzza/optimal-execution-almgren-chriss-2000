"""One run: Table 1, the frontier and its checks, Table 2, Figure 4, Appendix A.4, the real-data test, the claims,
reports/results.json and the figures.

    PYTHONPATH=src python -m optexec.run_all
"""
from __future__ import annotations

import json
import pickle
import time

import numpy as np
from scipy.optimize import minimize_scalar

from . import data, model as M, multi, real, serial, shift
from .config import ROOT, load_config, load_targets

REPORTS = ROOT / "reports"


def _r(x):
    if isinstance(x, (np.floating, np.integer)):
        return x.item()
    if isinstance(x, np.bool_):
        return bool(x)
    if isinstance(x, np.ndarray):
        return x.tolist()
    raise TypeError(type(x))


def paper_params(tg: dict) -> tuple[M.Params, dict]:
    t1 = tg["table1"]
    rule = M.paper_rule(t1["S0"], t1["annual_vol"], t1["days_per_year"], t1["spread"], t1["adv"],
                        t1["temp_participation"], t1["perm_participation"], t1["annual_growth"])
    # Sections 2-3 have no drift; the model uses Table 1's printed values, the rule is checked against them
    p = M.Params(X=t1["X"], T=t1["T"], N=int(t1["N"]), sigma=t1["sigma"], eps=t1["epsilon"], eta=t1["eta"],
                 gamma=t1["gamma"])
    return p, rule


def paper_case(cfg: dict, tg: dict) -> tuple[dict, dict]:
    p, rule = paper_params(tg)
    t1 = tg["table1"]
    lam = t1["lambda_u"]
    names = {"sigma": "sigma", "alpha": "alpha", "eps": "epsilon", "eta": "eta", "gamma": "gamma"}
    rel = {k: abs(rule[k] / t1[v] - 1) for k, v in names.items()}
    k, _ = M.kappa(p, lam)
    hold_sd = p.sigma * np.sqrt(p.T) * p.X
    lin = M.trajectory(p, 0.0)
    lin_sd = float(np.sqrt(M.ev(p, lin)[1]))
    lams = {n: tg["fig2_lambdas"][n] for n in cfg["model"]["lambdas_fig2"]}
    traj = {n: M.trajectory(p, l) for n, l in lams.items()}
    traj["tangent"] = M.trajectory(p, lam)
    evs = {n: M.ev(p, x) for n, x in traj.items()}
    qp = {f"{l:g}": float(np.abs(M.qp_direct(p, l) - M.trajectory(p, l)).max()) for l in cfg["model"]["qp_check_lambdas"]}
    ec, vc = M.ev_closed(p, lam)
    ed, vd = evs["tangent"]
    closed_rel = max(abs(ec / ed - 1), abs(vc / vd - 1))
    reopt = max(float(np.abs(M.reoptimised(p, lam, j) - traj["tangent"][j:]).max()) for j in range(1, p.N))
    slopes = {f"{l:g}": M.envelope_slope(p, l) for l in (0.0, lam, lams["A"])}
    env_err = max(abs(slopes[f"{lam:g}"] / -lam - 1), abs(slopes[f"{lams['A']:g}"] / -lams["A"] - 1))
    # frontier
    g = cfg["model"]["frontier_lambda_grid"]
    grid = np.concatenate([np.linspace(g["min"], 0, 40), np.geomspace(1e-9, g["max"], g["n"])])
    fr = M.frontier(p, grid)
    # L-VaR: minimise E + lambda_v sqrt(V) along the frontier
    lv = t1["lambda_v"]
    f = lambda z: (lambda e, v: e + lv * np.sqrt(v))(*M.ev(p, M.trajectory(p, 10 ** z)))
    o = minimize_scalar(f, bounds=(-10, -3), method="bounded", options={"xatol": 1e-10})
    e_var, v_var = M.ev(p, M.trajectory(p, 10 ** o.x))
    # drift
    pa = p.with_(alpha=t1["alpha"])
    xb = M.xbar(pa, lam)
    kap = k
    t = np.arange(p.N + 1) * p.tau
    bracket = 1 - (np.sinh(kap * (p.T - t)) + np.sinh(kap * t)) / np.sinh(kap * p.T)
    drift_direct = float(pa.alpha * p.tau * np.sum(bracket[1:] * xb))
    res = {
        "rule": rule, "rule_rel_gap": rel, "kappa": k, "kappaT": k * p.T,
        "kappa_tilde": float(np.sqrt(lam * p.sigma ** 2 / p.eta_tilde)), "eta_tilde": p.eta_tilde,
        "hold_sd": hold_sd, "sigma_sqrtT": p.sigma * np.sqrt(p.T), "linear_sd": lin_sd, "hold_to_linear": hold_sd / lin_sd,
        "ev": {n: {"E": e, "V": v, "sd": float(np.sqrt(v))} for n, (e, v) in evs.items()},
        "trajectories": {n: x.tolist() for n, x in traj.items()},
        "day1_share": {n: float(1 - x[1] / p.X) for n, x in traj.items()},
        "qp_maxdiff": qp, "qp_maxdiff_all": max(qp.values()), "closed_rel": closed_rel, "reopt_maxdiff": reopt,
        "slopes": slopes, "envelope_rel_err": env_err,
        "lvar": {"lambda_u": float(10 ** o.x), "E": e_var, "sd": float(np.sqrt(v_var)), "L_VaR": e_var + lv * np.sqrt(v_var),
                 "value_share": (e_var + lv * np.sqrt(v_var)) / (p.X * t1["S0"])},
        "xbar": xb, "xbar_pct_X": 100 * xb / p.X, "drift_gain_bound": M.drift_gain_bound(pa, lam),
        "drift_gain_direct": drift_direct, "drift_bound_to_cost": M.drift_gain_bound(pa, lam) / ed,
        "variance_cut_vs_naive": 1 - vd / evs["B"][1], "cost_rise_vs_naive": ed / evs["B"][0] - 1,
    }
    return res, {"frontier": fr, "p": p}


def table2(cfg: dict, tg: dict) -> dict:
    t2, sc = tg["table2"], cfg["serial_correlation"]
    sigma, tau, per = tg["table1"]["sigma"], sc["tau_day"], t2["periods_per_day"]
    rows, worst = [], 0.0
    for r in t2["rows"]:
        mine = [per * serial.gain_per_period(r["rho"], sigma, eta, tau) for eta in t2["eta"]]
        fin = [serial.finite_day(r["rho"], sigma, eta, tau, per)["gain"] for eta in t2["eta"]]
        heur = [per * serial.heuristic_per_period(r["rho"], sigma, eta, tau) for eta in t2["eta"]]
        heur_txt = [per * serial.heuristic_per_period(r["rho"], sigma, eta, t2["tau_text"]) for eta in t2["eta"]]
        pos = [per * serial.gain_per_period(-r["rho"], sigma, eta, tau) for eta in t2["eta"]]
        ok = [abs(m - g) <= max(cfg["claims"]["c8_table2"]["abs_usd"], cfg["claims"]["c8_table2"]["rel"] * g)
              for m, g in zip(mine, r["gain"])]
        worst = max(worst, max(abs(m - g) for m, g in zip(mine, r["gain"])))
        rows.append({"rho": r["rho"], "paper": r["gain"], "mine": mine, "finite_day": fin, "heuristic": heur,
                     "heuristic_tau_text": heur_txt, "positive_rho": pos, "ok": ok})
    sim = serial.simulate_day(-0.5, sigma, t2["eta"][0], tau, per, 200_000, 7)
    fd = serial.finite_day(-0.5, sigma, t2["eta"][0], tau, per)["gain"]
    return {"rows": rows, "worst_abs": worst, "all_ok": all(all(r["ok"]) for r in rows),
            "finite_sim_check": {"dp": fd, "mc": sim, "rel": abs(sim / fd - 1)},
            "finite_to_stationary": rows[0]["finite_day"][0] / rows[0]["mine"][0]}


def parameter_shift(cfg: dict, tg: dict) -> dict:
    p, _ = paper_params(tg)
    f4, ps, t1 = tg["fig4"], cfg["parameter_shift"], tg["table1"]
    vol = lambda a: a / np.sqrt(t1["days_per_year"]) * t1["S0"]
    p0 = p.with_(sigma=vol(f4["vol0"]))
    regs = [p.with_(sigma=vol(f4["vol_case1"])), p.with_(sigma=vol(f4["vol_case2"]))]
    o = shift.optimal_shift(p0, regs, ps["probabilities"], ps["lambda"], ps["event_after_day"])
    s = ps["event_after_day"]
    ne = o["no_event"]
    # the no-event plan, judged under the true two-regime risk
    naive_U = shift.compound(p0, regs, ps["probabilities"], ps["lambda"], s, float(ne[s]))["U"]
    return {"x_star": o["x_star"], "no_event_at_event": float(ne[s]), "diff_pct_X": 100 * abs(o["x_star"] - ne[s]) / p.X,
            "x0": o["x0"].tolist(), "branches": [b.tolist() for b in o["branches"]], "no_event": ne.tolist(),
            "E": o["E"], "V": o["V"], "U": o["U"], "U_no_event_plan": naive_U, "gain": naive_U - o["U"],
            "sells_faster": bool(o["x_star"] < ne[s])}


def two_securities(cfg: dict, tg: dict) -> dict:
    t3, ts, t1 = tg["table3"], cfg["two_securities"], tg["table1"]
    v = t3["annual_variance_matrix_pct"]
    vols = [v[0][0] / 100, v[1][1] / 100]
    assert ts["reading"] == "vols_and_cov_root"
    cov = (v[0][1] / 100) ** 2
    corr = np.array([[1, cov / (vols[0] * vols[1])], [cov / (vols[0] * vols[1]), 1]])
    out = {"corr": float(corr[0, 1]), "vols": vols}
    for X in (t3["holdings"], t1["X"]):
        m = multi.build(t3["price"], t3["adv"], vols, corr, ts["spread"], t1["days_per_year"], t1["temp_participation"],
                        t1["perm_participation"], [X, X], t1["T"], int(t1["N"]))
        key = f"X{X / 1e6:g}M"
        traj = {"A": multi.qp_direct(m, tg["fig2_lambdas"]["A"]), "B": multi.qp_direct(m, 0.0),
                "C": multi.qp_direct(m, t3["lambda_C"]), "tangent": multi.qp_direct(m, ts["lambda"])}
        cf = multi.closed_form(m, ts["lambda"])
        single = M.trajectory(M.Params(X=X, T=t1["T"], N=int(t1["N"]), sigma=float(np.sqrt(m["C"][0, 0])),
                                       eps=float(m["eps"][0]), eta=float(m["eta"][0]), gamma=float(m["gamma"][0])), ts["lambda"])
        out[key] = {"traj": {k: x.tolist() for k, x in traj.items()},
                    "ev": {k: dict(zip(("E", "V"), multi.ev(m, x))) for k, x in traj.items()},
                    "closed_vs_qp": float(np.abs(cf - traj["tangent"]).max() / X),
                    "single": single.tolist(),
                    "sec1_vs_single_pct_X": float(100 * np.abs(traj["tangent"][:, 0] - single).max() / X),
                    "sec2_min": float(traj["tangent"][:, 1].min() / X),
                    "sigma_usd": np.sqrt(np.diag(m["C"])).tolist(), "eta": m["eta"].tolist()}
        lams = np.concatenate([np.linspace(t3["lambda_C"], 0, 30), np.geomspace(1e-9, 1e-4, 200)])
        out[key]["frontier"] = [multi.ev(m, multi.qp_direct(m, l)) for l in lams]
    return out


def real_data(cfg: dict, tg: dict) -> tuple[dict, dict]:
    t1 = tg["table1"]
    rule = {"temp_participation": t1["temp_participation"], "perm_participation": t1["perm_participation"]}
    df = data.daily(cfg)
    df, prof = real.universe(df, cfg)
    bt = real.backtest(df, cfg, rule)
    s = real.summarise(bt, cfg, t1["lambda_v"])
    intr = {sym: data.intraday(cfg, sym) for sym in prof["kept"]}
    st = real.serial_table(cfg, s["windows"], intr)
    k = s.pop("windows")
    per = s.pop("per_stock")
    res = {**s, "profile": prof, "per_stock": per.to_dict(orient="records"), "serial": st.to_dict(orient="records"),
           "serial_share_ok": float((st["ratio"] < cfg["claims"]["c14_serial"]["gain_to_cost"]).mean()),
           "serial_max_ratio": float(st["ratio"].max()), "rho_median": float(st["rho"].median()),
           "rho_min": float(st["rho"].min()), "rho_max": float(st["rho"].max()),
           "n_rho_negative": int((st["rho"] < 0).sum()), "bars_per_day_median": float(st["bars_per_day"].median())}
    return res, {"windows": k, "per": per, "serial": st}


def post_hoc(res: dict, tg: dict) -> dict:
    """Labelled post hoc checks (config.yaml, post_hoc); they score no claim."""
    ax = tg["post_hoc_figure_axes"]["figure5"]
    fit = {}
    for key, d in res["two_sec"].items():
        if not key.startswith("X"):
            continue
        e_max = max(v["E"] for v in d["ev"].values())
        v_max = max(v["V"] for v in d["ev"].values())
        fit[key] = {"E_max": e_max, "V_max": v_max, "fits": bool(e_max <= ax["E_max"] and v_max <= ax["V_max"])}
    R = res["real"]
    return {"figure5_fit": fit, "figure5_axes": ax,
            "resid": {"ac_beats_twap": R["post_hoc_ac_beats_twap_resid"], "ac_lower_sd": R["post_hoc_ac_lower_resid_sd"],
                      "twap_resid_sd_bp": R["pooled"]["m0"]["resid_sd_bp"], "ac_resid_sd_bp": R["pooled"]["m1"]["resid_sd_bp"],
                      "twap_pred_sd_bp": R["pooled"]["m0"]["pred_sd_bp"], "ac_pred_sd_bp": R["pooled"]["m1"]["pred_sd_bp"],
                      "twap_sd_pred_mean_bp": R["pooled"]["m0"]["sd_pred_mean_bp"],
                      "ac_sd_pred_mean_bp": R["pooled"]["m1"]["sd_pred_mean_bp"]}}


def main() -> None:
    t0 = time.time()
    cfg, tg = load_config(), load_targets()
    REPORTS.mkdir(exist_ok=True)
    res: dict = {}
    res["paper"], cache = paper_case(cfg, tg)
    res["table2"] = table2(cfg, tg)
    res["shift"] = parameter_shift(cfg, tg)
    res["two_sec"] = two_securities(cfg, tg)
    res["real"], rc = real_data(cfg, tg)
    res["post_hoc"] = post_hoc(res, tg)
    claims(res, cfg, tg)
    run = {**cache, **rc}
    REPORTS.joinpath("cache").mkdir(exist_ok=True)
    (REPORTS / "cache" / "run.pkl").write_bytes(pickle.dumps(run))
    from . import figures
    figures.make_all(run, res, cfg, tg)
    tables(res, cfg, tg)
    res["runtime_s"] = time.time() - t0
    (REPORTS / "results.json").write_text(json.dumps(res, indent=1, default=_r), encoding="utf-8")
    print(f"{res['n_pass']}/{res['n_claims']} claims; {res['runtime_s']:.0f}s")
    for k, c in res["claims"].items():
        print(f"  {k:30s} {c['pass']!s:5s} {c['value']}")


def claims(res: dict, cfg: dict, tg: dict) -> None:
    C, P, R = cfg["claims"], res["paper"], res["real"]
    t1 = tg["table1"]
    cl = {}
    g = max(P["rule_rel_gap"].values())
    cl["c1_table1"] = {"value": g, "pass": bool(g <= C["c1_table1_rel"])}
    ck = C["c2_kappa"]
    cl["c2_kappa"] = {"value": [P["kappa"], P["kappaT"]],
                      "pass": bool(abs(P["kappa"] - tg["kappa"]["kappa"]) <= ck["kappa_abs"]
                                   and abs(P["kappaT"] - tg["kappa"]["kappaT"]) <= ck["kappaT_abs"])}
    c3, h = C["c3_hold_risk"], tg["hold_risk"]
    ok3 = (abs(P["sigma_sqrtT"] - h["sigma_sqrtT"]) <= c3["sigma_sqrtT_abs"]
           and abs(P["hold_sd"] / (h["sqrtV_hold_musd"] * 1e6) - 1) <= c3["sqrtV_rel"]
           and abs(P["hold_to_linear"] / h["ratio_to_linear"] - 1) <= c3["ratio_rel"])
    cl["c3_hold_risk"] = {"value": [P["sigma_sqrtT"], P["hold_sd"], P["hold_to_linear"]], "pass": bool(ok3)}
    gx = abs(P["xbar"] / t1["static_holdings"] - 1)
    cl["c4_xbar"] = {"value": P["xbar"], "pass": bool(gx <= C["c4_xbar_rel"])}
    c5 = C["c5_closed_form"]
    cl["c5_closed_form"] = {"value": [P["qp_maxdiff_all"], P["closed_rel"]],
                            "pass": bool(P["qp_maxdiff_all"] <= c5["traj_shares"] and P["closed_rel"] <= c5["ev_rel"])}
    cl["c6_time_consistency"] = {"value": P["reopt_maxdiff"], "pass": bool(P["reopt_maxdiff"] <= C["c6_time_consistency_shares"])}
    s0 = abs(P["slopes"]["0"])
    cl["c7_envelope"] = {"value": [P["envelope_rel_err"], s0],
                         "pass": bool(P["envelope_rel_err"] <= C["c7_envelope_rel"] and s0 <= C["c7_envelope_rel"] * t1["lambda_u"])}
    cl["c8_table2"] = {"value": res["table2"]["worst_abs"], "pass": bool(res["table2"]["all_ok"])}
    cl["c9_parameter_shift"] = {"value": res["shift"]["diff_pct_X"], "pass": bool(res["shift"]["diff_pct_X"] > C["c9_shift_pct_X"])}
    tw = res["two_sec"][f"X{tg['table3']['holdings'] / 1e6:g}M"]["sec1_vs_single_pct_X"]
    cl["c10_two_securities"] = {"value": tw, "pass": bool(tw <= C["c10_two_sec_pct_X"])}
    cl["c11_real_objective"] = {"value": R["ac_beats_twap_share"], "pass": bool(R["ac_beats_twap_share"] >= C["c11_real_objective_share"])}
    zs = R["pooled"]["m0"]["z_sd"]
    lo, hi = C["c12_z_sd_band"]
    cl["c12_risk_forecast"] = {"value": zs, "pass": bool(lo <= zs <= hi)}
    ex = [R["pooled"]["m1"]["var95_exceed"], R["pooled"]["m0"]["var95_exceed"]]
    lo, hi = C["c13_var95_band"]
    cl["c13_lvar_coverage"] = {"value": ex, "pass": bool(all(lo <= e <= hi for e in ex))}
    cl["c14_serial_gain"] = {"value": R["serial_share_ok"], "pass": bool(R["serial_share_ok"] >= C["c14_serial"]["share"])}
    res["claims"], res["n_claims"], res["n_pass"] = cl, len(cl), sum(c["pass"] for c in cl.values())


CLAIM = {"c1_table1": "Table 1: sigma, alpha, eta, gamma and epsilon from the paper's rules, within 1%",
         "c2_kappa": "Section 3.4: kappa about 0.6 per day and kappa T about 3",
         "c3_hold_risk": "Section 3.4: sigma sqrt(T) = 2.12, hold sd $2.12M, twice the straight line's sd (within 5%)",
         "c4_xbar": "Equation (25): static holding x-bar within 5% of Table 1's 11,000 shares",
         "c5_closed_form": "Equations (17) and (20) equal a direct minimisation and direct sums",
         "c6_time_consistency": "Section 3.1: re-optimising at every date gives the same path",
         "c7_envelope": "Frontier slope dE/dV equals -lambda, and 0 at the naive strategy",
         "c8_table2": "Table 2: all 12 serial-correlation gains within $1 or 1%",
         "c9_parameter_shift": "Figure 4: the pre-event path differs from the no-event path by over 1% of X",
         "c10_two_securities": "Appendix A.4: security 1's path within 2% of X of its single-security path",
         "c11_real_objective": "Real prices: AC beats TWAP on realised E + lambda Var in at least 80% of stocks",
         "c12_risk_forecast": "Real prices: TWAP's shortfall z-scores have sd between 0.85 and 1.15",
         "c13_lvar_coverage": "Real prices: 95% L-VaR exceeded in 3.5% to 6.5% of windows (AC and TWAP)",
         "c14_serial_gain": "Real 10-minute bars: serial-correlation gain under 1% of impact cost in 90% of stocks"}


def _val(k, c):
    v = c["value"]
    fmt = {"c1_table1": lambda: f"largest gap {v:.2%}",
           "c2_kappa": lambda: f"kappa {v[0]:.3f}/day, kappa T {v[1]:.2f}",
           "c3_hold_risk": lambda: f"{v[0]:.3f}, ${v[1] / 1e6:.3f}M, ratio {v[2]:.3f}",
           "c4_xbar": lambda: f"{v:,.0f} shares",
           "c5_closed_form": lambda: f"path gap {v[0]:.1e} shares, E/V gap {v[1]:.1e}",
           "c6_time_consistency": lambda: f"largest gap {v:.1e} shares",
           "c7_envelope": lambda: f"slope error {v[0]:.2%}, naive slope {v[1]:.1e}",
           "c8_table2": lambda: f"largest gap ${v:.2f}",
           "c9_parameter_shift": lambda: f"{v:.1f}% of X",
           "c10_two_securities": lambda: f"{v:.2f}% of X",
           "c11_real_objective": lambda: f"{v:.0%} of stocks",
           "c12_risk_forecast": lambda: f"sd {v:.3f}",
           "c13_lvar_coverage": lambda: f"AC {v[0]:.2%}, TWAP {v[1]:.2%}",
           "c14_serial_gain": lambda: f"{v:.0%} of stocks"}
    return fmt[k]()


def tables(res: dict, cfg: dict, tg: dict) -> None:
    T: dict = {}
    T["claims"] = {"columns": ["Claim", "Value", "Result"],
                   "rows": [{"Claim": CLAIM[k], "Value": _val(k, c), "Result": "pass" if c["pass"] else "fail"}
                            for k, c in res["claims"].items()]}
    P, t1 = res["paper"], tg["table1"]
    lab = {"sigma": ("Volatility sigma, $/share/day^0.5", "sigma"), "alpha": ("Drift alpha, $/share/day", "alpha"),
           "eps": ("Fixed cost epsilon, $/share", "epsilon"), "eta": ("Temporary impact eta", "eta"),
           "gamma": ("Permanent impact gamma", "gamma")}
    T["table1"] = {"columns": ["Parameter", "From the paper's rule", "Table 1", "Gap"],
                   "rows": [{"Parameter": l, "From the paper's rule": f"{P['rule'][k]:.4g}", "Table 1": f"{t1[v]:.4g}",
                             "Gap": f"{P['rule_rel_gap'][k]:.2%}"} for k, (l, v) in lab.items()]}
    names = {"A": "A, lambda = 2e-6", "tangent": "Tangent, lambda = 1e-6", "B": "B, naive, lambda = 0", "C": "C, lambda = -2e-7"}
    T["frontier"] = {"columns": ["Strategy", "Expected cost", "Cost sd", "Sold on day 1"],
                     "rows": [{"Strategy": names[n], "Expected cost": f"${P['ev'][n]['E']:,.0f}",
                               "Cost sd": f"${P['ev'][n]['sd']:,.0f}", "Sold on day 1": f"{P['day1_share'][n]:.1%}"}
                              for n in ("A", "tangent", "B", "C")]}
    t2 = res["table2"]
    cols = [f"{int(100 * x)}% of volume" for x in tg["table2"]["participation"]]
    rows = []
    for r in t2["rows"]:
        for kind, lab2 in (("paper", "paper"), ("mine", "mine, stationary DP"), ("finite_day", "mine, one day closed out"),
                           ("heuristic", "equation (28)")):
            rows.append({"rho": f"{r['rho']:g}", "Source": lab2,
                         **{c: f"{v:,.0f}" if kind == "paper" else f"{v:,.1f}" for c, v in zip(cols, r[kind])}})
    T["table2"] = {"columns": ["rho", "Source"] + cols, "rows": rows}
    R = res["real"]
    strat = [("imm", "Immediate (all at the first close)")] + [
        (f"m{m:g}", "TWAP (lambda = 0)" if m == 0 else f"AC, {m:g} x registered lambda")
        for m in cfg["real"]["lambda_multipliers"]]
    rows = []
    for t, l in strat:
        d = R["pooled"][t]
        rows.append({"Strategy": l, "Predicted mean, bp": f"{d['pred_mean_bp']:.2f}", "Realised mean, bp": f"{d['mean_bp']:.2f}",
                     "Predicted sd, bp": f"{d.get('pred_sd_bp', 0.0):.1f}", "Realised sd, bp": f"{d['sd_bp']:.1f}",
                     "z sd": f"{d['z_sd']:.3f}" if "z_sd" in d else "",
                     "Above 95% L-VaR": f"{d['var95_exceed']:.2%}" if "var95_exceed" in d else ""})
    T["real"] = {"columns": list(rows[0]), "rows": rows}
    rows = []
    for s in sorted(R["serial"], key=lambda r: r["symbol"]):
        rows.append({"Stock": s["symbol"], "10-min rho": f"{s['rho']:.3f}", "Gain, $/day": f"{s['gain_day']:,.2f}",
                     "Impact cost, $/day": f"{s['cost_day']:,.0f}", "Gain / cost": f"{s['ratio']:.2e}"})
    T["serial"] = {"columns": list(rows[0]), "rows": rows}
    res["tables"] = T


if __name__ == "__main__":
    main()
