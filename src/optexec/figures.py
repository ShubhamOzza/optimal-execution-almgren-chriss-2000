"""Figures, all drawn from the run's own data (static PNGs, white surface, palette from vizstyle).

    PYTHONPATH=src python -m optexec.figures      # redraw from reports/cache/run.pkl and reports/results.json
"""
from __future__ import annotations

import json
import pickle

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FuncFormatter

from . import vizstyle as V
from .config import ROOT, load_config, load_targets

FIG = ROOT / "figures"
COL = {"A": V.SERIES[0], "tangent": V.SERIES[2], "B": V.NEUTRAL, "C": V.SERIES[1]}
LAB = {"A": "A: lambda = 2e-6", "tangent": "lambda = 1e-6", "B": "B: naive, lambda = 0", "C": "C: lambda = -2e-7"}
M_FMT = FuncFormatter(lambda v, _: "0" if v == 0 else f"{v / 1e6:g}M")


def _save(fig, name):
    FIG.mkdir(exist_ok=True)
    fig.savefig(FIG / name)
    plt.close(fig)


def frontier_fig(run, res):
    fr = run["frontier"]
    P = res["paper"]
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    eff = fr[fr[:, 0] >= 0]
    bad = fr[fr[:, 0] <= 0]
    ax.plot(eff[:, 2], eff[:, 1], color=V.SERIES[0], label="Efficient frontier (lambda at or above 0)")
    ax.plot(bad[:, 2], bad[:, 1], color=V.SERIES[0], ls="--", lw=1.4, label="Risk-loving schedules (lambda below 0)")
    t = P["ev"]["tangent"]
    lam = res["tangent_lambda"]
    vv = np.linspace(0, 1.2e12, 50)
    ax.plot(vv, t["E"] - lam * (vv - t["V"]), color=V.NEUTRAL, lw=1, label="Slope -lambda at lambda = 1e-6")
    for n in ("A", "tangent", "B", "C"):
        e = P["ev"][n]
        ax.scatter(e["V"], e["E"], s=46, color=COL[n], zorder=5, edgecolor="white", linewidth=1.2)
        ax.annotate(n if n != "tangent" else "1e-6", (e["V"], e["E"]), xytext=(7, 4), textcoords="offset points",
                    fontsize=9, color=V.INK)
    ax.set_xlim(0, 2.0e12)
    ax.set_ylim(0.4e6, 2.6e6)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v / 1e12:g}"))
    ax.yaxis.set_major_formatter(M_FMT)
    ax.set_xlabel("Variance of shortfall, $^2 x 10^12")
    ax.set_ylabel("Expected shortfall, $")
    ax.set_title("The efficient frontier of Figure 1, redrawn from the closed form")
    ax.legend(loc="upper right")
    _save(fig, "fig1_frontier.png")


def trajectories_fig(res):
    P = res["paper"]
    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    for n in ("A", "tangent", "B", "C"):
        x = np.array(P["trajectories"][n])
        ax.plot(range(len(x)), x, marker="o", ms=5, color=COL[n], label=LAB[n])
    ax.yaxis.set_major_formatter(M_FMT)
    ax.set_xlabel("Day")
    ax.set_ylabel("Shares still held")
    ax.set_title("Optimal holdings for the three strategies of Figure 2")
    ax.legend()
    _save(fig, "fig2_trajectories.png")


def var_fig(run, res, tg):
    fr = run["frontier"]
    eff = fr[fr[:, 0] >= 0]
    L = res["paper"]["lvar"]
    lv = tg["table1"]["lambda_v"]
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    ax.plot(np.sqrt(eff[:, 2]), eff[:, 1], color=V.SERIES[0], label="Efficient frontier")
    s = np.linspace(0, 1.2e6, 50)
    ax.plot(s, L["L_VaR"] - lv * s, color=V.NEUTRAL, lw=1, label=f"Line E + {lv} sd = L-VaR")
    ax.scatter(L["sd"], L["E"], s=50, color=V.SERIES[1], zorder=5, edgecolor="white", linewidth=1.2,
               label="95% L-VaR optimum")
    ax.set_xlim(0, 1.2e6)
    ax.set_ylim(0.4e6, 2.6e6)
    ax.xaxis.set_major_formatter(M_FMT)
    ax.yaxis.set_major_formatter(M_FMT)
    ax.set_xlabel("Standard deviation of shortfall, $")
    ax.set_ylabel("Expected shortfall, $")
    ax.set_title(f"95% value at risk picks the tangent with slope -{lv} (Figure 3)")
    ax.legend(loc="upper right")
    _save(fig, "fig3_lvar.png")


def shift_fig(res, cfg):
    S = res["shift"]
    s = cfg["parameter_shift"]["event_after_day"]
    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    ax.plot(range(len(S["no_event"])), S["no_event"], color=V.NEUTRAL, ls="--", marker="o", ms=4,
            label="Plan that ignores the event")
    ax.plot(range(s + 1), S["x0"], color=V.SERIES[0], marker="o", ms=5, label="Before the event")
    ax.plot(range(s, len(S["no_event"])), S["branches"][0], color=V.SERIES[2], marker="o", ms=5,
            label="After: volatility falls to 5%")
    ax.plot(range(s, len(S["no_event"])), S["branches"][1], color=V.SERIES[1], marker="o", ms=5,
            label="After: volatility rises to 40%")
    ax.axvline(s, color=V.GRID, lw=3, zorder=0)
    ax.yaxis.set_major_formatter(M_FMT)
    ax.set_xlabel("Day")
    ax.set_ylabel("Shares still held")
    ax.set_title("A scheduled volatility event after day 2 (Figure 4)")
    ax.legend()
    _save(fig, "fig4_parameter_shift.png")


def table2_fig(res, tg):
    t2 = res["table2"]
    part = [100 * p for p in tg["table2"]["participation"]]
    fig, axs = plt.subplots(1, 3, figsize=(10.5, 3.6), sharey=False)
    for ax, r in zip(axs, t2["rows"]):
        ax.plot(part, r["heuristic"], color=V.NEUTRAL, marker="x", ls="--", lw=1.2, label="Equation (28)")
        ax.plot(part, r["mine"], color=V.SERIES[0], marker="o", ms=5, label="Stationary DP (mine)")
        ax.scatter(part, r["paper"], s=70, facecolor="none", edgecolor=V.SERIES[1], linewidth=1.6, zorder=5,
                   label="Table 2 (paper)")
        ax.set_xscale("log")
        ax.set_xticks(part, [f"{p:g}%" for p in part])
        ax.minorticks_off()
        ax.set_ylim(0, None)
        ax.set_title(f"rho = {r['rho']:g}")
        ax.set_xlabel("Volume share that costs one spread")
    axs[0].set_ylabel("Gain, $ per day")
    axs[0].legend(loc="upper left")
    fig.suptitle("Gain from trading on serial correlation: the paper's Table 2 and the dynamic programme", y=1.02,
                 fontsize=11, fontweight="semibold", color=V.INK)
    fig.tight_layout()
    _save(fig, "fig5_table2.png")


def two_sec_fig(res, tg):
    key = f"X{tg['table3']['holdings'] / 1e6:g}M"
    D = res["two_sec"][key]
    X = tg["table3"]["holdings"]
    cols = {"A": V.SERIES[0], "B": V.NEUTRAL, "C": V.SERIES[1], "tangent": V.SERIES[2]}
    labs = {"A": "A: lambda = 2e-6", "B": "B: naive", "C": "C: lambda = -5e-8", "tangent": "lambda = 1e-6"}
    fig, axs = plt.subplots(1, 2, figsize=(10.5, 3.8), sharey=True)
    for j, ax in enumerate(axs):
        for n in ("A", "tangent", "B", "C"):
            x = np.array(D["traj"][n])[:, j] / X
            ax.plot(range(len(x)), x, marker="o", ms=4, color=cols[n], label=labs[n])
        if j == 0:
            ax.plot(range(len(D["single"])), np.array(D["single"]) / X, color=V.INK_2, ls=":", lw=1.6,
                    label="Security 1 alone, lambda = 1e-6")
        ax.axhline(0, color=V.INK_2, lw=0.8)
        ax.set_title(f"Security {j + 1}")
        ax.set_xlabel("Day")
    axs[0].set_ylabel("Share of the position still held")
    axs[0].legend(fontsize=8)
    fig.suptitle("Two securities (Appendix A.4, Figure 6)", y=1.02, fontsize=11, fontweight="semibold", color=V.INK)
    fig.tight_layout()
    _save(fig, "fig6_two_securities.png")


def real_frontier_fig(res, cfg):
    R = res["real"]["pooled"]
    ms = cfg["real"]["lambda_multipliers"]
    tags = [f"m{m:g}" for m in ms]
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    ax.plot([R[t]["pred_sd_bp"] for t in tags], [R[t]["pred_mean_bp"] for t in tags], color=V.NEUTRAL, ls="--",
            marker="o", ms=5, label="Model prediction (average over windows)")
    ax.plot([R[t]["resid_sd_bp"] for t in tags], [R[t]["mean_bp"] for t in tags], color=V.SERIES[0], marker="o", ms=6,
            label="Realised on real closes")
    for t, m in zip(tags, ms):
        name = "TWAP" if m == 0 else f"{m:g}x"
        ax.annotate(name, (R[t]["resid_sd_bp"], R[t]["mean_bp"]), xytext=(-4, -14), textcoords="offset points",
                    fontsize=8.5, color=V.INK, ha="right")
    ax.set_xlabel("Sd of shortfall minus its forecast, bp of position value (post hoc risk measure)")
    ax.set_ylabel("Mean shortfall, bp")
    ax.set_title("Real Dow stocks, 2016 to 2025: cost against unexpected risk")
    ax.legend(loc="upper right")
    _save(fig, "fig7_real_frontier.png")


def z_fig(run, res, cfg, tg):
    k = run["windows"]
    lv = tg["table1"]["lambda_v"]
    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    bins = np.linspace(-6, 6, 97)
    for t, c, l in (("m0", V.SERIES[0], "TWAP"), ("m1", V.SERIES[1], "AC, registered lambda")):
        z = (k[f"{t}_sf"] - k[f"{t}_E"]) / np.sqrt(k[f"{t}_V"])
        ax.hist(z.clip(-6, 6), bins=bins, density=True, histtype="step", lw=1.8, color=c, label=l)
    g = np.linspace(-6, 6, 300)
    ax.plot(g, np.exp(-g ** 2 / 2) / np.sqrt(2 * np.pi), color=V.NEUTRAL, lw=1.2, ls="--", label="Standard normal")
    ax.axvline(lv, color=V.INK_2, lw=1)
    ax.annotate("95% L-VaR line", (lv, 0.42), xytext=(6, 0), textcoords="offset points", fontsize=8.5, color=V.INK)
    ax.set_xlabel("(realised shortfall - predicted mean) / predicted sd")
    ax.set_ylabel("Density")
    ax.set_title("How well the model's risk forecast fits real windows")
    ax.legend(loc="upper left")
    _save(fig, "fig8_zscores.png")


def serial_fig(res):
    st = sorted(res["real"]["serial"], key=lambda r: r["rho"])
    fig, axs = plt.subplots(1, 2, figsize=(10.5, 4.2))
    y = np.arange(len(st))
    axs[0].barh(y, [s["rho"] for s in st], color=V.SERIES[0], height=0.7)
    axs[0].set_yticks(y, [s["symbol"] for s in st], fontsize=7.5)
    axs[0].axvline(0, color=V.INK_2, lw=0.8)
    axs[0].set_xlabel("Lag-1 autocorrelation of 10-minute returns")
    axs[0].set_title("Serial correlation, 2024 to 2025")
    axs[1].barh(y, [s["ratio"] for s in st], color=V.SERIES[2], height=0.7)
    axs[1].set_yticks(y, [""] * len(st))
    axs[1].set_xscale("log")
    axs[1].set_xlabel("Gain from trading on it / daily impact cost")
    axs[1].set_title("Its value against the cost of the sale")
    fig.tight_layout()
    _save(fig, "fig9_serial.png")


def make_all(run, res, cfg, tg):
    V.apply()
    res = {**res, "tangent_lambda": tg["table1"]["lambda_u"]}
    frontier_fig(run, res)
    trajectories_fig(res)
    var_fig(run, res, tg)
    shift_fig(res, cfg)
    table2_fig(res, tg)
    two_sec_fig(res, tg)
    real_frontier_fig(res, cfg)
    z_fig(run, res, cfg, tg)
    serial_fig(res)


if __name__ == "__main__":
    run = pickle.loads((ROOT / "reports" / "cache" / "run.pkl").read_bytes())
    res = json.loads((ROOT / "reports" / "results.json").read_text(encoding="utf-8"))
    make_all(run, res, load_config(), load_targets())
