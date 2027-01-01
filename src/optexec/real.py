"""The paper's model, with its own calibration rule, on real daily closes of the Dow 30 members of January 2016.

In each stock and each non-overlapping 5-day window the model is calibrated on the 60 days up to the decision close,
a block of 20% of median daily volume is sold at the closes, and the shortfall is measured on the real price path.
Impact is added with the model's own formula: my sales never happened, so real prices cannot show their impact.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .model import Params, ev, kappa, trajectory
from .serial import gain_per_period


def abdi_ranaldo(high: np.ndarray, low: np.ndarray, close: np.ndarray) -> float:
    """Relative spread from daily close, high and low (Abdi and Ranaldo 2017): 2 sqrt(max(E[(c_t - m_t)(c_t - m_{t+1})], 0))."""
    c, m = np.log(close), 0.5 * (np.log(high) + np.log(low))
    prod = (c[:-1] - m[:-1]) * (c[:-1] - m[1:])
    return float(2 * np.sqrt(max(prod.mean(), 0.0)))


def universe(df: pd.DataFrame, cfg: dict) -> tuple[pd.DataFrame, dict]:
    r = cfg["real"]
    days = df["date"].nunique()
    cov = df.groupby("symbol")["date"].nunique() / days
    keep = cov[cov >= r["min_coverage"]].index.tolist()
    dropped = {s: float(cov[s]) for s in cov.index if s not in keep}
    return df[df["symbol"].isin(keep)].copy(), {"coverage_dropped": dropped, "n_days": int(days),
                                                  "kept": sorted(keep)}


def calibrate(h, l, c, v, rule: dict, spread_floor: float) -> dict:
    S0 = float(c[-1])
    rel = abdi_ranaldo(h, l, c)
    spread = max(rel * S0, spread_floor)
    adv = float(np.median(v))
    return {"S0": S0, "sigma": float(np.std(np.diff(c), ddof=1)), "adv": adv, "spread": spread, "rel_spread": rel,
            "eps": spread / 2, "eta": spread / (rule["temp_participation"] * adv),
            "gamma": spread / (rule["perm_participation"] * adv)}


def realised(p: Params, x: np.ndarray, closes: np.ndarray) -> float:
    """Shortfall X S0 - sum n_k S~_k with trade k at close k-1 less permanent and temporary impact."""
    n = x[:-1] - x[1:]
    sold_before = p.X - x[:-1]
    px = closes[:len(n)] - p.gamma * sold_before - p.eps * np.sign(n) - p.eta * n / p.tau
    return float(p.X * closes[0] - np.sum(n * px))


def backtest(df: pd.DataFrame, cfg: dict, rule: dict) -> pd.DataFrame:
    r = cfg["real"]
    L, N = r["calib_days"], r["window_days"]
    out = []
    for sym, g in df.sort_values("date").groupby("symbol"):
        g = g.reset_index(drop=True)
        h, l, c, v = (g[k].to_numpy(float) for k in ("high", "low", "close", "volume"))
        move = np.abs(np.diff(c) / c[:-1])
        for i in range(L - 1, len(g) - N, N):
            lo, hi = i - L + 1, i + N - 1
            if move[lo:hi].max() > r["max_abs_move"]:
                out.append({"symbol": sym, "date": g["date"][i], "dropped": True})
                continue
            cal = calibrate(h[lo:i + 1], l[lo:i + 1], c[lo:i + 1], v[lo:i + 1], rule, r["spread_floor_usd"])
            X = r["participation"] * cal["adv"]
            p = Params(X=X, T=float(N), N=N, sigma=cal["sigma"], eps=cal["eps"], eta=cal["eta"], gamma=cal["gamma"])
            closes = c[i:i + N]
            value = X * cal["S0"]
            lam0 = r["lambda_times_value"] / value
            row = {"symbol": sym, "date": g["date"][i], "dropped": False, "value": value, **cal}
            # immediate sale: everything at the decision close
            xi = np.array([X] + [0.0] * N)
            row["imm_sf"] = realised(p, xi, closes)
            row["imm_E"], _ = ev(p, xi)
            for mult in r["lambda_multipliers"]:
                x = trajectory(p, lam0 * mult)
                E, V = ev(p, x)
                tag = f"m{mult:g}"
                row[f"{tag}_sf"] = realised(p, x, closes)
                row[f"{tag}_E"], row[f"{tag}_V"] = E, V
            row["kappaT"] = kappa(p, lam0)[0] * p.T
            row["day1_share"] = float(1 - trajectory(p, lam0)[1] / X)
            out.append(row)
    return pd.DataFrame(out)


def summarise(bt: pd.DataFrame, cfg: dict, z95: float) -> dict:
    r = cfg["real"]
    k = bt[~bt["dropped"]].copy()
    lv = r["lambda_times_value"]
    tags = [f"m{m:g}" for m in r["lambda_multipliers"]]
    res = {"n_windows": int(len(k)), "n_dropped": int(bt["dropped"].sum()), "n_stocks": int(k["symbol"].nunique()),
           "first_date": str(k["date"].min().date()), "last_date": str(k["date"].max().date())}
    # shortfall as a fraction of position value, per strategy
    for t in ["imm"] + tags:
        k[f"{t}_s"] = k[f"{t}_sf"] / k["value"]
        k[f"{t}_Es"] = k[f"{t}_E"] / k["value"]
    per = []
    for sym, g in k.groupby("symbol"):
        row = {"symbol": sym, "n": len(g)}
        for t in ["imm"] + tags:
            s = g[f"{t}_s"]
            row[f"{t}_mean_bp"] = 1e4 * s.mean()
            row[f"{t}_sd_bp"] = 1e4 * s.std(ddof=1)
            row[f"{t}_U_bp"] = 1e4 * (s.mean() + lv * s.var(ddof=1))
            row[f"{t}_pred_bp"] = 1e4 * g[f"{t}_Es"].mean()
            u = s - g[f"{t}_Es"]                       # post hoc: the unexpected part of the shortfall
            row[f"{t}_resid_sd_bp"] = 1e4 * u.std(ddof=1)
            row[f"{t}_Uresid_bp"] = 1e4 * (s.mean() + lv * u.var(ddof=1))
        per.append(row)
    per = pd.DataFrame(per)
    res["per_stock"] = per
    pooled = {}
    for t in ["imm"] + tags:
        s = k[f"{t}_s"]
        u = s - k[f"{t}_Es"]
        d = {"mean_bp": 1e4 * s.mean(), "sd_bp": 1e4 * s.std(ddof=1), "pred_mean_bp": 1e4 * k[f"{t}_Es"].mean(),
             "U_bp": 1e4 * (s.mean() + lv * s.var(ddof=1)), "resid_sd_bp": 1e4 * u.std(ddof=1),
             "sd_pred_mean_bp": 1e4 * k[f"{t}_Es"].std(ddof=1)}
        if t != "imm":                                 # the immediate sale has no price risk in the model
            V = k[f"{t}_V"]
            z = (k[f"{t}_sf"] - k[f"{t}_E"]) / np.sqrt(V)
            d["z_sd"] = float(z.std(ddof=1))
            d["z_mean"] = float(z.mean())
            d["var95_exceed"] = float((z > z95).mean())
            d["pred_sd_bp"] = 1e4 * float(np.sqrt((V / k["value"] ** 2).mean()))
        pooled[t] = {kk: float(vv) for kk, vv in d.items()}
    res["pooled"] = pooled
    res["ac_beats_twap_share"] = float((per["m1_U_bp"] < per["m0_U_bp"]).mean())
    res["post_hoc_ac_beats_twap_resid"] = float((per["m1_Uresid_bp"] < per["m0_Uresid_bp"]).mean())
    res["post_hoc_ac_lower_resid_sd"] = float((per["m1_resid_sd_bp"] < per["m0_resid_sd_bp"]).mean())
    res["median_rel_spread_bp"] = float(1e4 * k["rel_spread"].median())
    res["share_spread_floor"] = float((k["spread"] <= r["spread_floor_usd"] + 1e-12).mean())
    res["median_kappaT"] = float(k["kappaT"].median())
    res["median_day1_share"] = float(k["day1_share"].median())
    res["median_participation_value_musd"] = float(k["value"].median() / 1e6)
    res["windows"] = k
    return res


def serial_table(cfg: dict, k: pd.DataFrame, intraday: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Per stock: 10-minute lag-1 autocorrelation within the day and the Section 4.2 gain against impact cost."""
    it = cfg["real"]["intraday"]
    tau = cfg["serial_correlation"]["tau_day"]
    lo, hi = pd.Timestamp(it["start"]), pd.Timestamp(it["end"])
    rows = []
    for sym, bars in intraday.items():
        b = bars.sort_values("time").copy()
        b["day"] = b["time"].dt.date
        b["r"] = np.log(b["close"]).groupby(b["day"]).diff()
        b["r_lag"] = b.groupby("day")["r"].shift(1)
        pair = b.dropna(subset=["r", "r_lag"])
        rho = float(np.corrcoef(pair["r"], pair["r_lag"])[0, 1])
        w = k[(k["symbol"] == sym) & (k["date"] >= lo) & (k["date"] <= hi)]
        sigma, eta = float(w["sigma"].mean()), float(w["eta"].mean())
        gain_day = gain_per_period(rho, sigma, eta, tau) / tau
        cost_day = float((w["m1_E"] / cfg["real"]["window_days"]).mean())
        rows.append({"symbol": sym, "rho": rho, "n_pairs": int(len(pair)), "bars_per_day": float(b.groupby("day").size().mean()),
                     "gain_day": gain_day, "cost_day": cost_day, "ratio": gain_day / cost_day})
    return pd.DataFrame(rows)
