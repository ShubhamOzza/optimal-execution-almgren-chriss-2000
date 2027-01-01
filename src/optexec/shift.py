"""Section 4.3 and Figure 4: a scheduled event that moves volatility to one of several new regimes."""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize_scalar

from .model import Params, ev, kappa, trajectory


def _segment(p: Params, lam: float, x_start: float, x_end: float, k_steps: int) -> np.ndarray:
    """Optimal holdings over k_steps periods between fixed end points: sinh combination, or a line at lam = 0."""
    q = p.with_(X=1.0, T=k_steps * p.tau, N=k_steps)
    k, kind = kappa(q, lam)
    t = np.arange(k_steps + 1) * p.tau
    L = k_steps * p.tau
    if kind == "line":
        return x_start * (1 - t / L) + x_end * t / L
    f = np.sinh if kind == "sinh" else np.sin
    return (x_start * f(k * (L - t)) + x_end * f(k * t)) / f(k * L)


def _seg_ev(p: Params, x: np.ndarray) -> tuple[float, float]:
    """E and V of a segment from its own trades; the segment's first holding is not at risk inside it."""
    seg = p.with_(X=float(x[0]), T=(len(x) - 1) * p.tau, N=len(x) - 1)
    return ev(seg, x)


def compound(p0: Params, regimes: list[Params], probs: list[float], lam: float, s: int, x_star: float) -> dict:
    x0 = _segment(p0, lam, p0.X, x_star, s)
    E0, V0 = _seg_ev(p0, x0)
    # permanent impact splits cleanly: gamma * sum x_k n_k over the whole path is the sum over the two segments
    branches, Ej, Vj = [], [], []
    for r in regimes:
        xj = _segment(r, lam, x_star, 0.0, p0.N - s)
        e, v = _seg_ev(r, xj)
        branches.append(xj)
        Ej.append(e)
        Vj.append(v)
    P, Ej, Vj = np.asarray(probs), np.asarray(Ej), np.asarray(Vj)
    E = E0 + P @ Ej
    V = V0 + P @ Vj + 0.5 * np.sum(np.outer(P, P) * (Ej[:, None] - Ej[None, :]) ** 2)
    return {"x0": x0, "branches": branches, "E": float(E), "V": float(V), "U": float(E + lam * V)}


def optimal_shift(p0: Params, regimes: list[Params], probs: list[float], lam: float, s: int) -> dict:
    res = minimize_scalar(lambda z: compound(p0, regimes, probs, lam, s, z)["U"],
                          bounds=(0.0, p0.X), method="bounded", options={"xatol": 1e-3})
    out = compound(p0, regimes, probs, lam, s, float(res.x))
    out["x_star"] = float(res.x)
    out["no_event"] = trajectory(p0, lam)
    return out
