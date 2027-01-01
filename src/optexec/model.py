"""The single-security model of Sections 1-3: parameters, the optimal schedule, its cost and risk, and the frontier."""
from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np


@dataclass(frozen=True)
class Params:
    X: float          # shares to sell
    T: float          # days
    N: int            # trading periods
    sigma: float      # $/share per sqrt(day), arithmetic
    eps: float        # $/share, fixed cost (half spread)
    eta: float        # ($/share)/(share/day), temporary impact
    gamma: float      # ($/share)/share, permanent impact
    alpha: float = 0.0  # $/share per day, drift

    @property
    def tau(self) -> float:
        return self.T / self.N

    @property
    def eta_tilde(self) -> float:
        return self.eta - 0.5 * self.gamma * self.tau

    def with_(self, **kw) -> "Params":
        return replace(self, **kw)


def paper_rule(S0: float, annual_vol: float, days_per_year: float, spread: float, adv: float,
               temp_part: float, perm_part: float, annual_growth: float = 0.0) -> dict:
    """Section 3.4's calibration rule: impact of one spread at temp_part (temporary) or perm_part (permanent) of ADV."""
    return {
        "sigma": annual_vol / np.sqrt(days_per_year) * S0,
        "alpha": annual_growth / days_per_year * S0,
        "eps": spread / 2,
        "eta": spread / (temp_part * adv),
        "gamma": spread / (perm_part * adv),
    }


def kappa(p: Params, lam: float) -> tuple[float, str]:
    """Discrete rate from 2/tau^2 (cosh(kappa tau) - 1) = lam sigma^2 / eta_tilde. Returns (rate, 'sinh'|'line'|'sin')."""
    kt2 = lam * p.sigma ** 2 / p.eta_tilde
    if kt2 == 0:
        return 0.0, "line"
    arg = 1 + 0.5 * kt2 * p.tau ** 2
    if kt2 > 0:
        return float(np.arccosh(arg)) / p.tau, "sinh"
    return float(np.arccos(arg)) / p.tau, "sin"       # risk lover: the exponentials become sines


def trajectory(p: Params, lam: float) -> np.ndarray:
    """Holdings x_0..x_N of the optimal schedule, equation (17), extended to lam = 0 (the line) and lam < 0 (sines)."""
    t = np.arange(p.N + 1) * p.tau
    k, kind = kappa(p, lam)
    if kind == "line":
        return p.X * (1 - t / p.T)
    f = np.sinh if kind == "sinh" else np.sin
    return p.X * f(k * (p.T - t)) / f(k * p.T)


def trades(x: np.ndarray) -> np.ndarray:
    return x[:-1] - x[1:]


def cost_terms(p: Params, x: np.ndarray) -> dict:
    """Expected shortfall (4)/(24) and variance (5) by direct sums over the schedule, from the primitive terms."""
    n = trades(x)
    xk = x[1:]
    perm = p.gamma * np.sum(xk * n)                    # sum tau x_k g(n_k / tau) with g(v) = gamma v
    temp = p.eps * np.sum(np.abs(n)) + p.eta / p.tau * np.sum(n ** 2)
    drift = -p.alpha * p.tau * np.sum(xk)
    return {"E": perm + temp + drift, "V": p.sigma ** 2 * p.tau * np.sum(xk ** 2),
            "perm": perm, "temp": temp, "drift": drift}


def ev(p: Params, x: np.ndarray) -> tuple[float, float]:
    c = cost_terms(p, x)
    return float(c["E"]), float(c["V"])


def ev_closed(p: Params, lam: float) -> tuple[float, float]:
    """Equation (20): mean and variance of the optimal schedule for lam > 0."""
    k, kind = kappa(p, lam)
    assert kind == "sinh"
    T, tau, X = p.T, p.tau, p.X
    E = (0.5 * p.gamma * X ** 2 + p.eps * X
         + p.eta_tilde * X ** 2 * np.tanh(0.5 * k * tau) * (tau * np.sinh(2 * k * T) + 2 * T * np.sinh(k * tau))
         / (2 * tau ** 2 * np.sinh(k * T) ** 2))
    V = (0.5 * p.sigma ** 2 * X ** 2 * (tau * np.sinh(k * T) * np.cosh(k * (T - tau)) - T * np.sinh(k * tau))
         / (np.sinh(k * T) ** 2 * np.sinh(k * tau)))
    return float(E), float(V)


def qp_direct(p: Params, lam: float) -> np.ndarray:
    """Minimise E + lam V over x_1..x_{N-1} without the paper's algebra.

    The objective built from the primitive cost terms is exactly quadratic, so its gradient and Hessian are read off
    by evaluating it on the unit vectors and their pairwise sums (in units of X), and the stationary point is solved.
    The fixed cost eps * sum |n_k| is left out: it equals eps * X for any schedule that only sells, and its kink would
    break the quadratic read-off at the probe points.
    """
    m = p.N - 1
    q = p.with_(eps=0.0)

    def U(y: np.ndarray) -> float:
        x = np.concatenate([[p.X], y * p.X, [0.0]])
        E, V = ev(q, x)
        return E + lam * V

    e = np.eye(m)
    u0 = U(np.zeros(m))
    u1 = np.array([U(e[i]) for i in range(m)])
    um = np.array([U(-e[i]) for i in range(m)])
    g = (u1 - um) / 2
    H = np.zeros((m, m))
    for i in range(m):
        H[i, i] = u1[i] + um[i] - 2 * u0
        for j in range(i + 1, m):
            H[i, j] = H[j, i] = U(e[i] + e[j]) - u1[i] - u1[j] + u0
    y = np.linalg.solve(H, -g)
    return np.concatenate([[p.X], y * p.X, [0.0]])


def reoptimised(p: Params, lam: float, k: int) -> np.ndarray:
    """Section 3.1: the optimal schedule recomputed at t_k from holdings x_k over the remaining time."""
    x = trajectory(p, lam)
    q = p.with_(X=float(x[k]), T=p.T - k * p.tau, N=p.N - k)
    return trajectory(q, lam)


def frontier(p: Params, lams: np.ndarray) -> np.ndarray:
    """(lam, E, V) along the efficient frontier."""
    return np.array([(lam, *ev(p, trajectory(p, lam))) for lam in lams])


def envelope_slope(p: Params, lam: float, rel_step: float = 1e-4) -> float:
    """dE/dV along the frontier at lam, by central differences in lam."""
    h = max(abs(lam), 1e-9) * rel_step
    E1, V1 = ev(p, trajectory(p, lam - h))
    E2, V2 = ev(p, trajectory(p, lam + h))
    return (E2 - E1) / (V2 - V1)


def xbar(p: Params, lam: float) -> float:
    """Equation (25): the static holding a drift of alpha justifies."""
    return p.alpha / (2 * lam * p.sigma ** 2)


def drift_gain_bound(p: Params, lam: float) -> float:
    """Section 4.1: alpha * xbar * T * (1 - tau/T * tanh(kappa T/2) / tanh(kappa tau/2)), the most a known drift can add."""
    k, _ = kappa(p, lam)
    xb = xbar(p, lam)
    return p.alpha * xb * p.T * (1 - p.tau / p.T * np.tanh(0.5 * k * p.T) / np.tanh(0.5 * k * p.tau))
