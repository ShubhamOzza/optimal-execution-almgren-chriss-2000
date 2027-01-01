"""Section 4.2: the value of trading on serial correlation, by dynamic programming.

The base schedule sells at a steady rate. A trader who sees last period's shock xi_{k-1} can hold a deviation d_k from
the base holdings over period k. With permanent impact off (footnote 18) and no risk penalty, period k pays

    reward_k = c * d_k * xi_k - q * (d_k - d_{k-1})^2,   c = sigma sqrt(tau),  q = eta / tau,

and the shocks follow xi_k = rho xi_{k-1} + sqrt(1 - rho^2) z_k. The Bellman equation is quadratic in the state
(d, s = xi_{k-1}), so the value function is h(d, s) = -a d^2 + b d s + e s^2 and the policy is linear,
d_k = k1 d_{k-1} + k2 s. Iterating the Riccati map for (a, b) gives a = 0 (holding a deviation costs nothing without
a risk penalty), k1 = 1 and k2 = c rho / (2 q (1 - rho)): the trader moves the deviation by a multiple of each shock.
"""
from __future__ import annotations

import numpy as np


def riccati(rho: float, sigma: float, eta: float, tau: float, iters: int = 100_000) -> dict:
    c, q = sigma * np.sqrt(tau), eta / tau
    a = b = 0.0
    for _ in range(iters):
        D = 2 * q + 2 * a
        k1, k2 = 2 * q / D, (c * rho + b * rho) / D
        na = q * (k1 - 1) ** 2 + a * k1 ** 2
        nb = c * rho * k1 - 2 * q * (k1 - 1) * k2 - 2 * a * k1 * k2 + b * rho * k1
        done = abs(na - a) <= 1e-14 * max(1.0, a) and abs(nb - b) <= 1e-14 * max(1.0, abs(b))
        a, b = na, nb
        if done:
            break
    D = 2 * q + 2 * a
    return {"a": a, "b": b, "k1": 2 * q / D, "k2": (c * rho + b * rho) / D, "c": c, "q": q}


def gain_per_period(rho: float, sigma: float, eta: float, tau: float) -> float:
    """Long-run average gain of the optimal policy.

    With d_k = d_{k-1} + k2 xi_{k-1}, E[xi_k d_k] = k2 (rho + rho^2 + ...) = k2 rho / (1 - rho), and the cost per
    period is q k2^2, which gives c^2 rho^2 / (4 q (1 - rho)^2) = rho^2 sigma^2 tau^2 / (4 eta (1 - rho)^2).
    """
    r = riccati(rho, sigma, eta, tau)
    assert abs(r["k1"] - 1) < 1e-9
    return r["c"] * r["k2"] * rho / (1 - rho) - r["q"] * r["k2"] ** 2


def heuristic_per_period(rho: float, sigma: float, eta: float, tau: float) -> float:
    """Equation (28), the paper's one-shift estimate."""
    return rho ** 2 * sigma ** 2 * tau ** 2 / (4 * eta)


def finite_day(rho: float, sigma: float, eta: float, tau: float, periods: int) -> dict:
    """Same problem over one day of `periods` periods, starting from d_0 = 0 and trading back to zero after the close.

    Backward recursion on h_k(d, s) = -a d^2 + b d s + e s^2 + f from h_N(d, s) = -q d^2 (the closing trade).
    Returns the policy (k1, k2) for each period and the expected gain over the day, E_s h_0(0, s), in $ per day.
    """
    c, q = sigma * np.sqrt(tau), eta / tau
    a, b, e, f = q, 0.0, 0.0, 0.0
    policy = []
    for _ in range(periods):
        D = 2 * q + 2 * a
        k1, k2 = 2 * q / D, (c * rho + b * rho) / D
        na = q * (k1 - 1) ** 2 + a * k1 ** 2
        nb = c * rho * k1 - 2 * q * (k1 - 1) * k2 - 2 * a * k1 * k2 + b * rho * k1
        ne = c * rho * k2 - q * k2 ** 2 - a * k2 ** 2 + b * rho * k2 + e * rho ** 2
        nf = f + e * (1 - rho ** 2)
        a, b, e, f = na, nb, ne, nf
        policy.append((k1, k2))
    return {"policy": policy[::-1], "gain": e + f, "c": c, "q": q}


def simulate_day(rho: float, sigma: float, eta: float, tau: float, periods: int, days: int, seed: int) -> float:
    """Monte Carlo of the finite-day policy over many independent days, as a check of finite_day's value."""
    fd = finite_day(rho, sigma, eta, tau, periods)
    rng = np.random.default_rng(seed)
    s = rng.standard_normal(days)                      # xi_0, stationary
    d = np.zeros(days)
    total = np.zeros(days)
    for k1, k2 in fd["policy"]:
        dn = k1 * d + k2 * s
        xi = rho * s + np.sqrt(1 - rho ** 2) * rng.standard_normal(days)
        total += fd["c"] * dn * xi - fd["q"] * (dn - d) ** 2
        d, s = dn, xi
    total -= fd["q"] * d ** 2                          # close the deviation
    return float(total.mean())
