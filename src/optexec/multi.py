"""Appendix A: several securities with diagonal impact and a full covariance matrix."""
from __future__ import annotations

import numpy as np


def build(prices, advs, vols, corr, spread, days_per_year, temp_part, perm_part, X, T, N) -> dict:
    S = np.asarray(prices, float)
    sig = np.asarray(vols, float) / np.sqrt(days_per_year) * S        # $/share per sqrt(day)
    C = np.outer(sig, sig) * np.asarray(corr, float)
    adv = np.asarray(advs, float)
    return {"X": np.asarray(X, float), "T": T, "N": N, "tau": T / N, "C": C,
            "eps": np.full(len(S), spread / 2), "eta": spread / (temp_part * adv),
            "gamma": spread / (perm_part * adv)}


def ev(m: dict, x: np.ndarray) -> tuple[float, float]:
    """Equations (29)-(30) from the primitive terms; x has shape (N + 1, m)."""
    n = x[:-1] - x[1:]
    tau = m["tau"]
    E = (np.sum(m["eps"] * np.abs(n)) + np.sum(m["gamma"] * x[1:] * n)
         + np.sum(m["eta"] * n ** 2) / tau)
    V = tau * np.einsum("ki,ij,kj->", x[1:], m["C"], x[1:])
    return float(E), float(V)


def qp_direct(m: dict, lam: float) -> np.ndarray:
    """Minimise E + lam V over the interior holdings by reading off the exact quadratic, as in model.qp_direct.

    The spread term is dropped, as Appendix A.3 suggests when a component can change sign.
    """
    m = {**m, "eps": np.zeros_like(m["eps"])}
    k, nsec = m["N"] - 1, len(m["X"])
    dim = k * nsec

    def U(y):
        x = np.vstack([m["X"], (y.reshape(k, nsec) * m["X"]), np.zeros(nsec)])
        E, V = ev(m, x)
        return E + lam * V

    e = np.eye(dim)
    u0 = U(np.zeros(dim))
    up = np.array([U(e[i]) for i in range(dim)])
    um = np.array([U(-e[i]) for i in range(dim)])
    g = (up - um) / 2
    H = np.diag(up + um - 2 * u0)
    for i in range(dim):
        for j in range(i + 1, dim):
            H[i, j] = H[j, i] = U(e[i] + e[j]) - up[i] - up[j] + u0
    y = np.linalg.solve(H, -g)
    return np.vstack([m["X"], y.reshape(k, nsec) * m["X"], np.zeros(nsec)])


def closed_form(m: dict, lam: float) -> np.ndarray:
    """Appendix A.3, the diagonal model: rotate by H~^(1/2) and the eigenvectors of lam A, then sinh in each mode."""
    tau, T, N = m["tau"], m["T"], m["N"]
    Ht = m["eta"] - 0.5 * tau * m["gamma"]
    Hs = np.sqrt(Ht)
    A = m["C"] / np.outer(Hs, Hs)
    w, U = np.linalg.eigh(lam * A)
    kap = np.arccosh(1 + 0.5 * w * tau ** 2) / tau
    z0 = U.T @ (Hs * m["X"])
    t = np.arange(N + 1) * tau
    z = z0[None, :] * np.sinh(kap[None, :] * (T - t[:, None])) / np.sinh(kap[None, :] * T)
    return (z @ U.T) / Hs[None, :]
