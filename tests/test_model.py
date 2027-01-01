import numpy as np

from optexec import model as M, multi, real, serial
from optexec.config import load_targets


def _p():
    t = load_targets()["table1"]
    return M.Params(X=t["X"], T=t["T"], N=int(t["N"]), sigma=t["sigma"], eps=t["epsilon"], eta=t["eta"], gamma=t["gamma"])


def test_closed_form_is_the_minimiser():
    p = _p()
    for lam in (2e-6, 1e-6, 0.0, -2e-7):
        assert np.abs(M.qp_direct(p, lam) - M.trajectory(p, lam)).max() < 1e-3


def test_closed_form_cost_and_variance():
    p = _p()
    e1, v1 = M.ev_closed(p, 1e-6)
    e2, v2 = M.ev(p, M.trajectory(p, 1e-6))
    assert abs(e1 / e2 - 1) < 1e-12 and abs(v1 / v2 - 1) < 1e-12


def test_extremes_match_equations_10_to_13():
    p = _p()
    E, V = M.ev(p, M.trajectory(p, 0.0))
    X, T, N = p.X, p.T, p.N
    assert np.isclose(E, 0.5 * p.gamma * X ** 2 + p.eps * X + (p.eta - 0.5 * p.gamma * p.tau) * X ** 2 / T)
    assert np.isclose(V, p.sigma ** 2 * X ** 2 * T / 3 * (1 - 1 / N) * (1 - 1 / (2 * N)))
    x = np.array([X] + [0.0] * N)
    E, V = M.ev(p, x)
    assert np.isclose(E, p.eps * X + p.eta * X ** 2 / p.tau) and V == 0


def test_time_consistency():
    p = _p()
    x = M.trajectory(p, 1e-6)
    for k in range(1, p.N):
        assert np.abs(M.reoptimised(p, 1e-6, k) - x[k:]).max() < 1e-6


def test_drift_bound_formula():
    p = _p().with_(alpha=0.02)
    k, _ = M.kappa(p, 1e-6)
    t = np.arange(p.N + 1) * p.tau
    br = 1 - (np.sinh(k * (p.T - t)) + np.sinh(k * t)) / np.sinh(k * p.T)
    direct = p.alpha * p.tau * np.sum(br[1:] * M.xbar(p, 1e-6))
    assert np.isclose(direct, M.drift_gain_bound(p, 1e-6))


def test_serial_dp_matches_simulation_and_long_day():
    sig, eta, tau = 0.95, 2.5e-6, 1 / 39
    for rho in (-0.3, 0.2):
        fd = serial.finite_day(rho, sig, eta, tau, 39)["gain"]
        mc = serial.simulate_day(rho, sig, eta, tau, 39, 400_000, 3)
        assert abs(mc / fd - 1) < 0.03
        long = serial.finite_day(rho, sig, eta, tau, 3900)["gain"] / 100
        assert abs(long / (39 * serial.gain_per_period(rho, sig, eta, tau)) - 1) < 0.01


def test_two_security_closed_form():
    C = np.array([[1, 0.2], [0.2, 1]])
    m = multi.build([50, 100], [5e6, 20e6], [0.3, 0.15], C, 0.125, 250, 0.01, 0.1, [1e6, 2e6], 5, 5)
    assert np.abs(multi.qp_direct(m, 1e-6) - multi.closed_form(m, 1e-6)).max() < 1e-3


def test_realised_equals_expected_on_a_flat_path():
    p = _p()
    closes = np.full(p.N, 50.0)
    for lam in (0.0, 1e-6):
        x = M.trajectory(p, lam)
        assert np.isclose(real.realised(p, x, closes), M.ev(p, x)[0])


def test_abdi_ranaldo_recovers_a_known_spread():
    rng = np.random.default_rng(0)
    n, m, s = 4000, 390, 0.002                        # days, minutes per day, relative spread
    hi, lo, cl = [], [], []
    logp = 0.0
    for _ in range(n):
        path = logp + np.cumsum(rng.normal(0, 0.01 / np.sqrt(m), m))
        side = rng.choice([-1, 1], m) * s / 2           # each trade at the bid or the ask
        obs = path + side
        hi.append(obs.max()); lo.append(obs.min()); cl.append(obs[-1])
        logp = path[-1]
    est = real.abdi_ranaldo(np.exp(hi), np.exp(lo), np.exp(cl))
    assert abs(est / s - 1) < 0.5
