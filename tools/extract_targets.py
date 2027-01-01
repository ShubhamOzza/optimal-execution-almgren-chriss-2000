"""Write paper/targets.json from the paper's text (paper/optliq.txt, extracted from the PDF, not committed).

Every target is read from the text by pattern, with its page, so no paper number is typed into the repository.

    python tools/extract_targets.py
"""
from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
T = (ROOT / "paper" / "optliq.txt").read_text(encoding="utf-8")
PAGE_MARK = "=====PAGE====="


def page_of(pos: int) -> int:
    return T.count(PAGE_MARK, 0, pos) + 1


def num(s: str) -> float:
    """'2.5 × 10−6' -> 2.5e-6, '10−6' -> 1e-6, '1,286' -> 1286, '−2' -> -2."""
    s = s.replace("\u2212", "-").replace(",", "").replace(" ", "")
    m = re.fullmatch(r"(-?[\d.]+)?(?:[×x]?10(-?\d+))?", s)
    if not m or (m.group(1) is None and m.group(2) is None):
        raise ValueError(s)
    mant = float(m.group(1)) if m.group(1) and m.group(2) is None else float(m.group(1) or 1)
    v = mant * (10 ** int(m.group(2))) if m.group(2) else mant
    return float(f"{v:.12g}")


def find(pattern: str, flags: int = 0) -> tuple[re.Match, int]:
    m = re.search(pattern, T, flags)
    assert m, pattern
    return m, page_of(m.start())


SCI = r"(−?[\d.]+\s*×\s*10−?\d+|10−?\d+|−?[\d.]+)"


def main() -> None:
    out: dict = {"source": "Almgren and Chriss, 'Optimal Execution of Portfolio Transactions', December 2000 version; "
                           "pages are the PDF's page numbers, which equal the printed ones"}

    # Table 1 (p.25): the test case
    t1 = {}
    rows = {
        "S0": r"Initial stock price: S0 = ([\d.]+) \$/share",
        "X_exp": r"Initial holdings: X = 10(\d+) share",
        "T": r"Liquidation time: T = (\d+) days",
        "N": r"Number of time periods: N = (\d+)",
        "sigma": r"annual volatility: σ = ([\d.]+)",
        "alpha": r"annual growth: α = ([\d.]+)",
        "epsilon": r"Bid-ask spread = 1/8: ϵ = ([\d.]+)",
        "gamma": r"γ = " + SCI + r" \$/share2",
        "eta": r"Impact at 1% of market: η = " + SCI,
        "static_holdings": r"Static holdings ([\d,]+) shares",
        "lambda_u": r"λu = (10−?\d+)/\$",
        "lambda_v": r"VaR conﬁdence p = 95%: λv = ([\d.]+)",
    }
    page = None
    for k, pat in rows.items():
        m, page = find(pat)
        t1[k] = num(m.group(1))
    t1["X"] = 10 ** int(t1.pop("X_exp"))
    m, _ = find(r"(\d+)% annual volatility: σ")
    t1["annual_vol"] = float(m.group(1)) / 100
    m, _ = find(r"(\d+)% annual growth")
    t1["annual_growth"] = float(m.group(1)) / 100
    m, _ = find(r"trading year of (\d+) days")
    t1["days_per_year"] = int(m.group(1))
    m, _ = find(r"median daily trading\s+volume of (\d+) million shares")
    t1["adv"] = int(m.group(1)) * 1_000_000
    m, _ = find(r"a bid-ask spread of (\d+)/(\d+)")
    t1["spread"] = int(m.group(1)) / int(m.group(2))
    m, _ = find(r"price eﬀects\s+become signiﬁcant when we sell (\d+)% of the daily volume")
    t1["perm_participation"] = int(m.group(1)) / 100
    m, _ = find(r"for each one percent\s+of the daily volume")
    t1["temp_participation"] = 0.01
    t1["page"] = page
    out["table1"] = t1

    # Section 3.4 (p.24): derived quantities the text states
    m, p = find(r"κ ≈ ([\d.]+)/day, so κT ≈ (\d+)")
    out["kappa"] = {"kappa": float(m.group(1)), "kappaT": float(m.group(2)), "page": p}
    m, p = find(r"standard deviation of σ\s*√\s*T =\s*([\d.]+) \$/share")
    m2, _ = find(r"V =\$([\d.]+)M\. As expected, this is precisely twice")
    out["hold_risk"] = {"sigma_sqrtT": float(m.group(1)), "sqrtV_hold_musd": float(m2.group(1)),
                        "ratio_to_linear": 2.0, "page": p}

    # Section 4.1 (p.26): static holding x-bar as the text states it
    m, p = find(r"imately ¯x = ([\d,\s]+) shares, or ([\d.]+)% of our initial portfolio")
    out["xbar_text"] = {"shares": float(m.group(1).replace(",", "").replace(" ", "")),
                        "pct_of_X": float(m.group(2)), "page": p}

    # Figures 1-2 (p.16-18): lambdas of the three trajectories
    m, p = find(r"\(A\) λ = " + SCI + r", \(B\) λ = (\d), \(C\) λ = " + SCI + r"\.")
    out["fig2_lambdas"] = {"A": num(m.group(1)), "B": float(m.group(2)), "C": num(m.group(3)), "page": p}
    m, p = find(r"tangent line indicates the optimal solution for risk parameter\s+λ = " + SCI)
    out["fig1_tangent_lambda"] = {"lambda": num(m.group(1)), "page": p}

    # Table 2 (p.31): gain from serial correlation, $ per day
    m, p = find(r"1% 2% 5% 10%\s+ρ η = ([\d. ]+)×10−6\s+(-0\.\d [\d, ]+)\s+(-0\.\d [\d, ]+)\s+(-0\.\d [\d, ]+)")
    etas = [float(f"{float(v) * 1e-6:.12g}") for v in m.group(1).split()]
    rows2 = []
    for g in (2, 3, 4):
        parts = re.findall(r"-?[\d.]+(?:,\d{3})?", m.group(g))
        rows2.append({"rho": float(parts[0]), "gain": [float(v.replace(",", "")) for v in parts[1:]]})
    m2, _ = find(r"\(τ = ([\d.]+) day\)")
    m3, _ = find(r"dollars per day \((\d+) periods\)")
    m4, _ = find(r"correlation in successive price motions is ρ = (\d+\.\d+), (\d+\.\d+),\s+or (\d+\.\d+)")
    out["table2"] = {"participation": [0.01, 0.02, 0.05, 0.10], "eta": etas, "rows": rows2,
                     "tau_text": float(m2.group(1)), "periods_per_day": int(m3.group(1)),
                     "rho_text": [float(m4.group(i)) for i in (1, 2, 3)], "page": p}

    # Figure 4 (p.34): parameter shift
    m, p = find(r"initial volatility is (\d+)% annually\. After close of\s+trading on the (\w+) day")
    m2, _ = find(r"decrease to (\d+)% \(case 1\) or to increase to (\d+)% \(case 2\)")
    out["fig4"] = {"vol0": int(m.group(1)) / 100, "event_day_word": m.group(2),
                   "vol_case1": int(m2.group(1)) / 100, "vol_case2": int(m2.group(2)) / 100,
                   "probabilities": None, "page": p}

    # Appendix A.4 (p.39-41): two securities
    m, p = find(r"Share price\s+\( \$(\d+)\s+\$(\d+)\s+\)\s+Daily volume\s+\( (\d+)\s+(\d+)\s+\)\s+million\s+"
                r"Annual variance\s+\((\d+)% (\d+)%\s+(\d+)% (\d+)%\s+\)")
    g = [int(v) for v in m.groups()]
    m2, _ = find(r"Our initial holdings are (\d+) million shares in each security")
    m3, _ = find(r"\(B\) the na¨ıve strategy with λ = 0, \(C\) λ = " + SCI + r"\.")
    out["table3"] = {"price": g[0:2], "adv": [g[2] * 1_000_000, g[3] * 1_000_000],
                     "annual_variance_matrix_pct": [[g[4], g[5]], [g[6], g[7]]],
                     "holdings": int(m2.group(1)) * 1_000_000, "lambda_C": num(m3.group(1)), "page": p}

    # Post hoc (added after the first run, HISTORY entry 2): the axis ticks of Figures 1 and 5, to see which position
    # size Figure 5 was drawn for. The PDF text prints the x ticks, "x 10 / 12", the y ticks, "x 10 / 6".
    axes = {}
    for fig in ("Figure 1", "Figure 5"):
        j = T.index(fig + ": ")
        blk = T[T.rfind(PAGE_MARK, 0, j):j]
        m = re.search(r"((?:[\d.]+ )+[\d.]+)\nx 10\n12\n((?:[\d.]+\n)+)x 10\n6\nExpected loss", blk)
        assert m, fig
        axes[fig.replace(" ", "").lower()] = {"V_max": float(m.group(1).split()[-1]) * 1e12,
                                              "E_max": float(m.group(2).split()[-1]) * 1e6, "page": page_of(j)}
    out["post_hoc_figure_axes"] = axes

    (ROOT / "paper" / "targets.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(out, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
