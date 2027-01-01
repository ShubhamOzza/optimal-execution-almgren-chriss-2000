"""Write reports/card.json, the portfolio card, from results.json.

The thumbnail draws the real-data frontier (mean shortfall against unexpected risk, forecast and realised) from the
stored results, so the card carries no typed number.

    python tools/make_card.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from render import load_context, render_text  # noqa: E402

DESC = ("Reproduced every number in Almgren and Chriss's optimal execution paper, including Table 2, which needs a dynamic "
        "programme rather than the paper's own shortcut (largest gap ${{results.table2.worst_abs:.2f}}). Then ran the model with its "
        "own calibration rule on {{results.real.n_windows:,}} real liquidations of {{results.real.n_stocks}} Dow stocks: its risk forecast "
        "held, the 95% liquidity-adjusted VaR was exceeded in {{results.real.pooled.m1.var95_exceed:.1%}} of windows, and 10-minute serial "
        "correlation was worth almost nothing. {{results.n_pass}} of {{results.n_claims}} pre-registered claims hold.")


def thumb(ctx: dict) -> str:
    P = ctx["results"]["real"]["pooled"]
    ms = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))["real"]["lambda_multipliers"]
    tags = [f"m{m:g}" for m in ms]
    real = [(P[t]["resid_sd_bp"], P[t]["mean_bp"]) for t in tags]
    pred = [(P[t]["pred_sd_bp"], P[t]["pred_mean_bp"]) for t in tags]
    xs = [p[0] for p in real + pred]
    ys = [p[1] for p in real + pred]
    x0, x1, y0, y1 = min(xs), max(xs), min(ys), max(ys)
    X = lambda v: 40 + (v - x0) / (x1 - x0) * 250  # noqa: E731
    Y = lambda v: 138 - (v - y0) / (y1 - y0) * 100  # noqa: E731
    path = lambda pts: " ".join(f"{X(a):.1f},{Y(b):.1f}" for a, b in pts)  # noqa: E731
    parts = ['<svg viewBox="0 0 320 160" preserveAspectRatio="none">',
             '<text x="160" y="16" font-family="IBM Plex Mono,monospace" font-size="8.5" fill="rgba(20,30,20,.45)" '
             'text-anchor="middle">COST AGAINST RISK, REAL DOW STOCKS</text>',
             f'<polyline points="{path(pred)}" fill="none" stroke="#9c9c9c" stroke-width="2" stroke-dasharray="4 3"/>',
             f'<polyline points="{path(real)}" fill="none" stroke="#257de0" stroke-width="2.5"/>']
    for a, b in real:
        parts.append(f'<circle cx="{X(a):.1f}" cy="{Y(b):.1f}" r="3.2" fill="#257de0"/>')
    parts.append('<text x="290" y="152" font-family="IBM Plex Mono,monospace" font-size="7" fill="rgba(20,30,20,.6)" '
                 'text-anchor="end">risk</text>')
    parts.append('<text x="40" y="30" font-family="IBM Plex Mono,monospace" font-size="7" fill="rgba(20,30,20,.6)">cost</text>')
    parts.append('<text x="290" y="30" font-family="IBM Plex Mono,monospace" font-size="7" fill="#257de0" '
                 'text-anchor="end">realised</text>')
    parts.append('<text x="290" y="40" font-family="IBM Plex Mono,monospace" font-size="7" fill="#7a7a7a" '
                 'text-anchor="end">forecast</text>')
    parts.append("</svg>")
    return "".join(parts)


if __name__ == "__main__":
    ctx = load_context(ROOT)
    card = {"tag": "Replication",
            "title": "How Fast Should You Sell a Large Block? Replicating Almgren and Chriss (2000)",
            "desc": render_text(DESC, ctx),
            "stack": ["Python", "NumPy", "dynamic programming", "Alpaca market data"],
            "page": "projects/optimal-execution-almgren-chriss-2000.html",
            "thumb": thumb(ctx)}
    out = ROOT / "reports" / "card.json"
    out.write_text(json.dumps(card, indent=1, ensure_ascii=False), encoding="utf-8")
    print(out.relative_to(ROOT))
