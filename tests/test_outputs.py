import json
import subprocess
import sys

from optexec.config import ROOT


def _r():
    return json.loads((ROOT / "reports" / "results.json").read_text(encoding="utf-8"))


def test_results_claims_consistent():
    r = _r()
    assert r["n_claims"] == len(r["claims"])
    assert r["n_pass"] == sum(v["pass"] for v in r["claims"].values())


def test_real_outputs_consistent():
    R = _r()["real"]
    assert R["n_stocks"] == len(R["per_stock"]) == len(R["serial"])
    assert R["n_windows"] > 10000
    for t, d in R["pooled"].items():
        assert d["mean_bp"] > 0


def test_documents_in_sync():
    for script in ("render.py", "make_notebook.py"):
        out = subprocess.run([sys.executable, str(ROOT / "tools" / script), "--check"], capture_output=True, text=True)
        assert out.returncode == 0, out.stdout + out.stderr
