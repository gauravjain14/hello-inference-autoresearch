"""Fidelity investigation (lane P, 2026-12-02): where does gpt-oss-20b's KL k3 against vLLM come from?

1. reference job with the A/B pass (vLLM twice on the same sequences; GSM8K skipped) -> runs/lanep-fid/artifacts/reference
2. resin job, fidelity only (no accuracy, no load), saving Resin's per-row scores    -> runs/lanep-fid/artifacts/resin
Both under arc.lease_low (launcher priority: lanes first). Then arc/fidelity_report.py reads the three sets per position.

    /home/gaurav/anaconda3/bin/python -m infra.launcher.investigate_fidelity
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from arc.lease_low import run_yielding  # noqa: E402
from arc.remote_end import record_of  # noqa: E402
from arc.spec import app_name  # noqa: E402

RID = "lanep-fid"
SPEC = {"model": "openai/gpt-oss-20b", "hardware": {"gpu": "H200", "count": 1}, "budget_usd": 20,
        "fidelity": {"accuracy_eval": "gsm8k", "accuracy_n": 100}}
d = ROOT / "runs" / RID / "jobs"
d.mkdir(parents=True, exist_ok=True)


def run(job: str, params: dict, tag: str) -> dict:
    (d / f"{tag}.params.json").write_text(json.dumps({"spec": SPEC, "timeout_s": 1800, **params}))
    rc = run_yielding([sys.executable, "-m", "infra.launcher.job", job, "--run", RID, "--params",
                       str(d / f"{tag}.params.json"), "--out", str(d / f"{tag}.result.json")], 1, f"run-{RID}-{tag}",
                      app=app_name(RID, job), record=record_of(d / f"{tag}.result.json"), cwd=str(ROOT), on_wait=lambda st: print("[fid] waiting", st, flush=True))
    res = json.loads((d / f"{tag}.result.json").read_text())
    print(f"[fid] {tag} rc={rc} error={res.get('error')}", flush=True)
    return res


ref = run("reference", {"ab": True, "skip_gsm": True}, "reference")
print("[fid] ab_band", json.dumps(ref.get("ab_band"), indent=1)[:3000], flush=True)
if ref.get("oracle_file"):
    res = run("resin", {"oracle_file": ref["oracle_file"], "conc": [], "profile": False, "diagnostic": False,
                        "skip_accuracy": True}, "resin")
    print("[fid] resin fidelity", json.dumps(res.get("fidelity"), indent=1)[:3000], flush=True)
