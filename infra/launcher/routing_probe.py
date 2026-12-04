"""Routing probe (lane P, 2026-12-02): do MoE routing flips explain Resin's 92% short-chat top-1 against vLLM?

Scores the investigation's oracle (runs/lanep-fid) with Resin twice more, routing changed before graph capture:
  bf16_topk  same BF16 router logits, torch.topk instead of the fused top-4 kernel (different tie-breaking)
  fp32       FP32 router logits + torch.topk
Then compare each against the default Resin rows and against vLLM (arc.fidelity_report / fidelity.practical).
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from arc.lease_low import run_yielding  # noqa: E402
from arc.remote_end import record_of  # noqa: E402
from arc.spec import app_job, app_name  # noqa: E402

RID = "lanep-fid"
SPEC = {"model": "openai/gpt-oss-20b", "hardware": {"gpu": "H200", "count": 1}, "budget_usd": 20,
        "fidelity": {"accuracy_eval": "gsm8k", "accuracy_n": 100}}
d = ROOT / "runs" / RID / "jobs"
for mode in ("bf16_topk", "fp32"):
    tag = f"probe-{mode}"
    (d / f"{tag}.params.json").write_text(json.dumps({
        "spec": SPEC, "timeout_s": 1500, "oracle_file": "runs/lanep-fid/artifacts/reference/oracle.json", "conc": [],
        "profile": False, "diagnostic": False, "skip_accuracy": True, "job_suffix": tag,
        "engine_env": {"ARC_ROUTER_MODE": mode}}))
    rc = run_yielding([sys.executable, "-m", "infra.launcher.job", "resin", "--run", RID, "--params",
                       str(d / f"{tag}.params.json"), "--out", str(d / f"{tag}.result.json")], 1, f"run-{RID}-{tag}",
                      app=app_name(RID, app_job("resin", {"job_suffix": tag})), record=record_of(d / f"{tag}.result.json"), cwd=str(ROOT), on_wait=lambda st: print("[probe] waiting", st, flush=True))
    res = json.loads((d / f"{tag}.result.json").read_text())
    print(f"[probe] {mode} rc={rc} error={res.get('error')} practical={json.dumps((res.get('fidelity') or {}).get('practical'))[:400]}", flush=True)
