"""GPU job: the Qwen4 fused norm and MoE epilogue checks (reference parity, captured-graph replay against eager,
timing) on one H200. Runs each bench as its own process and writes results/{norms,moe}.json plus results/summary.json
with every bench's exit code and output tail."""
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TESTS = ROOT / "engine/resin/models/cuda/tests"
OUT = Path(__file__).resolve().parent / "results"
OUT.mkdir(exist_ok=True)


def main():
    summary = {}
    for name in ("norms", "moe"):
        p = subprocess.run(
            [sys.executable, str(TESTS / f"bench_qwen4_{name}.py"), "--out", str(OUT / f"{name}.json")],
            capture_output=True, text=True, timeout=1200,
        )
        summary[name] = {"rc": p.returncode, "tail": (p.stdout + p.stderr).strip().splitlines()[-20:]}
        (OUT / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))
    return 0 if all(s["rc"] == 0 for s in summary.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
