"""Lane A Modal spend today (and since 2026-12-01), from `modal billing report`, filtered to lane A apps.

  python -m infra.h200.spend
"""
import json
import subprocess
from collections import defaultdict

LANE_A_APPS = ("arc-resin-h200", "arc-inspect-ckpt", "arc-fetch-ckpt-text", "arc-vllm-fidelity")
MODAL = "/home/gaurav/anaconda3/bin/modal"


def report(period: str = "today") -> dict:
    out = subprocess.run([MODAL, "billing", "report", "--for", period, "--show-resources", "--json"],
                         capture_output=True, text=True, timeout=300).stdout
    rows = json.loads(out)
    by_app, by_resource, total = defaultdict(float), defaultdict(float), 0.0
    for r in rows:
        name = r.get("description") or ""
        if name not in LANE_A_APPS:
            continue
        cost = float(r.get("cost") or 0)
        by_app[name] += cost
        by_resource[r.get("resource")] += cost
        total += cost
    return {"period": period, "lane_a_usd": round(total, 2), "by_app": {k: round(v, 2) for k, v in by_app.items()},
            "by_resource": {k: round(v, 2) for k, v in by_resource.items()}}


if __name__ == "__main__":
    print(json.dumps(report("today"), indent=1))
