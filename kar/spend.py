"""Lane K Modal spend from `modal billing report` (apps arc-kar-lane-k, arc-lane-k-bench). Budget $100.

    python3 kar/spend.py [--for 'this month']
"""
import json
import os
import subprocess
import sys
from collections import defaultdict

APPS = ("arc-kar-lane-k", "arc-lane-k-bench")
MODAL = os.environ.get("ARC_MODAL") or __import__("shutil").which("modal") or "modal"


def report(period="this month"):
    out = subprocess.run([MODAL, "billing", "report", "--for", period, "--show-resources", "--json"],
                         capture_output=True, text=True, timeout=300).stdout
    by_app, total = defaultdict(float), 0.0
    for r in json.loads(out):
        if (r.get("description") or "") in APPS:
            cost = float(r.get("cost") or 0)
            by_app[(r["description"], r.get("resource"))] += cost
            total += cost
    return {"period": period, "lane_k_usd": round(total, 2),
            "by_app_resource": {f"{a}/{res}": round(v, 2) for (a, res), v in by_app.items()}}


if __name__ == "__main__":
    period = sys.argv[sys.argv.index("--for") + 1] if "--for" in sys.argv else "this month"
    print(json.dumps(report(period), indent=1))
