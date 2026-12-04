"""Build arc/planner/fixtures/roofline_measured.json from the run records. Every value is read from its file; nothing is typed.

    python -m arc.planner.roofline_collect <checkout with runs/ and state/> [--write]

One row per record: the layout, phase, size, time in ms, how it was timed (mode), the commit that ran, and the file and place."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path


def collect(root: Path) -> dict:
    ledger = root / "runs" / "dsv41-h200" / "ledger" / "stack.jsonl"
    raw = ledger.read_bytes()
    lines = raw.decode().splitlines()
    rec = lambda n: json.loads(lines[n - 1])["rec"]  # noqa: E731
    out: list[dict] = []

    def add(layout: str, phase: str, size: int, ms: float, mode: str, commit: str, source: str) -> None:
        out.append({"layout": layout, "phase": phase, "size": size, "ms": round(ms, 4), "mode": mode, "commit": commit, "source": source})

    def bench(n: int, key: str, layout: str) -> None:
        r = rec(n)
        b = (r.get("phases") or {}).get(key, {}).get("bench") or r["bench"]
        b = b.get("0", b)
        s = f"runs/dsv41-h200/ledger/stack.jsonl line {n} {key}"
        add(layout, "decode", 1, b["decode1"]["step_ms_p50_tail"], "one request, step time p50 of the tail, layout bench", r["commit"], s + " decode1")
        add(layout, "prefill", 100000, b["one"][1]["wall_s"] * 1e3, "one 100,008-token prompt alone, warm engine, second run", r["commit"], s + " one[1]")

    bench(1, "adp4-lc", "ADP4 + EP4")
    bench(1, "cp4-lc", "CP4 + EP4, chunk 2,048")
    bench(4, "cp4-stack-1203-chunk8192", "CP4 + EP4, chunk 8,192")
    bench(5, "cp4", "CP4 + EP4, chunk 4,096")
    bench(6, "cp4", "CP4 + EP4, chunk 4,096")
    p, name = rec(14), "CP4 + EP4, chunk 4,096"
    add(name, "decode", 1, p["tetris_10_runs"]["step_ms_gpu"], "one user, HTTP streaming, real draft checks (tetris), GPU step time", p["commit"], "runs/dsv41-h200/ledger/stack.jsonl line 14 tetris_10_runs.step_ms_gpu")
    add(name, "prefill", 1000000, p["long_prompt"]["gpu_prefill_s"] * 1e3, f"one {p['long_prompt']['server_tokens']:,}-token prompt, GPU prefill time (first token {p['long_prompt']['first_token_s']} s)",
        p["commit"], "runs/dsv41-h200/ledger/stack.jsonl line 14 long_prompt.gpu_prefill_s")
    regimes = json.loads((root / "state" / "gpu_smoke" / "ds-proofb2-1203-072836.json").read_text())["result"]["step"]["regimes"]
    for x in regimes:
        if x["batch"] in (1, 16):
            add(name, "decode", x["batch"], x["wall_ms"], f"{x['batch']} request(s) decoding steadily in the product job, median step wall time", "69acc94", "state/gpu_smoke/ds-proofb2-1203-072836.json result.step.regimes (not in git)")
    # today's records (2026-12-04): profile B-1 (CP4 x EP4, frozen-1203, chunk 4,096; code 7236083,
    # docs/profile_phase.md:190)
    acc_f = root / "runs" / "profile-dsv41-h200x4-1203" / "analysis" / "comm_accounting_B-1-corrected.json"
    if acc_f.exists():
        acc = json.loads(acc_f.read_text())
        for sid in ("D1", "D2"):
            sc = acc[sid]["scenario"]
            add(name, "decode", sc["batch"], acc[sid]["step_ms_p50"],
                f"{sc['batch']} request(s) with drafts, {sc['prompt_tokens']:,}-token prompt, step time p50 over "
                f"{acc[sid]['steps']} steps, every rank (profile B-1, frozen-1203)", "7236083",
                f"runs/profile-dsv41-h200x4-1203/analysis/comm_accounting_B-1-corrected.json {sid}.step_ms_p50")
    # Not the official v0-c16 load's ITL (runs/deepseek-v4-1-flash-h200x4-1204-060603, p50 19.49 ms): an inter-token
    # latency with drafting off is not a step of the drafting engine the bound is for (the lead, 2026-12-04). At 16
    # users the step is ds-proofb2's (16 requests decoding steadily, median step wall time) above.
    return {"about": "Measured step and prompt times for the roofline table. One row per record; the table takes the lowest and lists all.",
            "ledger_sha256": hashlib.sha256(raw).hexdigest(), "rows": out}


if __name__ == "__main__":
    got = collect(Path(sys.argv[1]))
    dst = Path(__file__).parent / "fixtures" / "roofline_measured.json"
    if "--write" in sys.argv:
        dst.write_text(json.dumps(got, indent=1))
    print(len(got["rows"]), "rows; same as the fixture:", json.loads(dst.read_text()) == got)
