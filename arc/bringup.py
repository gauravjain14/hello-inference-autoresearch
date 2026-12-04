"""Did the product bring a new model up by itself? The port lane's acceptance check, from a run's own records
(docs/port_lane_real_run.md). The dry-run test and the real run use the same check.

    /home/gaurav/anaconda3/bin/python -m arc.bringup <run id>      (exit 0: every criterion passed)

Criteria:
  port_gate       a port-lane gate verdict, signed, confirmed or neutral, its review clear to merge
  engine          the engine phase measured the merged port (no error)
  fidelity_band   KL k3 and top-1 per position class inside the reference's own A/B band (orchestrator.band_check)
  gsm8k_ci        the engine's GSM8K accuracy inside the reference's 95% confidence interval
  no_human_commit every change on the integration branch is a lane's or the orchestrator's, every merge the
                  orchestrator's integration of a lane branch of this run
  no_operator     the report's "Operator interventions" lists none after launch
"""
from __future__ import annotations

import json
import subprocess
import sys

from arc import ledger, review, signing, steering
from arc.gpu_lease import ROOT
from arc.runs import interventions

NONE = "None: no operator action after launch."


def _done(rid: str, phase: str) -> dict | None:
    recs = [r for r in ledger.read(rid, "phases") if r.get("kind") == "phase_done" and r.get("phase") == phase]
    return recs[-1].get("result") if recs else None


def commits(rid: str) -> list[dict]:
    """The integration branch's commits since the run's base: author, parents, subject."""
    base = next((r.get("base_commit") for r in ledger.read(rid, "agents") if r.get("kind") == "agent_start"), None)
    branch = f"run/{rid}/integration"
    rng = f"{base}..{branch}" if base else branch
    out = subprocess.run(["git", "log", "--format=%an%x1f%P%x1f%s", rng], cwd=ROOT, capture_output=True, text=True)
    if out.returncode != 0:
        return []
    return [dict(zip(("author", "parents", "subject"), ln.split("\x1f", 2))) for ln in out.stdout.splitlines() if ln]


def verdict(rid: str) -> dict:
    from arc.orchestrator import band_check, band_of  # the gate's own band rule

    checks: dict[str, dict] = {}
    gates = [g for g in ledger.read(rid, "gate") if g.get("kind") == "gate_verdict" and g.get("lane") == "port"]
    good = [g for g in gates if g.get("verdict") in ("confirmed", "neutral") and signing.verify(g)]
    st = review.status(rid, good[-1]) if good else None
    checks["port_gate"] = {"ok": bool(st and st["clear"]),
                           "why": (f"{good[-1]['verdict']}: {good[-1].get('reason')}; review clear" if st and st["clear"]
                                   else f"review blocks: {st['blocking'] or st['negative_control']}" if st
                                   else f"no signed confirmed or neutral port gate ({len(gates)} port gates)")}
    eng, ref = _done(rid, "engine") or {}, _done(rid, "reference") or {}
    checks["engine"] = {"ok": bool(eng) and not eng.get("error"),
                        "why": f"runner {eng.get('runner')}" if eng else "the engine phase did not finish"}
    fid, band = eng.get("fidelity") or {}, band_of(ref)
    ok, why = band_check(fid["by_class"], band) if band and fid.get("by_class") else (False, "no band or no classes")
    checks["fidelity_band"] = {"ok": ok, "why": f"{why} (KL k3 {fid.get('kl_k3_mean')}, top-1 {fid.get('top1_agree')})"}
    acc, racc = (eng.get("accuracy") or {}).get("acc"), ref.get("accuracy") or {}
    if acc is None or racc.get("acc") is None or not racc.get("n"):
        checks["gsm8k_ci"] = {"ok": False, "why": "no accuracy measurement on both sides"}
    else:
        se = racc.get("stderr") or (racc["acc"] * (1 - racc["acc"]) / racc["n"]) ** 0.5
        half = 1.96 * se
        checks["gsm8k_ci"] = {"ok": abs(acc - racc["acc"]) <= half + 1e-9,
                              "why": f"engine {acc} vs reference {racc['acc']} +/- {half:.3f} (95% CI, n={racc['n']})"}
    cs = commits(rid)
    bad = [c for c in cs if (len(c["parents"].split()) > 1 and not c["subject"].startswith(f"integrate run/{rid}/"))
           or (len(c["parents"].split()) <= 1 and not (c["author"] == "arc" or c["author"].startswith("arc lane ")))]
    checks["no_human_commit"] = {"ok": bool(cs) and not bad,
                                 "why": (f"{len(cs)} commits, all by lanes or the orchestrator" if cs and not bad
                                         else f"not a lane's or the orchestrator's: {bad[:3]}" if bad
                                         else "no integration branch")}
    acts = interventions(ledger.read(rid, "control"), ledger.read(rid, steering.OUT))
    checks["no_operator"] = {"ok": acts == [NONE], "why": "; ".join(acts)[:300]}
    return {"run": rid, "pass": all(c["ok"] for c in checks.values()), "checks": checks}


def main() -> int:
    v = verdict(sys.argv[1])
    print(json.dumps(v, indent=1))
    return 0 if v["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
