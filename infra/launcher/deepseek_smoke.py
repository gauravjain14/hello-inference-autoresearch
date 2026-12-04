"""The first real start of DeepSeek-V4.1-Flash in the product's engine job, on 4x H200. Nothing here is a benchmark.

    python -m infra.launcher.deepseek_smoke --label ds-start [--layout ADP4|CP4|DP2CP2] [--chunk 2048]
    python -m infra.launcher.deepseek_smoke --label ds-start --agentx 16 --duration 1200 --al 3.51
                                                (then one AgentX point with forced acceptance, as the hand runs do)
    python -m infra.launcher.deepseek_smoke --label ds-image --image-only      (no GPU: builds and checks the image)
    python -m infra.launcher.deepseek_smoke --label ds-start --dry             (starts nothing: prints what it would start)

It runs the real engine job (infra/launcher/job.py job_resin) with the preset's settings: load, capture the graphs, time
decode steps and one prompt chunk, then answer a short fixed load with one user. The GPU lease, the stop and the check
that the app has really ended are the ones every GPU job uses (arc/remote_end.py guarded). The verdict and everything it
looked at go to state/gpu_smoke/<label>-<time>.json. Exit 0 only when every check passes."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from arc import decide, ledger  # noqa: E402
from arc.planner import steps  # noqa: E402
from arc.spec import RunSpec  # noqa: E402
from infra.launcher import layout, named_settings, registry  # noqa: E402

MODEL, GPU, COUNT = "deepseek-ai/DeepSeek-V4.1-Flash", "H200", 4
SPLITS = {"ADP4": (4, 1), "CP4": (1, 4), "DP2CP2": (2, 2)}


def deployment(name: str, chunk: int) -> dict:
    g = steps.Layout(name, COUNT, *SPLITS[name], chunk=chunk)
    return {"chosen": f"smoke:{decide.layout_key(g)}", "label": f"{name}, chunk {chunk:,}", "engine": "resin", "gpus": COUNT,
            "pools": [decide.layout_pools(g)], "chosen_by": "smoke", "extrapolated": None}


NEEDLE = "The harbor light code for tonight is 48213."
LONG_CHARS = 430_000  # about 100,000 tokens of this repository's own notes


def questions(long: bool = True) -> list[dict]:
    """What the proof asks: short questions with a plain answer, and one 100k-token prompt with a fact hidden in the middle."""
    out = [{"name": f"q{i}", "max_tokens": 160, "text": t} for i, t in enumerate((
        "In two or three sentences, explain why the sky is blue.", "Name three planets and one fact about each.",
        "Write a short paragraph about a fisherman and the sea.", "What is 17 times 23? Show the steps briefly.",
        "Explain what a cache is to a ten-year-old.", "Give one reason why bread rises."))]
    if long:
        text = "".join(f.read_text(errors="replace") for f in sorted((ROOT / "docs").glob("*.md")))[:LONG_CHARS]
        mid = text.find("\n", len(text) // 2)
        out.append({"name": "long_100k", "max_tokens": 80, "text": text[:mid] + "\n" + NEEDLE + "\n" + text[mid:] +
                    "\n\nThe text above hides one sentence about a harbor light. What is the harbor light code? Answer with the number only."})
    return out


def spec(agentx: int = 0, duration: int = 30, users: int = 1) -> RunSpec:
    w = {"kind": "agentx", "mode": "fast", "conc": [agentx], "duration_s": duration} if agentx else \
        {"kind": "fixed", "isl": 4096, "osl": 128, "conc": [users], "duration_s": 30}
    return RunSpec.model_validate({"model": MODEL, "hardware": {"gpu": GPU, "count": COUNT}, "budget_usd": 60, "timeline_h": 3, "workload": w})


def plan(name: str, chunk: int, setting: str | None = None) -> dict:
    """What would start, or why not. No GPU and no Modal. setting: another named setting, to look at only."""
    lay = deployment(name, chunk)
    rr = registry.resin_runner(MODEL, GPU, COUNT)
    why = layout.why_not(lay["pools"]) or layout.runner_reason(rr)
    if why:
        return {"error": why}
    topo = layout.topology(lay, rr["topology"], COUNT)
    why = layout.unsupported(topo, registry.parallel_capabilities(rr["family"])) or named_settings.refusal(MODEL, GPU, COUNT, COUNT, topo)
    if why:
        return {"error": why}
    return {"preset": rr["name"], "revision": rr["revision"], "topology": {k: topo[k] for k in layout.AXES}, "layout": lay,
            "setting": named_settings.launch(MODEL, GPU, COUNT, topo, name=setting, show=setting is not None),
            "chunk": layout.settings(lay)["chunk"]}


def verdict(res: dict, want: dict, al: float | None = None, full: bool = False) -> list[dict]:
    """Every check with what it saw."""
    dep, step = res.get("deployment") or {}, res.get("step") or {}
    pts = res.get("points") or []
    rows = [("the job ended without an error", not res.get("error"), res.get("error")),
            ("the split that ran is the one asked for", all(dep.get(k) == v for k, v in want["topology"].items()), {k: dep.get(k) for k in want["topology"]}),
            ("the prompt chunk that ran is the one asked for", (dep.get("settings") or {}).get("chunk") == want["chunk"], (dep.get("settings") or {}).get("chunk")),
            ("the runner got the preset's options", (dep.get("settings") or {}).get("runner_options") == want["setting"]["engine"].get("runner_options"),
             (dep.get("settings") or {}).get("runner_options")),
            ("the environment is the preset's", (res.get("engine_config") or {}).get("env") == want["setting"]["env"], (res.get("engine_config") or {}).get("env")),
            ("a decode step was timed", any(r.get("wall_ms") for r in step.get("regimes") or []), [r.get("wall_ms") for r in step.get("regimes") or []]),
            ("the load got answers and no errors", bool(pts) and all((p.get("requests") or 0) > 0 and not p.get("errors") for p in pts),
             [{k: p.get(k) for k in ("conc", "requests", "errors", "p90_ttft", "p90_intvty", "valid")} for p in pts])]
    if al is not None:
        rows.append((f"every decode step was forced to {al} tokens", res.get("synthetic_al") == al, res.get("synthetic_al")))
    if full:
        rb, asked = res.get("read_back") or {}, want["setting"]["engine"]
        ro, sch = asked.get("runner_options") or {}, asked.get("scheduler") or {}
        rb_r, rb_s = {**(rb.get("runner_config") or {}), **(rb.get("runner") or {})}, rb.get("scheduler") or {}  # mixed_steps is read back in runner_config
        rows += [("the running engine's scheduler is the setting's", all(rb_s.get(k) == v for k, v in sch.items()) and rb_s.get("prefill_chunk_size") == asked["chunk"], rb_s),
                 ("the running engine's context and running limit are the setting's", rb.get("context_length") == asked["context"] and rb.get("max_running_requests") == asked["max_batch"],
                  {"context_length": rb.get("context_length"), "max_running_requests": rb.get("max_running_requests")}),
                 ("the running engine's runner options are the setting's", bool(ro) and all(rb_r.get(k) == v for k, v in ro.items()), rb_r),
                 ("the running engine's decode turns are the setting's", (rb.get("decode_turns") or None) == (asked.get("decode_turns") or None) if asked.get("decode_turns") else True, rb.get("decode_turns")),
                 ("the engine prepares decode steps ahead while prompts wait, as the setting says", rb.get("overlap_while_prefilling") is (want["setting"]["env"].get("RESIN_STACK_TURN_OVERLAP") == "1"),
                  rb.get("overlap_while_prefilling")),
                 ("every flag is set in the engine's process", bool(rb.get("flags_as_asked")) and all(rb["flags_as_asked"].values()) and set(rb["flags_as_asked"]) == set(want["setting"]["env"]), rb.get("flags_as_asked")),
                 ("a step with 1 user was timed, within 25% of 14.1 ms", any(r.get("batch") == 1 and 10.6 <= (r.get("wall_ms") or 0) <= 17.7 for r in step.get("regimes") or []),
                  [(r.get("batch"), r.get("wall_ms")) for r in step.get("regimes") or []]),
                 ("every question was answered with text", bool(res.get("probe")) and all(x.get("text", "").strip() and not x.get("error") for x in res["probe"]),
                  [{"name": x["name"], "chars": len(x.get("text", "")), "error": x.get("error")} for x in res.get("probe") or []]),
                 ("the 100k-token prompt found the hidden number", any(x["name"] == "long_100k" and "48213" in x.get("text", "") for x in res.get("probe") or []),
                  next(({"text": x.get("text", "")[:120], "usage": x.get("usage"), "first_token_s": x.get("first_token_s")} for x in res.get("probe") or [] if x["name"] == "long_100k"), None)),
                 ("free memory was read on every GPU", len(res.get("gpu_memory_left") or []) == COUNT, res.get("gpu_memory_left"))]
    return [{"check": n, "ok": bool(ok), "saw": saw} for n, ok, saw in rows]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--label", required=True)
    ap.add_argument("--layout", choices=sorted(SPLITS), default="ADP4")
    ap.add_argument("--chunk", type=int, default=2048)
    ap.add_argument("--timeout", type=int, default=3600, help="seconds for the GPU job")
    ap.add_argument("--agentx", type=int, default=0, help="users: one AgentX point instead of the short fixed load")
    ap.add_argument("--duration", type=int, default=1200, help="seconds of the AgentX point")
    ap.add_argument("--al", type=float, default=None, help="force this many tokens per decode step (hand runs: 3.51; needs --agentx)")
    ap.add_argument("--setting", default=None, help="with --dry only: look at another named setting")
    ap.add_argument("--full", action="store_true", help="proof B: settings read from the engine, saved answers, a 100k-token prompt, free memory")
    ap.add_argument("--users", type=int, default=1, help="users of the short fixed load")
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("--image-only", action="store_true")
    a = ap.parse_args(argv)
    if a.setting and not a.dry:
        ap.error("--setting only goes with --dry: a start uses the setting in use")
    want = plan(a.layout, a.chunk, a.setting)
    if a.al is not None and not a.agentx:
        want = {"error": "--al is for the AgentX point: add --agentx USERS"}
    want["load"] = {"agentx_users": a.agentx, "seconds": a.duration, "forced_tokens_per_step": a.al} if a.agentx else f"fixed, {a.users} user{'' if a.users == 1 else 's'}, 30 s"
    if want.get("error") or a.dry:
        print(json.dumps(want, indent=1))
        return 1 if want.get("error") else 0
    from arc.remote_end import guarded, record_of
    from infra.launcher import job
    rid = f"{a.label}-{time.strftime('%m%d-%H%M%S')}"
    out = ledger.ROOT / "state" / "gpu_smoke" / f"{rid}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    job.RECORD = record_of(out)
    s = spec(a.agentx, a.duration, a.users)
    if a.image_only:
        res = job.job_check(rid, s, {"which": "resin", "resin_src": str(ROOT)})
        bad = {k: v for k, v in (res.get("imports") or {}).items() if not str(v).startswith("ok")}
        checks = [{"check": "every module the job needs can be imported", "ok": bool(res.get("imports")) and not bad, "saw": bad or "all ok"},
                  {"check": f"the container reads {COUNT} GPUs and the model's family, as the GPU job will",
                   "ok": (res.get("read_in_container") or {}).get("gpus") == COUNT and (res.get("read_in_container") or {}).get("family") == "deepseek_v41",
                   "saw": res.get("read_in_container")}]
    else:
        from arc import gpu_lease
        real = job.recorded
        job.recorded = lambda app, record: guarded(gpu_lease.gpu_lease(COUNT, a.label, wait_s=4 * 3600), app, label=a.label, run=rid,
                                                   gpus=COUNT, record=record)
        try:
            res = job.job_resin(rid, s, {"timeout_s": a.timeout, "conc": [a.agentx or a.users], "duration_s": a.duration if a.agentx else 30, "profile": False,
                                         "resin_src": str(ROOT), "skip_accuracy": True, "layout": want["layout"],
                                         **({"synthetic_al": a.al} if a.al is not None else {}),
                                         **({"probe": questions()} if a.full else {})})
        except (Exception, KeyboardInterrupt) as e:  # noqa: BLE001 - the verdict is written whatever happened
            res = {"error": f"{type(e).__name__}: {e}"[:2000]}
        finally:
            job.recorded = real
        checks = verdict(res, want, a.al, full=a.full)
    ok = all(c["ok"] for c in checks)
    out.write_text(json.dumps({"pass": ok, "label": a.label, "asked": want, "checks": checks, "result": {k: v for k, v in res.items() if k != "files"}},
                              indent=1, default=str))
    for c in checks:
        print(("ok    " if c["ok"] else "FAIL  ") + c["check"] + ("" if c["ok"] else f": {json.dumps(c['saw'], default=str)[:400]}"))
    print(("PASS " if ok else "FAIL ") + str(out))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
