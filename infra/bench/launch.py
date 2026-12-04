"""Starts one benchmark session on Modal, holding its GPUs through arc.gpu_lease only while it runs.

  python -m infra.bench.launch inkling-vllm | inkling-ours | dsv41-vllm | dsv41-ours | grade --model M TAG...
  python -m infra.bench.launch attach TAG...     (collect a session whose launcher died: its app runs detached)

The record of every session (app id, commit, GPU names, minutes, cost estimate) is written to
runs/bench-1203/<tag>.json in the main checkout; the answers stay on the Modal volume arc-results:/bench/runs/<tag>.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
OUT = Path("/home/gaurav/Work/Compilers/autoresearch-claude/runs/bench-1203")  # the main checkout's: the question suite
# where this session's records go (ARC_BENCH_OUT: a lane's own folder); the question suite is always read from OUT
REC = Path(os.environ.get("ARC_BENCH_OUT") or OUT)
# the 68 follow-a-variable questions again with a higher token limit, same for both engines (lead, 2026-12-03 01:19)
TRACE = [{"bench": "long", "as": "trace32k", "task": "trace", "max_tokens": 32768, "pass": 1, "conc": 16}]
TRACE_CTX = 163840  # 100,074 prompt tokens + 32,768 do not fit in the 131,072 context of the first run
HE32 = [{"bench": "humaneval", "as": "humaneval32k", "max_tokens": 32768, "pass": 1, "conc": 64}]  # the release's gate run


CONFIG_KEYS = ("context", "max_batch", "chunk", "gmu", "draft_tokens", "prefix_cache", "decode_turns")


def setting(name: str | None) -> tuple[dict, dict]:
    """A named setting of Inkling on 1x H200 (infra/launcher/inkling2_mini.json) as the harness's engine and environment:
    its whole engine config (context, max batch, chunk, gmu, draft tokens, prefix cache, decode turns) and its switches.
    A quality gate is valid only for the exact serving config it ran (the lead, 2026-12-03 20:10: the engine is not
    batch-invariant; until then the gates ran the harness's own sizes, max_batch 64 and context 131,072)."""
    if not name:
        return {}, {}
    from infra.launcher import named_settings
    s = named_settings.launch("thinkingmachines/Inkling-2-Mini", "H200", 1, show=True, name=name)
    return {k: v for k, v in s["engine"].items() if v is not None}, dict(s["env"])


def config_check(want: dict, ran: dict | None) -> dict:
    """Whether the engine read back by the worker is the setting's own config, key by key (CONFIG_KEYS it names)."""
    if not ran:
        return {"ok": False, "why": "the worker read back no engine config"}
    norm = lambda v: list(v) if isinstance(v, (list, tuple)) else v  # noqa: E731
    differs = {k: {"setting": want[k], "ran": ran.get(k)} for k in CONFIG_KEYS if k in want and norm(ran.get(k)) != norm(want[k])}
    return {"ok": not differs, "differs": differs}


PLANS = {  # in this order, one pass each (owner, 2026-12-03 01:05: a pass is never run again)
    "inkling": [{"bench": "gsm8k", "pass": 1, "conc": 64}, {"bench": "long", "pass": 1, "conc": 16},
                {"bench": "humaneval", "pass": 1, "conc": 64}, {"bench": "math500", "pass": 1, "conc": 64},
                {"bench": "mmlu_pro", "pass": 1, "conc": 64}],
    "dsv41": [{"bench": "gsm8k", "pass": 1, "conc": 64, "budget_s": 900},
              {"bench": "long", "pass": 1, "conc": 16, "budget_s": 720},
              {"bench": "humaneval", "pass": 1, "conc": 64, "budget_s": 300},
              {"bench": "math500", "pass": 1, "conc": 128, "budget_s": 600},
              {"bench": "mmlu_pro", "pass": 1, "conc": 128, "budget_s": 600}],
}


def commit_of(path: Path) -> str:
    """The commit a tree holds. A snapshot (state/snapshots/<commit>, inside the main checkout) answers with its own
    commit from the running process's snapshot record: git there would answer the main checkout's HEAD."""
    from infra.launcher import snapshot
    snap = snapshot.current() or {}  # {"code": make()'s record, "engine"?: make()'s record} (snapshot.run_from_snapshot)
    for rec in (snap.get("code") or {}, snap.get("engine") or {}):
        if rec.get("path") and Path(rec["path"]).resolve() == Path(path).resolve():
            return str(rec["commit"])[:8] + ("+dirty" if rec.get("dirty") else "")
    run = lambda *a: subprocess.run(["git", "-C", str(path), *a], capture_output=True, text=True).stdout.strip()  # noqa: E731
    return run("rev-parse", "--short", "HEAD") + ("+dirty" if run("status", "--porcelain", "-uno") else "")


PRIORITY: str | None = None  # --priority: the session's queue class (arc.gpu_lease class_of); None: from its label (launch)
MAX_S: float | None = None  # --max-s: an upper bound on the session's run time; lets it backfill (arc.gpu_lease.backfill)


def session(app, fn, args: tuple, gpus: int, tag: str, info: dict) -> dict:
    """One session in a detached app (infra/launcher/detached.py): a launcher that is killed loses nothing; its lease's
    keeper (its own systemd scope) holds the GPUs until Modal shows the app ended, and `attach TAG` collects it."""
    from arc import remote_end
    from arc.gpu_lease import gpu_lease
    from infra.launcher import detached
    REC.mkdir(parents=True, exist_ok=True)
    rec = {"tag": tag, "asked_at": time.strftime("%F %T"), "gpus": gpus, **info, **({"priority": PRIORITY} if PRIORITY else {})}
    record, label = REC / f"{tag}.apps.jsonl", f"lane-bench-{tag}"

    def started(app_id: str, call_id: str) -> None:
        rec.update(app_id=app_id, call_id=call_id)
        (REC / f"{tag}.json").write_text(json.dumps(rec, indent=1))
    def overrun() -> None:  # a backfilled session past its max_s: stop its app by id; the keeper then releases
        if rec.get("app_id"):
            remote_end.stop(rec["app_id"])
    with gpu_lease(gpus, label, wait_s=4 * 3600, poll_s=10, priority=PRIORITY, max_s=MAX_S,
                   on_overrun=overrun) as lease_id:
        remote_end.keep(lease_id, gpus, label, app.name, record, None)
        rec["started_at"] = time.strftime("%F %T")
        try:
            rec["result"] = detached.call(app, fn, args, {}, record, on_call=started, heartbeat=False)
        except BaseException as e:  # noqa: BLE001
            rec["error"] = f"{type(e).__name__}: {e}"[:3000]
        rec["ended_at"] = time.strftime("%F %T")
    return _done(tag, rec, record)


def _done(tag: str, rec: dict, record: Path) -> dict:
    from arc.remote_end import note_event
    (REC / f"{tag}.json").write_text(json.dumps(rec, indent=1, default=str))
    if rec.get("call_id") and (rec.get("result") or {}).get("collected"):
        note_event(record, "collected", call_id=rec["call_id"], out=str(REC / f"{tag}.json"))
    r = rec.get("result") or {}
    print(json.dumps({"tag": tag, "app": rec.get("app_id"), "error": rec.get("error") or r.get("error"),
                      "minutes": r.get("minutes"), "session": r.get("session") or (r.get("worker") or {}).get("session")},
                     indent=1), flush=True)
    return rec


def attach(tag: str) -> dict:
    """Collect a session whose launcher died: its call from the tag's record, under the lease its keeper still holds,
    else a new one (and a keeper)."""
    from contextlib import nullcontext

    from arc import remote_end
    from arc.gpu_lease import gpu_lease, held
    from infra.launcher import detached
    rec = json.loads((REC / f"{tag}.json").read_text())
    record, label = REC / f"{tag}.apps.jsonl", f"lane-bench-{tag}"
    call = detached.attachable(record)
    if call is None:
        raise SystemExit(f"{tag}: no open call to attach to ({detached.last_call(record)[1]})")
    kept = held(label)
    with (nullcontext(kept[0]["id"]) if kept else gpu_lease(int(rec.get("gpus") or 1), label, wait_s=4 * 3600)) as lid:
        if not kept:
            remote_end.keep(lid, int(rec.get("gpus") or 1), label, call.get("app"), record, None)
        rec.update(app_id=call.get("app_id"), call_id=call.get("call_id"), attached_at=time.strftime("%F %T"))
        rec["result"] = detached.collect(record)
        rec["ended_at"] = time.strftime("%F %T")
    return _done(tag, rec, record)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("what")
    ap.add_argument("--model")
    ap.add_argument("--only", default="", help="comma-separated benchmark names")
    ap.add_argument("--setting", default="", help="a named setting of Inkling (its decode turns and switches)")
    ap.add_argument("--http", action="store_true", help="send the questions through the product's HTTP server (chat)")
    ap.add_argument("--priority", choices=("launch", "lane", "run"), default=None,
                    help="the session's GPU queue class (default: launch, from its lane-bench label); e.g. lane for "
                         "measurements that must not jump launch-class gates and scored loads")
    ap.add_argument("--max-s", type=float, default=None,
                    help="an upper bound on the session's run time (s): it may backfill behind a reserving want and is "
                         "stopped at it (arc.gpu_lease.backfill); default ARC_LEASE_MAX_S, else none")
    ap.add_argument("--verify", action="store_true",
                    help="accept-ours: run the check once per verification rule (exact, rejection) and compare replies")
    ap.add_argument("--order-seed", type=int, default=None,
                    help="submit a setting's questions in a seeded shuffled order (same questions, other batches)")
    ap.add_argument("tags", nargs="*")
    a = ap.parse_intermixed_args()
    global PRIORITY, MAX_S
    PRIORITY = a.priority
    MAX_S = a.max_s
    stamp = time.strftime("%m%d-%H%M%S")
    plan_of = lambda m: [p for p in PLANS[m] if not a.only or p["bench"] in a.only.split(",")]  # noqa: E731
    if a.what == "attach":
        for t in a.tags:
            attach(t)
        return
    if a.what == "grade":
        from infra.bench import apps
        from infra.launcher import detached
        REC.mkdir(parents=True, exist_ok=True)
        rep = detached.call(apps.app, apps.grade, (a.model, a.tags), {}, REC / f"graded-{a.model}-{stamp}.apps.jsonl",
                             heartbeat=False)
        rep["_app_id"] = rep.get("app_id")
        (REC / f"graded-{a.model}-{stamp}.json").write_text(json.dumps(rep))
        for k, v in rep.items():
            if isinstance(v, dict):
                print(k, {x: v[x] for x in ("n", "of", "errors", "cut_off", "acc")})
        print(REC / f"graded-{a.model}-{stamp}.json")
        return
    tag = f"{a.what}-{stamp}"
    if a.what == "inkling-vllm":
        from infra.bench import apps
        stop = json.loads((OUT / "suite-inkling.json").read_text())["stop_token"]
        session(apps.app, apps.vllm_inkling, (tag, plan_of("inkling"), stop), 1, tag, {"commit": commit_of(ROOT),
                "engine": "vllm nightly 0.35.0rc1.dev16+g1b7ddf0ef", "image": apps.NIGHTLY})
    elif a.what in ("inkling-ours", "he32-ours", "trace-ours") and not a.setting:
        raise SystemExit(f"refused: {a.what} is a quality gate, and a gate runs a named setting's own serving config "
                         "(--setting NAME, infra/launcher/inkling2_mini.json); the harness's own sizes serve nothing")
    elif a.what in ("inkling-ours", "he32-ours", "trace-ours"):  # a named setting's quality gate, on its own config
        # a host prefix tier is pinned host memory: the container asks for it on top (read when the app module loads)
        os.environ["ARC_BENCH_HOST_TIER_GB"] = str(float(setting(a.setting)[0].get("prefix_cache_storage_gb") or 0))
        from infra.bench import inkling_resin as ir
        from infra.launcher import snapshot
        stop = json.loads((OUT / "suite-inkling.json").read_text())["stop_token"]
        over, env = setting(a.setting)
        want = dict(over)
        over = {**over, **({"http": True} if a.http else {})}
        # the long prompts need 100,074 + 32,768 tokens: a setting whose context is shorter can't run them (refused)
        if a.what == "trace-ours" and int(over.get("context") or 0) < TRACE_CTX:
            raise SystemExit(f"refused: {a.setting}'s context {over.get('context')} is under the long prompts' {TRACE_CTX}")
        plan, ctx = {"inkling-ours": (plan_of("inkling"), {}), "he32-ours": (HE32, {}), "trace-ours": (TRACE, {})}[a.what]
        if a.order_seed is not None:  # the same questions in another order: numerics perturbed, not the algorithm
            plan = [{**p, "order_seed": a.order_seed} for p in plan]
        tag = (f"{a.what}-{a.setting}{'-http' if a.http else ''}"
               f"{'' if a.order_seed is None else f'-o{a.order_seed}'}-{stamp}")
        code = snapshot.current() or {}
        eng = (code.get("engine") or code.get("code") or {})
        rec = session(ir.app, ir.resin_inkling, (tag, plan, stop, {**over, **ctx}, env), 1, tag,
                      {"commit": commit_of(ROOT), "setting": a.setting, "engine_over": over, "env": env,
                       "engine_commit": eng.get("commit"), "engine_snapshot": eng.get("path"), "engine_config": want})
        rec["config_check"] = config_check(want, ((rec.get("result") or {}).get("worker") or {}).get("engine"))
        if not rec["config_check"]["ok"]:
            rec.setdefault("error", f"the engine did not run {a.setting}'s config: {rec['config_check']}"[:600])
        (REC / f"{tag}.json").write_text(json.dumps(rec, indent=1, default=str))
    elif a.what == "inkling-ours":
        from infra.bench import inkling_resin as ir
        stop = json.loads((OUT / "suite-inkling.json").read_text())["stop_token"]
        src = Path(os.environ.get("ARC_RESIN_SRC") or ROOT)
        session(ir.app, ir.resin_inkling, (tag, plan_of("inkling"), stop), 1, tag,
                {"commit": commit_of(ROOT), "engine_commit": commit_of(src), "engine_src": str(src)})
    elif a.what == "he32-vllm":  # HumanEval at 32k on the reference, the release gate's run (he32-vllm-1203-044452)
        from infra.bench import apps
        stop = json.loads((OUT / "suite-inkling.json").read_text())["stop_token"]
        plan = HE32 if a.order_seed is None else [{**p, "order_seed": a.order_seed} for p in HE32]  # same orders as ours
        tag = tag if a.order_seed is None else f"{a.what}-o{a.order_seed}-{stamp}"
        session(apps.app, apps.vllm_inkling, (tag, plan, stop), 1, tag, {"commit": commit_of(ROOT),
                "engine": "vllm nightly 0.35.0rc1.dev16+g1b7ddf0ef", "image": apps.NIGHTLY,
                "serve_args": "infra/bench/apps.py vllm_inkling: the reference's own (context 131,072, as he32-vllm-1203-044452)",
                **({} if a.order_seed is None else {"order_seed": a.order_seed})})
    elif a.what == "trace-vllm":
        from infra.bench import apps
        stop = json.loads((OUT / "suite-inkling.json").read_text())["stop_token"]
        plan = TRACE if a.order_seed is None else [{**p, "order_seed": a.order_seed} for p in TRACE]  # same orders as ours
        tag = tag if a.order_seed is None else f"{a.what}-o{a.order_seed}-{stamp}"
        session(apps.app, apps.vllm_inkling, (tag, plan, stop, TRACE_CTX), 1, tag, {"commit": commit_of(ROOT),
                "engine": "vllm nightly 0.35.0rc1.dev16+g1b7ddf0ef", "image": apps.NIGHTLY,
                "serve_args": "infra/bench/apps.py vllm_inkling: the reference's own (the 61 of 68 the gates compare with)",
                **({} if a.order_seed is None else {"order_seed": a.order_seed})})
    elif a.what == "trace-ours":
        from infra.bench import inkling_resin as ir
        stop = json.loads((OUT / "suite-inkling.json").read_text())["stop_token"]
        session(ir.app, ir.resin_inkling, (tag, TRACE, stop, {"context": TRACE_CTX}), 1, tag,
                {"commit": commit_of(ROOT)})
    elif a.what == "accept-ours":  # the drafter's acceptance at temperature 0 and 1 (docs/inkling_acceptance.md)
        from infra.bench import inkling_resin as ir
        from infra.launcher import agentx_prompts_app
        name = a.setting or "release"
        over, env = setting(name)
        if env:
            raise SystemExit(f"accept-ours runs a setting without switches; {name} sets {sorted(env)}")
        target = {"id": "t16k", "tokens": 16384, "n": 32}  # the benchmark's own requests, about 16k tokens each
        built = agentx_prompts_app.prompt_file(ir.REPO, ir.REV, over.get("context"), [target])
        if built.get("rc") or not built.get("file"):
            raise SystemExit(f"the prompt file was not built: {str(built.get('log'))[-800:]}")
        rules = ["exact", "rejection"] if a.verify else None  # rejection sampling's GPU check (verification.py)
        tag = f"{a.what}-verify-{stamp}" if a.verify else tag
        session(ir.app, ir.accept_check, (tag, built["file"], "t16k", over, [0.0, 1.0], 32, 256, not a.verify, rules),
                1, tag,
                {"commit": commit_of(ROOT), "setting": name, "engine": over, "prompts": built["file"],
                 "prompts_sha256": built.get("sha256"), "rules": rules})
    elif a.what == "accept-vllm":  # vLLM's acceptance on the same token-id prompts (docs/inkling_acceptance.md)
        from infra.bench import apps
        from infra.bench import inkling_resin as ir
        from infra.launcher import agentx_prompts_app
        over, _ = setting("release")  # the same context as Resin's check, so the same prompt file
        target = {"id": "t16k", "tokens": 16384, "n": 32}
        built = agentx_prompts_app.prompt_file(ir.REPO, ir.REV, over.get("context"), [target])
        if built.get("rc") or not built.get("file"):
            raise SystemExit(f"the prompt file was not built: {str(built.get('log'))[-800:]}")
        # the fixed benchmark reference's own serve arguments (run fixedbench-inkling-2-mini-h200x1-1203, load_done)
        args = ["--tensor-parallel-size", "1", "--max-model-len", "1048576", "--max-logprobs", "20",
                "--gpu-memory-utilization", "0.90", "--disable-uvicorn-access-log", "--max-num-seqs", "32",
                "--speculative-config",
                '{"method":"dspark","num_speculative_tokens":7,"draft_sample_method":"probabilistic"}']
        session(apps.app, apps.vllm_accept, (tag, built["file"], "t16k", args, [0.0, 1.0]), 1, tag,
                {"commit": commit_of(ROOT), "engine": "vllm nightly 0.35.0rc1.dev16+g1b7ddf0ef", "image": apps.NIGHTLY,
                 "prompts": built["file"], "prompts_sha256": built.get("sha256"), "serve_args": args})
    elif a.what == "far-check":  # far loop and FAR_FA against the single loop through the serving path
        from infra.bench import inkling_resin as ir
        from infra.launcher import agentx_prompts_app
        over, _ = setting("release")
        target = {"id": "t16k", "tokens": 16384, "n": 32}
        built = agentx_prompts_app.prompt_file(ir.REPO, ir.REV, over.get("context"), [target])
        if built.get("rc") or not built.get("file"):
            raise SystemExit(f"the prompt file was not built: {str(built.get('log'))[-800:]}")
        modes = os.environ.get("ARC_FAR_CHECK_MODES", "single,far,farfa").split(",")
        session(ir.app, ir.far_check, (tag, built["file"], "t16k", over, [1, 6, 18], modes), 1, tag,
                {"commit": commit_of(ROOT), "engine": over, "prompts": built["file"]})
    elif a.what == "inkling-check":
        from infra.bench import inkling_resin as ir
        session(ir.app, ir.speed_check, (tag,), 1, tag, {"commit": commit_of(ROOT)})
    elif a.what == "dsv41-vllm":
        from infra.bench import apps
        session(apps.app, apps.vllm_dsv41, (tag, plan_of("dsv41")), 4, tag, {"commit": commit_of(ROOT),
                "engine": "vllm 0.33.0", "image": apps.V033})
    elif a.what == "dry-session":  # CPU, no model: a session through the same path (infra/launcher/detached_check.py)
        from infra.launcher import dry_app
        tag = a.tags[0] if a.tags else tag
        session(dry_app.app, dry_app.dry, (int(os.environ.get("ARC_DRY_SECONDS", "120")), 10), 0, tag,
                {"check": "detached_check"})
    elif a.what == "dsv41-ours":
        from infra.bench import dsv41_resin as dr
        session(dr.app, dr.resin_dsv41, (tag, plan_of("dsv41")), 4, tag, {"commit": commit_of(ROOT)})
    else:
        raise SystemExit(a.what)


if __name__ == "__main__":  # from a snapshot of the commit, never the live tree (infra/launcher/snapshot.py)
    from infra.launcher import snapshot
    snapshot.run_from_snapshot("infra.bench.launch", sys.argv[1:], ROOT, os.environ.get("ARC_DIRTY_REASON"),
                               engine=os.environ.get("ARC_RESIN_SRC") or None)
    main()
