"""The launch endpoint (the owner, 2026-12-04, before sunrise): Inkling-2-Mini on 1x H200 with a qualified named setting,
OpenAI-compatible, behind the endpoint's own per-key auth, with every request metered and a price per 1M tokens worked
out from a measured load. docs/deploy.md's path: a release record (its id from what it serves), `modal deploy` of
infra/launcher/serve_app.py from a clean checkout of the release's launcher commit, then liveness, auth and readiness
checks, all recorded in the line's `releases` stream. Nothing is made public here: the URL is private to whoever holds
a key, and announcing it is the owner's step.

    python -m infra.launcher.launch release [--setting release]      the release record (runs/<LINE>/releases/<id>/)
    python -m infra.launcher.launch keys add --name NAME               a key: its sha256 to the key store, the key to
                                                                       state/launch_keys.json (0600), never printed
    python -m infra.launcher.launch keys list | keys revoke KEY_ID
    python -m infra.launcher.launch deploy <release id>                modal deploy + checks (holds a GPU lease meanwhile)
    python -m infra.launcher.launch smoke [--key-name NAME]            from this computer: health, no-key refusal, models,
                                                                       a completion, a stream, the meter's records
    python -m infra.launcher.launch usage                              every usage record on the volume, per key
    python -m infra.launcher.launch price                              the price card and its arithmetic

Swapping the setting (e.g. to `release-launch` once its gate passes) is a new release (`release --setting ...`) and a
deploy of it: its own app and URL; the old one stays deployed until it is stopped.
"""
from __future__ import annotations

import argparse
import json
import os
import secrets
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from arc import ledger  # noqa: E402
from arc import release as R  # noqa: E402
from arc.spec import GPUS  # noqa: E402
from infra.launcher import gateway as G  # noqa: E402

LINE = "launch-inkling-2-mini-h200x1"
MODEL = "thinkingmachines/Inkling-2-Mini"
REVISION = "ed40e7da625f594fc9c4990f5f66be24873c22d7"
ENGINE_TREE = Path("/home/gaurav/Work/Compilers/autoresearch-claude-release-b49eb730")  # the launch pair's engine
# The fixed benchmark's 16-user load on the launch pair (engine b49eb730, setting release): its job and its record
MEASURED_JOB = Path("/home/gaurav/Work/Compilers/autoresearch-claude-fbrun2/runs/fixedbench-inkling-2-mini-h200x1-1203/"
                    "jobs/fixed-resin-release-c16/result.json")
MEASURED_BY = ("runs/fixedbench-inkling-2-mini-h200x1-1203/ledger/benchmark.jsonl record 13 (load_done, engine resin, "
               "16 users, 2026-12-03T21:10:32; job fixed-resin-release-c16): 4,889.6 total tokens/s per GPU, 35.6 output")
QUALITY = ("release re-gated on its own serving config, engine b49eb730, 2026-12-03 20:09-21:05: GSM8K 96.74 vs vLLM "
           "96.29, MATH-500 96.8 vs 95.6, HumanEval 32k 94.51 vs 93.29, the 68 long prompts 94.12 vs 89.71, GSM8K over "
           "HTTP 96.66 vs 96.29 (runs/bench-1203/graded-inkling-1203-210514.json)")
KEYS_FILE = ledger.ROOT / "state" / "launch_keys.json"
GATEWAY_VOLUME, KEYS_DICT = "arc-launch-gateway", "arc-launch-keys"
LEASE_LABEL = "lane-bench-launch-endpoint"


PRICE_DICT = "arc-launch-price"  # the owner's price, read live by the gateway (`price-set`); none until set


def billed(app_id: str) -> float:
    """What Modal billed an app (state/billing_cache.json, the account's own hourly rows)."""
    rows = json.loads((ledger.ROOT / "state" / "billing_cache.json").read_text())["rows"]
    return round(sum(float(r["cost"]) for r in rows if r.get("object_id") == app_id), 4)


def billed_rate(app_id: str, wall_minutes: float) -> tuple[float, str]:
    """The app's billed rate per GPU-hour, and how it was worked out. The whole bill over the wall time when the bill
    covers it; else (the last hour not yet billed: 2026-12-04, a load that ended at :19 had only its earlier hours on
    record, which put the rate at $4.74 against a true ~$5.9) the mean of its whole billed hours, those between its first
    and last rows."""
    rows = sorted((r for r in json.loads((ledger.ROOT / "state" / "billing_cache.json").read_text())["rows"]
                   if r.get("object_id") == app_id), key=lambda r: r["interval_start"])
    total = sum(float(r["cost"]) for r in rows)
    hours_billed = len(rows)
    if rows and hours_billed * 60 >= wall_minutes + 60:  # every hour it ran is on record
        return round(total / (wall_minutes / 60.0), 4), f"${round(total, 4)} over {wall_minutes:g} wall minutes"
    full = [float(r["cost"]) for r in rows[1:-1]] or [float(r["cost"]) for r in rows[1:]]
    if not full:
        raise SystemExit(f"app {app_id}: no whole billed hour on record yet; a price rests on a whole hour")
    rate = round(sum(full) / len(full), 4)
    return rate, (f"the mean of its {len(full)} whole billed hour(s), ${rate} each (its last hour not yet on the bill; "
                  f"${round(total, 4)} billed so far over {wall_minutes:g} wall minutes)")


def measured_by(res: dict) -> str:
    """The fixed benchmark's load_done record of this job's app (runs/<fixedbench run>/ledger/benchmark.jsonl)."""
    for f in sorted((ledger.ROOT / "runs").glob("fixedbench-*/ledger/benchmark.jsonl")):
        for n, ln in enumerate(f.read_text().splitlines(), 1):
            r = json.loads(ln)["rec"]
            if r.get("kind") == "load_done" and r.get("app_id") == res.get("app_id"):
                pt = (r.get("points") or [{}])[0]
                return (f"{f.relative_to(ledger.ROOT)} record {n} (load_done, engine {r.get('engine')}, {r.get('conc')} "
                        f"users, {r['t']}; app {r.get('app_id')}): {pt.get('tput_per_gpu')} total tokens/s per GPU, "
                        f"{pt.get('output_tput_per_gpu')} output")
    raise SystemExit(f"no fixed-benchmark record of app {res.get('app_id')}: a price rests on a recorded load")


def price(job: Path = MEASURED_JOB) -> dict:
    """The cost card: the measured load's billed rate per GPU-hour, and its throughput per token kind."""
    res = json.loads(Path(job).read_text())
    pt, app, minutes = res["points"][0], res["app_id"], float(res["wall_minutes"])
    rate, how = billed_rate(app, minutes)
    source = (f"Modal's bill for the measured load's app {app}: {how} on 1 H200 = "
              f"${rate} per GPU-hour, GPU, CPU and memory together (state/billing_cache.json); the list price is "
              f"${GPUS['H200']['usd_per_h']} ({GPUS['H200']['price_source']})")
    return G.cost_card(rate, source, float(pt["tput_per_gpu"]), measured_by(res))


def _git(*a: str, cwd: Path = ROOT) -> str:
    return subprocess.run(["git", "-C", str(cwd), *a], capture_output=True, text=True, check=True).stdout.strip()


def slug(model: str) -> str:
    """The model's part of its fixed-benchmark run ids: thinkingmachines/Inkling-2-Mini -> inkling-2-mini."""
    return model.split("/")[-1].lower().replace(".", "-")


def scored_load(r: dict) -> bool:
    """A load that counts, as the sweep counts it (arc/sweep.py loads_state): a load_done measured in full
    (measured == "measured": not "measured, partial: ..." whose files were lost, nor "not measured"), not a diagnostic
    or capture load, its point valid with a throughput. 2026-12-04: DeepSeek's vLLM load of Dec 3 15:57 wrote its
    summary line but its files failed (No space left on device); it is not a reference."""
    from arc import sweep
    pt = (r.get("points") or [{}])[0]
    return (r.get("kind") == "load_done" and r.get("measured") == "measured" and sweep.key_of(r) is not None
            and pt.get("valid") is not False and bool(pt.get("valid")) and bool(pt.get("tput_per_gpu")))


def load_records(engine: str | None = None, model: str = MODEL) -> list[tuple[str, dict]]:
    """Every valid fixed-benchmark load of `model` (its runs/fixedbench-<slug>-*), oldest first: (citation, record);
    valid as the sweep counts it (scored_load)."""
    out = []
    for f in sorted((ledger.ROOT / "runs").glob(f"fixedbench-{slug(model)}-*/ledger/benchmark.jsonl")):
        for n, ln in enumerate(f.read_text().splitlines(), 1):
            r = json.loads(ln)["rec"]
            if scored_load(r) and (engine is None or r.get("engine") == engine):
                out.append((f"{f.relative_to(ledger.ROOT)} record {n} ({r['t']}, app {r.get('app_id')})", r))
    return sorted(out, key=lambda x: x[1]["t"])


def registry_gate(model: str, setting: str | None, registry: Path | None = None) -> str | None:
    """The named setting's gate as the model's settings file says now (infra/launcher/named_settings.FILES, or that
    file in another checkout: `registry` is its folder)."""
    from infra.launcher import named_settings
    for f in named_settings.FILES:
        f = Path(registry) / f.name if registry else f
        try:
            d = json.loads(f.read_text())
        except (OSError, ValueError):
            continue
        if d.get("model", "").lower() == model.lower():
            return ((d.get("settings") or {}).get(setting) or {}).get("gate") if setting else None
    return None


from arc.fixed_benchmark import GOAL_LOADS  # noqa: E402

SWEEP = GOAL_LOADS  # the sweep's user counts, every one required (the owner, 2026-12-04 05:12; 09:3x: "no 32 or 64 users")
SWEEP_WHEN_PRESENT = ()  # none beyond them (was 64 and 128 once either engine had a load there)


def _users(r: dict) -> int:
    return int(((r.get("points") or [{}])[0]).get("conc") or r.get("conc") or 0)


def _list(users) -> str:
    users = [str(u) for u in users]
    return "" if not users else users[0] if len(users) == 1 else ", ".join(users[:-1]) + " and " + users[-1]


def _n(users, noun: str = "users") -> str:
    """User counts in words: "1 user", "1, 2 and 4 users"."""
    users = list(users)
    return f"{_list(users)} {noun[:-1] if users == [1] and noun.endswith('s') else noun}"


def _sweep_state(model: str, setting: str, users) -> dict:
    """The setting's sweep loads at these user counts now, from the fixed-benchmark ledgers as the sweep's own driver
    reads them (arc.fixed_bench_run open_loads: started, its GPU lease acquired; queued_loads: posted, waiting for a
    GPU): {"measuring": [users], "queued": [users]}."""
    from arc.fixed_bench_run import open_loads, queued_loads
    users = set(users)

    def ours(r: dict) -> bool:
        name = (r.get("server") or {}).get("setting") or (r.get("named_setting") or {}).get("name")
        return r.get("engine") == "resin" and name == setting and _users(r) in users
    out = {"measuring": set(), "queued": set()}
    for f in sorted((ledger.ROOT / "runs").glob(f"fixedbench-{slug(model)}-*/ledger/benchmark.jsonl")):
        rows = [json.loads(ln)["rec"] for ln in f.read_text().splitlines() if ln.strip()]
        out["measuring"] |= {_users(r) for r in open_loads(rows) if ours(r)}
        out["queued"] |= {_users(r) for r in queued_loads(rows) if ours(r)}
    out["queued"] -= out["measuring"]
    return {k: sorted(v) for k, v in out.items()}


def launch_rule(res: dict, gate: str | None, model: str = MODEL, setting: str | None = None) -> dict:
    """The owner's rule, for any model (2026-12-04 01:05: "We don't launch a product that fails"; 05:12, his v4: "after
    an improvement, an exhaustive test comes before the claim"): a setting is launchable only when its gate has passed
    AND its fixed-benchmark loads exist at every user count of the official sweep (SWEEP; 64 and 128 when either engine
    has a load there), each at or above vLLM's latest valid load at the same users, both sides valid. The verdict lists
    every load with its ratio and cites each record; a load not measured is named ("not measured at 4 users"). A
    setting whose measured loads all hold and whose gate passed, but whose sweep is incomplete, may serve the private
    endpoint (`swappable`), never as a launch candidate. `res`: our load (its job result or its load_done record)."""
    loads = load_records(None, model)
    own = next(((c, r) for c, r in loads if r.get("engine") == "resin" and r.get("app_id") == res.get("app_id")), None)
    ours_rec = own[1] if own else res
    name = (setting or (ours_rec.get("named_setting") or {}).get("name")
            or (res.get("named_setting") or {}).get("name"))
    ours_by, refs_by = {}, {}
    for c, r in loads:  # oldest first: the latest valid load at each user count stands
        if r.get("engine") == "vllm":
            refs_by[_users(r)] = (c, r)
        elif r.get("engine") == "resin" and name and (r.get("named_setting") or {}).get("name") == name:
            ours_by[_users(r)] = (c, r)
    own_users = _users(ours_rec) or 16
    ours_by[own_users] = own or (measured_by(res), res)  # the job's own load at its users, whatever came after
    required = list(SWEEP) + [u for u in SWEEP_WHEN_PRESENT if u in ours_by or u in refs_by]
    rows = []
    for u in required:
        o, v = ours_by.get(u), refs_by.get(u)
        row = {"users": u,
               "ours": {"tok_s_per_gpu": float(o[1]["points"][0]["tput_per_gpu"]), "record": o[0]} if o else None,
               "vllm": {"tok_s_per_gpu": float(v[1]["points"][0]["tput_per_gpu"]), "record": v[0]} if v else None}
        if o and v:
            row["ratio"] = round(row["ours"]["tok_s_per_gpu"] / row["vllm"]["tok_s_per_gpu"], 3)
            row["ok"] = row["ours"]["tok_s_per_gpu"] >= row["vllm"]["tok_s_per_gpu"]
        rows.append(row)
    measured = [r["users"] for r in rows if "ok" in r]
    missing = [r["users"] for r in rows if not r["ours"]]
    no_ref = [r["users"] for r in rows if not r["vllm"]]
    losing = [r for r in rows if r.get("ok") is False]
    why = []
    if gate != "passed":
        why.append(f"its quality gate is {gate!r}, not passed")
    for r in losing:
        o, v = r["ours"]["tok_s_per_gpu"], r["vllm"]["tok_s_per_gpu"]
        why.append(f"{o:,} total tokens/s per GPU is {100 * (1 - o / v):.1f}% short of vLLM's {v:,} at "
                   f"{_n([r['users']])} ({r['ratio']:.3f}x)")
    if missing:
        why.append(f"not measured at {_n(missing)}")
    if no_ref:
        why.append(f"no valid vLLM load at {_n(no_ref)} to compare with")
    launchable = not why
    swappable = gate == "passed" and bool(measured) and not losing
    if launchable:
        lo, hi = min(r["ratio"] for r in rows), max(r["ratio"] for r in rows)
        status = (f"launch candidate: gate passed, and at or above vLLM at every load of the sweep "
                  f"({_n(required)}; {lo:.3f}x to {hi:.3f}x); {PUBLIC_NEEDS}")
    elif swappable:
        sw = _sweep_state(model, name, missing) if name else {"measuring": [], "queued": []}
        idle = [u for u in missing if u not in sw["measuring"] and u not in sw["queued"]]
        parts = [f"measuring at {_n(sw['measuring'])}" * bool(sw["measuring"]),
                 f"queued at {_n(sw['queued'])}" * bool(sw["queued"]),
                 f"not posted at {_n(idle)}" * bool(idle and (sw["measuring"] or sw["queued"]))]
        status = (f"measured at {_n(measured)} only; "
                  + ("sweep running: " + "; ".join(p for p in parts if p) if sw["measuring"] or sw["queued"]
                     else "sweep not started"))
    else:
        status = "not a launch candidate: " + "; ".join(why)
    note = (f"both engines' speeds come from the fixed benchmark, whose acceptance is forced (ours: synthetic "
            f"acceptance length {ours_rec['synthetic_al']}), as InferenceX does; real traffic accepts what it accepts"
            if ours_rec.get("synthetic_al") else None)
    mine = next(r for r in rows if r["users"] == own_users) if own_users in required else {
        "ours": {"tok_s_per_gpu": float(ours_by[own_users][1]["points"][0]["tput_per_gpu"]),
                 "record": ours_by[own_users][0]}, "vllm": None}
    return {"model": model, "setting": name, "launchable": launchable, "swappable": swappable,
            "public_needs": PUBLIC_NEEDS,
            "benchmark": ours_rec.get("benchmark") or "fixed", "loads": rows, "required": required,
            "measured": measured, "missing": missing, "status": status, "note": note,
            "ours": mine["ours"], "conc": own_users,
            "reference": {"engine": "vllm", **mine["vllm"]} if mine.get("vllm") else None,
            "why": "; ".join(why) or status}


def rule_note(rule: dict) -> str:
    """The launch status with every load's records: what /v1/release and the release records say."""
    per = [f"{_n([r['users']])}: ours {r['ours']['tok_s_per_gpu']:,} ({r['ours']['record']}) vs vLLM "
           f"{r['vllm']['tok_s_per_gpu']:,} ({r['vllm']['record']}) = {r['ratio']:.3f}x"
           for r in rule.get("loads") or [] if "ratio" in r]
    if not per and rule.get("ours") and rule.get("reference"):  # a release built before the sweep rule
        per = [f"ours {rule['ours']['record']}; vLLM {rule['reference']['record']}"]
    return "; ".join([rule.get("status") or rule.get("why") or "", *per])


def verdict(model: str, setting: str | None = None, registry: Path | None = None) -> dict:
    """The launch verdict for a model's latest valid fixed-benchmark load of ours (of `setting` when named), its gate as
    the model's settings file says now (else as the load recorded it)."""
    ours = [r for c, r in load_records("resin", model)
            if setting is None or (r.get("named_setting") or {}).get("name") == setting]
    if not ours:
        return {"model": model, "setting": setting, "launchable": False,
                "why": "no valid fixed-benchmark load of ours on record"}
    rec = ours[-1]
    name = setting or (rec.get("named_setting") or {}).get("name")
    if registry and (Path(registry) / "infra" / "launcher").is_dir():  # a checkout, as swap --registry takes it
        registry = Path(registry) / "infra" / "launcher"
    gate = registry_gate(model, name, registry) or (rec.get("named_setting") or {}).get("gate")
    return {"gate": gate, **launch_rule(rec, gate, model, name)}


def setting_now(setting: str, engine_tree: Path) -> dict:
    """The named setting as the engine tree's own registry says now (its gate included)."""
    d = json.loads((Path(engine_tree) / "infra" / "launcher" / "inkling2_mini.json").read_text())
    s = (d.get("settings") or {}).get(setting)
    if not s:
        raise SystemExit(f"{engine_tree} names no setting {setting!r}")
    return s


def identity_of(path: Path) -> dict:
    """An identity record: engine `commit` gives bit-identical tokens and logprobs to the measured `base_commit` on the
    serving path (keys accepted: base_commit/base/from, commit/candidate/to, bit_identical/identical/pass)."""
    d = json.loads(Path(path).read_text())
    pick = lambda *ks: next((d[k] for k in ks if k in d), None)  # noqa: E731
    return {"file": str(path), "base_commit": pick("base_commit", "base", "from"),
            "commit": pick("commit", "candidate", "to"), "bit_identical": bool(pick("bit_identical", "identical", "pass")),
            "summary": d.get("summary")}


def gated_on(entry: dict, head: str) -> str | None:
    """The engine commit a setting's passed quality gate ran on, when it is `head` (its registry entry's
    engine_commits: "gated", written by the re-gate after a fix, or "measured"); None otherwise."""
    if entry.get("gate") != "passed":
        return None
    for k, v in (entry.get("engine_commits") or {}).items():
        if k != "note" and isinstance(v, str) and len(v) >= 8 and head.startswith(v):
            return v
    return None


def build(setting: str, job: Path = MEASURED_JOB, engine_tree: Path = ENGINE_TREE, registry: Path | None = None,
          identity: Path | None = None, fix: bool = False) -> dict:
    """The release record of (engine at `engine_tree`'s HEAD, `setting`), measured by `job` (a fixed-benchmark load of
    that setting on that engine). Refused unless the setting's gate has passed in the engine tree's registry now, and
    the job ran that setting with the setting's whole config (read back)."""
    ENGINE = Path(engine_tree)
    res = json.loads(Path(job).read_text())
    named = res.get("named_setting") or {}
    now = setting_now(setting, Path(registry) if registry else ENGINE)  # the gate as recorded now (its lane's head)
    if named.get("name") != setting or now.get("gate") != "passed":
        raise SystemExit(f"the measured job ran setting {named.get('name')!r}; {setting!r}'s gate is "
                         f"{now.get('gate')!r} in {registry or ENGINE}: a setting serves only once its gate has passed "
                         "and its own load measured it")
    want = now["engine"]
    measured = res["engine_config"]
    code = res.get("code") or {}
    ran = (code.get("engine") or code.get("code") or {}).get("commit") or _git("rev-parse", "HEAD",
                                                                                cwd=Path(res["resin_src"]))
    head = _git("rev-parse", "HEAD", cwd=ENGINE)
    ident = identity_of(identity) if identity else None
    gate_engine = gated_on(now, head) if fix else None
    if ran != head and fix:  # a fix: another engine, serving only once the setting's quality gate passed on it
        if not gate_engine:
            raise SystemExit(f"the fix engine {head[:12]} has no passed quality gate of {setting!r} on record "
                             f"(its registry entry's engine_commits names {sorted((now.get('engine_commits') or {}).values())})")
    elif ran != head:  # another engine serves only with a record that it is bit-identical to the one measured
        if not ident:
            raise SystemExit(f"the job measured engine {ran[:12]}, and {ENGINE} is at another commit")
        if not (ident["bit_identical"] and str(ident["base_commit"] or "").startswith(ran[:8]) and
                head.startswith(str(ident["commit"] or "")[:8]) and len(str(ident["commit"] or "")) >= 8):
            raise SystemExit(f"the identity record {identity} does not show {head[:12]} bit-identical to the measured "
                             f"{ran[:12]}: {ident}")
    differs = {k: (v, measured.get(k)) for k, v in want.items() if measured.get(k) != v}
    if differs:
        raise SystemExit(f"the measured config is not the setting's: {differs}")
    commit = _git("rev-parse", "HEAD", cwd=ENGINE)
    if _git("status", "--porcelain", "--untracked-files=no", cwd=ENGINE):
        raise SystemExit(f"{ENGINE} has uncommitted changes")
    launcher = _git("rev-parse", "HEAD")
    from infra.launcher.registry import resin_runner
    rr = resin_runner(MODEL, "H200", 1, resin=ENGINE / "engine" / "resin")
    preset = {k: v for k, v in measured.items() if k not in ("topology", "settings_source", "context", "env")}
    builder = {p: R._blob(launcher, p) for p in (*R.BUILDER, "infra/launcher/gateway.py")}
    identity = {"model": MODEL, "checkpoint_revision": REVISION, "resin_model": rr.get("name"), "engine_commit": commit,
                "engine_settings": preset,
                "image": {"builder": builder, "engine_source": {"commit": commit, "path": "engine/resin"},
                          "locks": {p: R._blob(commit, p) for p in R.LOCKS}, "gpu": "H200:1"}}
    v = R.version_id(identity)
    rule = launch_rule(res, now.get("gate"), MODEL, setting)
    deploys_from = {"launcher_commit": launcher, "serve_app_blob": builder.get("infra/launcher/serve_app.py"),
                    "gateway_blob": builder.get("infra/launcher/gateway.py"), "suite": suite_verdict(launcher)}
    return {"run": LINE, "deployable": True, "why": None, "line": LINE, "dry": False, "version": v, **identity,
            "launchable": rule["launchable"], "launch_rule": rule, "deploys_from": deploys_from,
            "measured_engine_commit": ran, "identity": ident, "fix_gate_engine": gate_engine,
            "launcher_commit": launcher, "gates": [], "setting": setting, "engine_tree": str(ENGINE),
            "quality": QUALITY if setting == "release" else now.get("gate_facts"), "measured_job": str(job),
            "source": f"the launch endpoint: named setting {setting!r} (gate passed) on engine {commit[:12]}, measured "
                      f"by {measured_by(res)}", "measured_config": measured, "unsigned_gates_ignored": [],
            "serving": {"auth": "per-key gateway (infra/launcher/gateway.py)", "eos": "model recipe (stops at end of "
                        "sequence)", "measured_with": "end of sequence ignored server-wide", "note": R.SERVE_NOTE,
                        "app": R.app_for(v), **serving_size(bool(rule.get("swappable") or rule["launchable"]))}, "price": price(job)}


def serving_size(launchable: bool) -> dict:
    """How a release runs (the lead, 2026-12-04 03:5x): a launchable one warm, one container always up on the standing
    1-GPU reservation (a 200 s cold start after a short idle is not acceptable to a customer); a private test scales to
    zero after 2 idle minutes, so a check holds its GPU minutes, not a quarter of an hour."""
    if launchable:
        return {"scale_to_zero": False, "min_containers": 1, "max_containers": 1, "scaledown_s": 15 * 60,
                "needs": "the standing 1-GPU reservation (launch warden --reserve-at)"}
    return {"scale_to_zero": True, "min_containers": 0, "max_containers": 1, "scaledown_s": 120}


def price_set(inp: float, cached: float, out: float, by: str, why: str) -> dict:
    """The owner's price per 1M tokens, live in the gateway within a minute (no redeploy), recorded."""
    import modal
    p = {"usd_per_1m_input": float(inp), "usd_per_1m_cached_input": float(cached), "usd_per_1m_output": float(out),
         "set_by": by, "why": why, "t": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    modal.Dict.from_name(PRICE_DICT, create_if_missing=True)["price"] = p
    record("price_set", **p, summary=f"price set by {by}: ${inp}/1M input, ${cached}/1M cached input, ${out}/1M output: "
           f"{why}")
    return p


BENCHMARK_NAMES = {"fixed": "InferenceX AgentX"}  # the fixed benchmark: InferenceX's AgentX prompts (infra/bench/launch.py)


def claim(rule: dict) -> str | None:
    """The plain public claim, per load and never extrapolated: how much faster than vLLM on the named benchmark at the
    user counts measured, same quality (its gate passed); an incomplete sweep says so. None when the release may not
    serve. The records behind it are on /v1/release and in the release records, never on /health."""
    if not rule.get("swappable", rule.get("launchable")):
        return None
    rows = [r for r in rule.get("loads") or [] if "ratio" in r]
    if not rows:
        return None
    pcts = [round(100 * (r["ratio"] - 1)) for r in rows]
    lo, hi = min(pcts), max(pcts)
    head = ("As fast as vLLM" if hi <= 0 else f"{lo}% faster than vLLM" if lo == hi
            else f"Up to {hi}% faster than vLLM" if lo <= 0 else f"{lo}% to {hi}% faster than vLLM")
    bench = BENCHMARK_NAMES.get(rule.get("benchmark") or "fixed", rule.get("benchmark"))
    users = [r["users"] for r in rows]
    if rule.get("launchable"):
        return f"{head} on {bench} at every load from {users[0]} to {users[-1]} concurrent users, same quality"
    return (f"{head} on {bench} at {_n(users, 'concurrent users')}, same quality; "
            f"other user counts not measured yet")


def mark(version: str, candidate: bool, note: str, by: str, public_claim: str | None = None) -> dict:
    """A release's launch status as /v1/release shows it (within a minute, no redeploy) and as recorded; /health shows
    only its plain claim."""
    import modal
    st = {"launch_candidate": bool(candidate), "note": note, "set_by": by, "t": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
          **({"claim": public_claim} if public_claim else {})}
    modal.Dict.from_name(PRICE_DICT, create_if_missing=True)[f"status:{version}"] = st
    record("launch_status", version=version, **st, summary=f"{version}: {note} (set by {by})")
    return st


def record(kind: str, **fields) -> str:
    return ledger.append(LINE, R.STREAM, {"kind": kind, **fields})


def rel_file(version: str) -> Path:
    return ledger.ROOT / "runs" / LINE / "releases" / version / "release.json"


# ---- keys -------------------------------------------------------------------------------------------------------------
def keys_store():
    import modal
    return modal.Dict.from_name(KEYS_DICT, create_if_missing=True)


def keys_add(name: str) -> dict:
    key = "sk-arc-" + secrets.token_hex(24)
    h = G.key_hash(key)
    entry = {"id": h[:12], "name": name, "created": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "revoked": False}
    keys_store()[h] = entry
    KEYS_FILE.parent.mkdir(parents=True, exist_ok=True)
    have = json.loads(KEYS_FILE.read_text()) if KEYS_FILE.exists() else {}
    have[name] = {"key": key, **entry}
    tmp = KEYS_FILE.with_suffix(".tmp")
    tmp.write_text(json.dumps(have, indent=1))
    os.chmod(tmp, 0o600)
    tmp.replace(KEYS_FILE)
    record("key_added", key_id=entry["id"], name=name, summary=f"key {entry['id']} added for {name} (sha256 stored; "
           f"the key itself is in {KEYS_FILE}, mode 0600)")
    return entry


def keys_list() -> list[dict]:
    return [{"hash": k[:12], **v} for k, v in keys_store().items()]


def keys_revoke(key_id: str) -> bool:
    d = keys_store()
    for h, v in list(d.items()):
        if v.get("id") == key_id:
            d[h] = {**v, "revoked": True}
            record("key_revoked", key_id=key_id, summary=f"key {key_id} revoked")
            return True
    return False


LIMITS_DICT = "arc-launch-limits"  # serve_app's: the gateway's per-key counts


def _key_entry(key: str) -> tuple:
    """(hash, entry) of a key named by its id or its name; SystemExit when none or more than one."""
    d = keys_store()
    hits = [(h, v) for h, v in d.items() if key in (v.get("id"), v.get("name"))]
    if len(hits) != 1:
        raise SystemExit(f"{'no' if not hits else 'more than one'} key with id or name {key!r}")
    return hits[0]


def keys_limits(key: str, limits: dict | None = None, by: str | None = None, why: str = "", clear: bool = False) -> dict:
    """Set a key's limits (gateway.LIMITS: requests_per_minute, concurrent_requests, tokens_per_day, usd_per_day,
    usd_per_month; a null removes one), stored with the key in the hash store; the gateway reads them within its key
    cache's 30 s. With no limits given: read them, with the key's counts now. Each change is recorded, with who and
    why. The spend caps count only once the owner has set a price."""
    h, entry = _key_entry(key)
    if limits is None and not clear:
        try:
            import modal
            counts = modal.Dict.from_name(LIMITS_DICT, create_if_missing=True).get(f"limits-state:{entry['id']}")
        except Exception as e:  # noqa: BLE001
            counts = {"unread": f"{type(e).__name__}: {e}"[:200]}
        return {"id": entry["id"], "name": entry.get("name"), "limits": entry.get("limits") or {}, "counts": counts}
    new = {} if clear else G.limits_checked({**(entry.get("limits") or {}), **(limits or {})})
    keys_store()[h] = {**entry, "limits": new}
    record("key_limits", key_id=entry["id"], name=entry.get("name"), limits=new, previous=entry.get("limits") or {},
           by=by, why=why, summary=f"key {entry['id']} ({entry.get('name')}): limits {new or 'none'}"
                                   f"{f' (by {by}: {why})' if by else ''}"[:600])
    return {"id": entry["id"], "name": entry.get("name"), "limits": new}


CAPTURE_MAX_DAYS = 30.0  # the longest a captured prompt or answer is kept


def keys_capture(key: str, enabled: bool, retain_days: float = 7.0, for_hours: float = 24.0, by: str | None = None,
                 why: str = "") -> dict:
    """A key's opt-in to text capture, for debugging (off by default): while on (for `for_hours`), the gateway keeps
    its prompts and answers, each until `retain_days` after it (at most CAPTURE_MAX_DAYS); text_purge removes them
    after. Recorded with who and why."""
    if not 0 < float(retain_days) <= CAPTURE_MAX_DAYS:
        raise ValueError(f"retain_days: more than 0 and at most {CAPTURE_MAX_DAYS:g}")
    if enabled and not 0 < float(for_hours) <= 24 * 30:
        raise ValueError("for_hours: more than 0 and at most 720")
    h, entry = _key_entry(key)
    cap = ({"enabled": True, "retain_days": float(retain_days), "until": time.time() + 3600 * float(for_hours),
            "since": time.time()} if enabled else None)
    keys_store()[h] = {**entry, "capture": cap}
    record("key_capture", key_id=entry["id"], name=entry.get("name"), capture=cap, by=by, why=why,
           summary=f"key {entry['id']} ({entry.get('name')}): text capture "
                   f"{'on for ' + format(for_hours, 'g') + ' h, kept ' + format(retain_days, 'g') + ' days' if enabled else 'off'}"
                   f"{f' (by {by}: {why})' if by else ''}"[:600])
    return {"id": entry["id"], "name": entry.get("name"), "capture": cap}


def text_records(now: float | None = None) -> list[dict]:
    """The captured prompts and answers still within their retention (the gateway volume's text/ files)."""
    import modal
    now = time.time() if now is None else now
    vol = modal.Volume.from_name(GATEWAY_VOLUME)
    out = []
    try:
        entries = list(vol.listdir("/text"))
    except Exception:  # noqa: BLE001 - no text captured yet
        return []
    for e in entries:
        data = b"".join(vol.read_file(e.path))
        out += [r for r in (json.loads(x) for x in data.decode().splitlines() if x.strip())
                if float(r.get("retain_until") or 0) >= now]
    return out


def text_purge(now: float | None = None) -> dict:
    """Remove captured text past its retention from the gateway volume (each file rewritten with what may stay).
    Recorded (text_purged). The retention is the product's promise to the key's owner."""
    import io

    import modal
    now = time.time() if now is None else now
    vol = modal.Volume.from_name(GATEWAY_VOLUME)
    removed = kept = 0
    try:
        entries = list(vol.listdir("/text"))
    except Exception:  # noqa: BLE001
        entries = []
    for e in entries:
        rows = [json.loads(x) for x in b"".join(vol.read_file(e.path)).decode().splitlines() if x.strip()]
        keep = [r for r in rows if float(r.get("retain_until") or 0) >= now]
        if len(keep) == len(rows):
            kept += len(keep)
            continue
        removed, kept = removed + len(rows) - len(keep), kept + len(keep)
        with vol.batch_upload(force=True) as b:
            b.put_file(io.BytesIO("".join(json.dumps(r) + "\n" for r in keep).encode()), e.path)
    record("text_purged", removed=removed, kept=kept, summary=f"captured text past its retention: {removed} removed, "
           f"{kept} kept")
    return {"removed": removed, "kept": kept}


LIMITS_TEST_KEY = "limits-test"  # a key held at 1 request per minute: the roll-out's check that the door enforces limits


def limits_check(url: str, model_name: str | None = None, wait_s: float = 40.0, sleep=time.sleep) -> dict:
    """The door enforces a key's limits, from outside: the limits-test key (made once, limited to 1 request per minute)
    gets its first request answered and its second refused with 429 and code requests_per_minute. Waits out the
    gateway's key cache (30 s) when the limit was just set. Recorded (limits_check)."""
    have = json.loads(KEYS_FILE.read_text()) if KEYS_FILE.exists() else {}
    fresh = LIMITS_TEST_KEY not in have
    if fresh:
        keys_add(LIMITS_TEST_KEY)
    cur = keys_limits(LIMITS_TEST_KEY)
    if (cur.get("limits") or {}).get("requests_per_minute") != 1:
        keys_limits(LIMITS_TEST_KEY, {"requests_per_minute": 1}, by="launch limits_check", why="the roll-out's 429 check")
        if not fresh:
            sleep(wait_s)  # a key the door has cached reads its new limits within 30 s
    key = key_of(LIMITS_TEST_KEY)  # two chat requests in one minute: the first answered, the second refused
    body = {"model": model_name or MODEL, "messages": [{"role": "user", "content": "Say OK."}], "max_tokens": 1,
            "temperature": 0}
    s1, _ = http("POST", f"{url}/v1/chat/completions", key=key, body=body)
    s2, b2 = http("POST", f"{url}/v1/chat/completions", key=key, body=body)
    err = (b2 or {}).get("error") or {} if isinstance(b2, dict) else {}
    out = {"ok": s1 == 200 and s2 == 429 and err.get("code") == "requests_per_minute", "statuses": [s1, s2],
           "refusal": err}
    record("limits_check", url=url, ok=out["ok"], result=out,
           summary=f"limits at the door: {'enforced' if out['ok'] else 'NOT enforced'} (statuses {[s1, s2]}; "
                   f"{err.get('message', '')})"[:600])
    return out


def key_of(name: str) -> str:
    return json.loads(KEYS_FILE.read_text())[name]["key"]


# ---- http -------------------------------------------------------------------------------------------------------------
def http(method: str, url: str, key: str | None = None, body: dict | None = None, timeout: float = 600.0,
         raw: bool = False):
    h = {"Content-Type": "application/json", **({"Authorization": f"Bearer {key}"} if key else {})}
    req = urllib.request.Request(url, data=json.dumps(body).encode() if body is not None else None, headers=h,
                                 method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            data = r.read()
            return r.status, (data.decode() if raw else json.loads(data or b"null"))
    except urllib.error.HTTPError as e:
        data = e.read()
        try:
            return e.code, (data.decode() if raw else json.loads(data or b"null"))
        except ValueError:
            return e.code, data.decode()[:300]


def checks(url: str, key: str, served_model: str | None = None) -> dict:
    """docs/deploy.md's three, for a per-key endpoint: liveness (GET /health 200), auth (GET /v1/models with no key and
    with a wrong key: 401), readiness (/v1/models with a key lists the model, and a one-token greedy completion: 200)."""
    out = {}
    st, b = http("GET", f"{url}/health", timeout=3600)
    out["liveness"] = {"ok": st == 200, "status": st, "body": b}
    s1, _ = http("GET", f"{url}/v1/models")
    s2, _ = http("GET", f"{url}/v1/models", key="sk-arc-not-a-key")
    out["auth"] = {"ok": s1 == 401 and s2 == 401, "no_key": s1, "wrong_key": s2}
    st, b = http("GET", f"{url}/v1/models", key=key)
    ids = [m.get("id") for m in (b or {}).get("data", [])] if isinstance(b, dict) else []
    model = served_model or (ids[0] if ids else None)
    s3, c = http("POST", f"{url}/v1/chat/completions", key=key,
                 body={"model": model, "messages": [{"role": "user", "content": "Say OK."}], "max_tokens": 1,
                       "temperature": 0})
    out["readiness"] = {"ok": st == 200 and bool(ids) and s3 == 200, "models": ids, "completion_status": s3}
    out["ok"] = all(out[k]["ok"] for k in ("liveness", "auth", "readiness"))
    return out


def engine_check(url: str, key: str, rel: dict, wait_s: float = 240.0, every_s: float = 15.0) -> dict:
    """The deployed engine's own read-back (/v1/release, any valid key: resin_worker read_back and the host tier's
    counters, written by the worker in the container) against the release's measured config: every measured switch
    as the engine's process has it (RESIN_RETRACT_RESTORE among them), the tuning table it names loaded from that file,
    and, for a host prefix tier, the tier serving and the container's memory limit at least what was asked for it (the
    scored load's container: usual memory plus the tier). Waits for the tier's first counters (a minute of serving)."""
    m = rel.get("measured_config") or {}
    env = {str(k): str(v) for k, v in (m.get("env") or {}).items()}
    gb = float(m.get("prefix_cache_storage_gb") or 0)
    t0, eng = time.time(), {}
    while True:
        st, b = http("GET", f"{url}/v1/release", key=key)
        eng = ((b or {}).get("engine") or {}) if isinstance(b, dict) else {}
        if (eng.get("read_back") and (not gb or eng.get("host_tier"))) or time.time() - t0 > wait_s:
            break
        time.sleep(every_s)
    rb = eng.get("read_back") or {}
    asked = rb.get("flags_as_asked") or {}
    out = {"switches": {"ok": bool(rb) and all(asked.get(k) is True for k in env),
                        "as_asked": {k: asked.get(k) for k in env}}}
    table = env.get("ARC_MOE_TUNING_TABLE")
    if table:
        t = (rb.get("inkling_experts") or {}).get("tuning_table") or {}
        out["tuning_table"] = {"ok": bool(t.get("path")) and str(t["path"]).endswith(table) and not t.get("error")
                               and bool(t.get("sha256")), "want": table, "read_back": t}
    if gb:
        lim = (eng.get("container_memory") or {}).get("limit_gb")
        want = round(((eng.get("asked_memory_mib") or [0, 0])[1]) / 1024, 1)
        usual = 196608 / 1024  # serve_app's usual limit per GPU, the tier on top (as the scored load's container)
        out["host_tier"] = {"ok": bool(eng.get("host_tier")) and lim is not None and want >= usual + gb
                            and lim >= want - 1,
                            "tier_gb": gb, "container_limit_gb": lim, "asked_limit_gb": want,
                            "counters": eng.get("host_tier")}
    out["ok"] = all(v["ok"] for v in out.values())
    out["waited_s"] = round(time.time() - t0, 1)
    return out


# ---- deploy -----------------------------------------------------------------------------------------------------------
def deploy(version: str, make_current: bool = True) -> dict:
    from arc.gpu_lease import gpu_lease
    rel = json.loads(rel_file(version).read_text())
    if _git("rev-parse", "HEAD") != rel["launcher_commit"] or _git("status", "--porcelain", "--untracked-files=no"):
        raise SystemExit(f"deploy from a clean checkout at the release's launcher commit {rel['launcher_commit'][:12]}")
    engine = Path(rel.get("engine_tree") or ENGINE_TREE)
    if _git("rev-parse", "HEAD", cwd=engine) != rel["engine_commit"]:
        raise SystemExit(f"{engine} is not at the release's engine commit")
    key = key_of("smoke") if KEYS_FILE.exists() and "smoke" in json.loads(KEYS_FILE.read_text()) else None
    if key is None:
        keys_add("smoke")
        key = key_of("smoke")
    record("deploy_started", version=version, summary=f"launch endpoint {version} deploy started")
    # The lease covers every second a container of the app can run: the deploy, the cold start the first request
    # makes, the checks and the smoke test; then the container is stopped (the app stays deployed, scaled to zero)
    with gpu_lease(1, LEASE_LABEL, wait_s=6 * 3600, priority="launch"):
        env = {"ARC_SERVE_GATEWAY": "1", "ARC_SERVE_PRICE": json.dumps(rel["price"])}  # its size: the release's serving fields
        out = R.modal_deploy(rel_file(version), engine, "H200:1", ROOT, env=env)
        if out["rc"] != 0 or not out["url"]:
            record("deploy_failed", version=version, rc=out["rc"], tail=out["tail"][-800:],
                   summary=f"launch endpoint {version}: modal deploy failed (rc {out['rc']})")
            return {"deployed": False, **out}
        waited = wait_ready(out["url"])
        got = {**checks(out["url"], key), "cold_start_s": waited}
        kind = "deploy_ready" if got["ok"] else "deploy_failed"
        record(kind, version=version, url=out["url"], checks=got,
               summary=f"launch endpoint {version} {'ready' if got['ok'] else 'failed its checks'} at {out['url']}")
        res = {"deployed": got["ok"], "url": out["url"], "checks": got}
        if got["ok"]:
            if make_current:  # a swap's private step is never current (its roll-out is); its smoke runs either way
                record("current", version=version, url=out["url"], summary=f"{version} is the launch endpoint")
            sm = smoke(out["url"], "smoke")
            record("smoke", version=version, url=out["url"], ok=sm["ok"], result=sm,
                   summary=f"smoke from outside the container: {'passed' if sm['ok'] else 'failed'}")
            res["smoke"] = sm
            ec = engine_check(out["url"], key, rel)
            record("engine_check", version=version, url=out["url"], ok=ec["ok"], result=ec,
                   summary=f"the deployed engine's read-back against its measured config: "
                           f"{'as measured' if ec['ok'] else 'differs'}")
            res["engine_check"] = ec
        res["wake_ended"] = end_wake(version)  # inside the lease: it is held until Modal lists no container
        return res


def deploy_only(version: str, watch_s: float = 120.0) -> dict:
    """`modal deploy` with no request sent: the app is deployed and scaled to zero, so no container (no GPU) starts."""
    rel = json.loads(rel_file(version).read_text())
    if _git("rev-parse", "HEAD") != rel["launcher_commit"] or _git("status", "--porcelain", "--untracked-files=no"):
        raise SystemExit(f"deploy from a clean checkout at the release's launcher commit {rel['launcher_commit'][:12]}")
    engine = Path(rel.get("engine_tree") or ENGINE_TREE)
    env = {"ARC_SERVE_GATEWAY": "1", "ARC_SERVE_PRICE": json.dumps(rel["price"]),
           "ARC_SERVE_NO_WAKE": "1"}  # min_containers 0 whatever the release's serving fields say
    out = R.modal_deploy(rel_file(version), engine, "H200:1", ROOT, env=env)
    app_id = app_id_of(R.app_for(version)) if out["rc"] == 0 else None
    t0, woke = time.time(), []
    while app_id and time.time() - t0 < watch_s and not woke:  # a container that starts anyway has no lease: stopped
        woke = boxes_of(app_id)
        if not woke:
            time.sleep(10)
    if woke:
        subprocess.run([R.MODAL, "app", "stop", "--yes", app_id], capture_output=True, timeout=120)
    record("deployed_no_wake" if out["rc"] == 0 and not woke else "deploy_failed", version=version, url=out["url"],
           rc=out["rc"], woke=woke, summary=(f"{version} deployed with no container started (no GPU); checks at its "
                                             "first wake") if not woke else
           f"{version}: a container started after a no-wake deploy ({woke}); its app is stopped (it had no GPU lease)")
    return {**out, "woke": woke}


def wait_ready(url: str, timeout_s: float = 2700.0, every_s: float = 15.0) -> float | None:
    """Seconds until GET /health answers 200 (a cold start: Modal answers 503 'no upstreams available' meanwhile), or
    None at the timeout."""
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        st, _ = http("GET", f"{url}/health", timeout=60)
        if st == 200:
            return round(time.time() - t0, 1)
        time.sleep(every_s)
    return None


def containers(app: str) -> list[str]:
    try:
        rows = json.loads(subprocess.run([R.MODAL, "container", "list", "--json"], capture_output=True, text=True,
                                         timeout=120).stdout or "[]")
    except (ValueError, subprocess.SubprocessError, OSError):
        return []
    return [r["container_id"] for r in rows if r.get("app_name") == app]


def end_wake(version: str, wait_s: float = 180.0, every_s: float = 5.0) -> dict:
    """End every container of a release's private app and leave it stopped: `modal app stop` by app id, then wait
    until Modal lists none of its containers. Not `modal container stop`: measured on a CPU Server (2026-12-04 03:49),
    Modal replaced a stopped container in 7 s. Not deployed again: a redeploy of a release whose serving fields keep a
    container warm (min_containers 1) started one, with no lease (rel-3b57079d5ed8: its container came up at 05:36:11,
    five minutes after its 'no wake' redeploy, and ran until 06:41:43; found and stopped then). A stopped app cannot
    wake; deploy it again to test it. Returns what it saw."""
    app = R.app_for(version)
    app_id = app_id_of(app)
    before = boxes_of(app_id) if app_id else []
    if app_id:
        subprocess.run([R.MODAL, "app", "stop", "--yes", app_id], capture_output=True, timeout=120)
    t0, left = time.time(), before
    while app_id and time.time() - t0 < wait_s:
        left = boxes_of(app_id)
        if not left:
            break
        time.sleep(every_s)
    record("wake_ended", version=version, app_id=app_id, containers=before, left=left,
           gone_after_s=round(time.time() - t0, 1), redeployed=False,
           summary=f"{version}: its containers ended (app stopped, {len(before)} container(s), none left after "
                   f"{time.time() - t0:.0f} s); the app stays stopped, so nothing can wake it" if not left else
                   f"{version}: {len(left)} container(s) still listed after its app stop")
    return {"containers": before, "left": left, "redeployed": False}


def stop_containers(app: str) -> list[str]:
    """Stop the app's running containers (it stays deployed and starts one again on the next request)."""
    ids = containers(app)
    for c in ids:
        subprocess.run([R.MODAL, "container", "stop", "--yes", c], capture_output=True, timeout=120)
    return ids


# ---- the warden: the endpoint's container never runs without a GPU lease -------------------------------------------
SERVING_LABEL = "lane-bench-launch-endpoint-serving"


def stable_app(model: str = MODEL) -> str:
    """A launch's name per model: its URL never changes across swaps (arc-inkling-2-mini)."""
    return f"arc-{slug(model)}"[:63]


def app_of(cur: dict | None) -> str | None:
    """The app a current record serves from: its own `app` (a launch's stable name), else its release's."""
    return (cur.get("app") or R.app_for(cur["version"])) if cur else None


def current() -> dict | None:
    """The line's current release (its last `current` record): version and url."""
    recs = [r for r in ledger.read(LINE, R.STREAM) if r.get("kind") == "current"]
    return recs[-1] if recs else None


def app_id_of(app: str) -> str | None:
    rows = json.loads(subprocess.run([R.MODAL, "app", "list", "--json"], capture_output=True, text=True,
                                     timeout=120).stdout or "[]")
    live = [r for r in rows if r.get("description") == app and r.get("state") == "deployed"]
    return live[-1]["app_id"] if live else None


def boxes_of(app_id: str) -> list[str]:
    rows = json.loads(subprocess.run([R.MODAL, "container", "list", "--json"], capture_output=True, text=True,
                                     timeout=120).stdout or "[]")
    return [r["container_id"] for r in rows if r.get("app_id") == app_id]


def warden(reserve_at: str | None = None, poll_s: float = 10.0, grab_s: float = 60.0, once: bool = False,
           reserve: bool = False) -> None:
    """Hold a launch-class GPU lease (the top class) the moment the current endpoint's app (by its app id) has a
    container, and release it when Modal shows none twice in a row; from `reserve_at` (HH:MM, local) hold one for good,
    the standing reservation, so a customer's request never waits on research jobs and never makes a 9th GPU. A
    container that comes up when no lease can be had within `grab_s` is stopped (a refused request, never a 9th GPU)."""
    from arc.gpu_lease import gpu_lease
    held, cm, empty, reserved = None, None, 0, False
    while True:
        cur = current()
        app = app_of(cur)
        app_id = app_id_of(app) if app else None
        boxes = boxes_of(app_id) if app_id else []
        reserve = reserve or reserved or (bool(reserve_at) and time.strftime("%H:%M") >= reserve_at)
        empty = 0 if boxes else empty + 1
        if (boxes or reserve) and held is None:
            cm = gpu_lease(1, SERVING_LABEL, wait_s=grab_s if not reserve else 12 * 3600, poll_s=2, priority="launch")
            try:
                held = cm.__enter__()
                record("endpoint_lease_taken", lease=held, app=app, app_id=app_id, containers=boxes, reserve=reserve,
                       summary=f"GPU lease {held} taken for {app}: " + ("the standing reservation" if reserve else
                                                                       f"container(s) {boxes} running"))
            except TimeoutError:
                cm, held = None, None
                subprocess.run([R.MODAL, "app", "stop", "--yes", app_id], capture_output=True, timeout=120)
                record("endpoint_container_stopped_no_gpu", app=app, app_id=app_id, containers=boxes,
                       summary=f"{app}: a container came up and no GPU lease could be had in {grab_s:.0f} s; its app is "
                               "stopped (a refused request, never a 9th GPU; a stopped Server container is replaced, so "
                               "the app, not the container); deploy it again with launch deploy --no-wake")
        if reserve and held and not reserved:
            reserved = True
            record("endpoint_reserved", lease=held, app=app, summary=f"standing 1-GPU reservation {held} for the endpoint")
        if held and not reserve and empty >= 2:
            cm.__exit__(None, None, None)
            record("endpoint_lease_released", lease=held, app=app, app_id=app_id,
                   summary=f"GPU lease {held} released: {app} has no container (two looks)")
            held, cm = None, None
        if once and held is None and empty >= 2:
            return
        time.sleep(poll_s)


def warden_check(poll_s: float = 10.0, appear_s: float = 2700.0) -> dict:
    """For a planned wake (a check of the live door): queue for a launch-class GPU lease in turn (behind every want
    already waiting), hold it while the current endpoint's container comes up and goes, then release it. The wake is
    started by the caller once the endpoint_lease_taken record of this lease is written."""
    from arc.gpu_lease import gpu_lease
    cur = current()
    app = app_of(cur)
    cm = gpu_lease(1, SERVING_LABEL, wait_s=6 * 3600, poll_s=5, priority="launch")
    held = cm.__enter__()
    record("endpoint_lease_taken", lease=held, app=app, reserve=False, planned_wake=True,
           summary=f"GPU lease {held} taken in turn for a planned wake of {app} (a check of the live door)")
    seen, empty, t0 = False, 0, time.time()
    try:
        while True:
            app_id = app_id_of(app)
            boxes = boxes_of(app_id) if app_id else []
            seen, empty = seen or bool(boxes), (0 if boxes else empty + 1)
            if (seen and empty >= 2) or (not seen and time.time() - t0 > appear_s):
                break
            time.sleep(poll_s)
    finally:
        cm.__exit__(None, None, None)
        record("endpoint_lease_released", lease=held, app=app, seen_container=seen,
               summary=f"GPU lease {held} released: {app}'s planned wake is over "
                       f"({'its container came and went' if seen else 'no container came'})")
    return {"lease": held, "seen_container": seen}


# ---- swap: a new setting on the endpoint, one command ---------------------------------------------------------------
def suite_verdict(commit: str) -> dict:
    """The full suite of a launcher commit as infra.suite_modal recorded it (logs/suite_modal/<commit>/summary.json)."""
    f = ledger.ROOT / "logs" / "suite_modal" / commit[:8] / "summary.json"
    try:
        d = json.loads(f.read_text())
    except (OSError, ValueError):
        return {"ok": None, "file": str(f), "why": "no suite on record for this commit"}
    return {"ok": bool(d.get("ok")) and d.get("commit", "").startswith(commit[:8]), "file": str(f),
            "totals": d.get("totals"), "why": None if d.get("ok") else "its suite did not pass"}


REFRESH_SAME = ("setting", "engine_commit", "measured_engine_commit", "measured_config", "measured_job")


def open_quality_alerts(version: str) -> list[dict]:
    """The quality alerts on record for a release (the line's alerts stream, scope release:<version>), cited by sha."""
    path = ledger._path(LINE, "alerts")
    if not path.exists():
        return []
    rows = [json.loads(ln) for ln in path.read_text().splitlines() if ln.strip()]
    resolved = {str(r["rec"].get("resolves"))[:12] for r in rows if r["rec"].get("kind") == "quality_alert_resolved"}
    out = []
    for n, row in enumerate(rows, 1):
        r = row["rec"]
        if (r.get("kind") == "quality_alert" and r.get("scope") == f"release:{version}"
                and row["sha"][:12] not in resolved):
            out.append({"sha": row["sha"][:12], "record": f"runs/{LINE}/ledger/alerts.jsonl record {n}",
                        "t": r.get("t"), "level": r.get("level"), "title": r.get("title")})
    return out


def fix_refusal(new: dict, cur_rel: dict | None, private: dict, alert: str, open_alerts: list[dict]) -> str | None:
    """Why an engine fix may not roll: it must be the same setting with the same switches and config on another
    engine whose quality gate passed (build's fix_gate_engine), name an open quality alert on the release now serving
    (by its sha), and the endpoint must be private."""
    if not cur_rel:
        return "no release serves"
    if not private.get("ok"):
        return f"a fix of a release the launch rule would refuse is for a private endpoint only: {private.get('why')}"
    if not alert or not any(a["sha"].startswith(str(alert)[:12]) for a in open_alerts):
        return (f"a fix resolves an open quality alert on {cur_rel.get('version')}; {alert!r} is not one "
                f"(open: {[a['sha'] for a in open_alerts] or 'none'})")
    if new.get("engine_commit") == cur_rel.get("engine_commit"):
        return "a fix changes the engine; this release runs the engine already serving"
    differs = [k for k in ("setting", "measured_config", "measured_job") if new.get(k) != cur_rel.get(k)]
    if differs:
        return f"a fix changes the engine only; this release differs in {', '.join(differs)}"
    if not new.get("fix_gate_engine"):
        return f"no passed quality gate of {new.get('setting')!r} on engine {str(new.get('engine_commit'))[:12]}"
    return None


def refresh_refusal(new: dict, cur_rel: dict | None, private: dict) -> str | None:
    """Why a launcher-only refresh of the serving release may not run: it must be the same setting on the same engine,
    config, measured job and identity record (only the launcher differs), and the endpoint must be private."""
    if not cur_rel:
        return "no release serves"
    differs = [k for k in REFRESH_SAME if new.get(k) != cur_rel.get(k)]
    if (new.get("identity") or {}).get("commit") != (cur_rel.get("identity") or {}).get("commit"):
        differs.append("identity")
    if differs:
        return f"a refresh changes the launcher only; this release differs in {', '.join(differs)}"
    if not private.get("ok"):
        return f"a refresh of a release the launch rule would refuse is for a private endpoint only: {private.get('why')}"
    return None


def _fix_record(rel: dict, prev: dict, rolled: dict) -> str:
    """The record of a done engine fix (kind fix), and the quality alert it resolves marked so in the line's alerts
    stream (kind quality_alert_resolved: the alert's sha, the release and engine that resolve it)."""
    rule, res = rel.get("launch_rule") or {}, rel.get("resolves") or {}
    ledger.append(LINE, "alerts", {"kind": "quality_alert_resolved", "resolves": res.get("sha"), "scope":
                                   f"release:{prev.get('version')}", "by_release": rel["version"],
                                   "engine_commit": rel.get("engine_commit"), "gate_engine": rel.get("fix_gate_engine"),
                                   "summary": f"resolved by {rel['version']} (engine {str(rel.get('engine_commit'))[:8]}, "
                                              f"its quality gate passed on it): {res.get('title')}"[:600]})
    return record("fix", version=rel["version"], previous=prev.get("version"), setting=rel.get("setting"),
                  engine_commit=rel.get("engine_commit"), previous_engine=rel.get("measured_engine_commit"),
                  gate_engine=rel.get("fix_gate_engine"), resolves=res,
                  launch_rule={k: rule.get(k) for k in ("launchable", "swappable", "status", "why", "loads", "missing")},
                  quality_alerts=rel.get("quality_alerts") or [], checks=rolled.get("checks"), url=rolled.get("url"),
                  summary=f"fix: {rel['version']} replaces {prev.get('version')} on engine "
                          f"{str(rel.get('engine_commit'))[:8]} (quality gate passed on it), resolving alert "
                          f"{res.get('sha')}; not a launch candidate: {rule.get('why')}"[:900])


def _refresh_record(rel: dict, prev: dict, rolled: dict) -> str:
    """The record of a done refresh (kind refresh): what serves now and before, the launcher that changed, today's launch
    rule's verdict on the setting (attached as it is: a failing one stays failing), the release's open quality alerts,
    and the roll-out's checks."""
    rule = rel.get("launch_rule") or {}
    return record("refresh", version=rel["version"], previous=prev.get("version"), setting=rel.get("setting"),
                  engine_commit=rel.get("engine_commit"), launcher_commit=rel.get("launcher_commit"),
                  launch_rule={k: rule.get(k) for k in ("launchable", "swappable", "status", "why", "loads", "missing")},
                  quality_alerts=rel.get("quality_alerts") or [], checks=rolled.get("checks"), url=rolled.get("url"),
                  summary=f"refresh: {rel['version']} replaces {prev.get('version')} (launcher "
                          f"{str(rel.get('launcher_commit'))[:8]} only; same setting, engine, config and identity); "
                          f"not a launch candidate: {rule.get('why')}; open quality alerts: "
                          f"{', '.join(a['sha'] for a in rel.get('quality_alerts') or []) or 'none'}"[:900])


def swap(setting: str, job: Path, engine_tree: Path, registry: Path | None = None, identity: Path | None = None,
         request: str | None = None, stop_first: bool = False, fallback: str | None = None,
         refresh: bool = False, fix_alert: str | None = None) -> dict:
    """Build the setting's release (refused unless its gate has passed and the job measured it on that engine), deploy
    it with its checks and its own smoke test, and only then make it current, stop the previous release's app and
    write the endpoint record. The previous release stays current if any step fails. `refresh`: a launcher-only re-roll
    of the release serving now (refresh_refusal), allowed while the endpoint is private even when today's launch rule
    would refuse a swap to it; recorded as a refresh, with that verdict, and never marked a launch candidate.
    `fix_alert`: an engine fix of the release serving now (fix_refusal): another engine whose quality gate the setting
    passed, the same switches and config, resolving the open quality alert of that sha; private endpoint only; recorded
    as a fix with the launch rule's verdict and the alert resolved, never a candidate, no claim."""
    if refresh and fix_alert:
        raise SystemExit("a roll is a refresh or a fix, not both")
    prev = current()
    rel = (build(setting, job, engine_tree, registry, identity, fix=True) if fix_alert else
           build(setting, job, engine_tree, registry, identity) if (registry or identity)
           else build(setting, job, engine_tree))
    if fix_alert:
        cur_rel = json.loads(rel_file(prev["version"]).read_text()) if prev and rel_file(prev["version"]).exists() else None
        alerts = open_quality_alerts(prev["version"]) if prev else []
        why = fix_refusal(rel, cur_rel, private_now({**rel, "launchable": False}), fix_alert, alerts)
        if why:
            record("swap_refused", setting=setting, version=rel["version"], fix=True, alert=fix_alert, request=request,
                   summary=f"fix refused: {why}"[:600])
            raise SystemExit(f"fix refused: {why}")
        resolves = next(a for a in alerts if a["sha"].startswith(str(fix_alert)[:12]))
        record("fix_started", setting=setting, version=rel["version"], previous=prev["version"],
               engine_commit=rel["engine_commit"], gate_engine=rel["fix_gate_engine"], resolves=resolves,
               launch_rule=rel["launch_rule"], summary=f"fix of {prev['version']} as {rel['version']}: engine "
               f"{rel['engine_commit'][:8]} (its gate passed) for alert {resolves['sha']}; today's launch rule: "
               f"{rel['launch_rule'].get('why')}"[:600])
        rel = {**rel, "launchable": False, "serving": cur_rel.get("serving") or rel.get("serving"),
               "fix_of": prev["version"], "resolves": resolves, "quality_alerts": alerts}
    elif refresh:
        cur_rel = json.loads(rel_file(prev["version"]).read_text()) if prev and rel_file(prev["version"]).exists() else None
        why = refresh_refusal(rel, cur_rel, private_now({**rel, "launchable": False}))
        if why:
            record("swap_refused", setting=setting, version=rel["version"], refresh=True, request=request,
                   summary=f"refresh refused: {why}"[:600])
            raise SystemExit(f"refresh refused: {why}")
        alerts = open_quality_alerts(prev["version"])
        record("refresh_started", setting=setting, version=rel["version"], previous=prev["version"],
               launcher_commit=rel["launcher_commit"], launch_rule=rel["launch_rule"], quality_alerts=alerts,
               summary=f"refresh of {prev['version']} as {rel['version']} (launcher {rel['launcher_commit'][:8]} only; "
                       f"today's launch rule: {rel['launch_rule'].get('why')})"[:600])
        # what serves does not change: the serving release's size, never a launch candidate, no claim
        rel = {**rel, "launchable": False, "serving": cur_rel.get("serving") or rel.get("serving"),
               "refresh_of": prev["version"], "quality_alerts": alerts}
    elif not (rel.get("launch_rule") or {}).get("swappable", rel["launchable"]):
        record("swap_refused", setting=setting, version=rel["version"], launch_rule=rel["launch_rule"], request=request,
               summary=f"swap to {setting} refused: {rel['launch_rule']['why']}"[:600])
        raise SystemExit(f"swap to {setting} refused: {rel['launch_rule']['why']}")
    suite = rel["deploys_from"]["suite"]
    if not suite.get("ok"):  # the gateway and serving code a customer meets must have passed the whole suite
        record("swap_refused", setting=setting, version=rel["version"], suite=suite, request=request,
               summary=f"swap to {setting} refused: launcher {rel['launcher_commit'][:8]}: {suite['why']}")
        raise SystemExit(f"swap to {setting} refused: launcher {rel['launcher_commit'][:8]}: {suite['why']}")
    f = rel_file(rel["version"])
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps(rel, indent=1, sort_keys=True, default=str) + "\n")
    record("release_built", **{k: rel[k] for k in ("version", "engine_commit", "setting", "launcher_commit",
                                                   "checkpoint_revision", "source", "price", "launchable", "launch_rule")},
           summary=f"release {rel['version']}: {rel['source']}"[:600])
    if stop_first:  # no spare GPU: the private endpoint's own container is replaced (refused unless it is private)
        priv = private_now(rel)
        if not priv["ok"]:
            record("swap_refused", setting=setting, version=rel["version"], request=request, private=priv,
                   summary=f"stop-first swap to {setting} refused: {priv['why']}"[:600])
            raise SystemExit(f"stop-first swap to {setting} refused: {priv['why']}")
        rolled = stop_first_roll(rel["version"], ROOT, Path(engine_tree), request=request,
                                 fallback=fallback or (prev or {}).get("version"))
        rolled["private"] = priv
        if not rolled.get("ok"):
            fbv = fallback or (prev or {}).get("version")
            fb = rolled.get("fallback")
            record("swap_failed", version=rel["version"], previous=(prev or {}).get("version"), request=request,
                   roll_out=rolled, summary=f"stop-first swap to {setting} ({rel['version']}) failed; " + (
                       f"rolled back to {fbv}" if fb and fb.get("ok") else
                       f"the fallback {fbv} did not come up either" if fb else "no fallback"))
            return {"swapped": False, "roll_out": rolled}
        if prev and prev.get("version") != rel["version"]:
            record("release_stopped", version=prev["version"], request=request,
                   summary=f"{prev['version']} replaced under {rolled['app']} by {rel['version']} ({setting}), "
                           "stop-first; its artifact stays")
        rule = rel["launch_rule"]
        mark(rel["version"], bool(rule.get("launchable", rel["launchable"])), rule_note(rule),
             by="launch rule (gate passed, and at or above vLLM at every load of the sweep)", public_claim=claim(rule))
        endpoint_record(rel, rolled["url"], app=rolled["app"])
        if refresh:
            _refresh_record(rel, prev, rolled)
        if fix_alert:
            _fix_record(rel, prev, rolled)
        return {"swapped": True, "roll_out": rolled}
    out = deploy(rel["version"], make_current=False)  # under its own private name first: its checks and smoke pass before any customer sees it
    if not (out.get("deployed") and (out.get("smoke") or {}).get("ok") and (out.get("engine_check") or {}).get("ok")):
        record("swap_failed", version=rel["version"], previous=(prev or {}).get("version"), request=request,
               summary=f"swap to {setting} ({rel['version']}) failed; {(prev or {}).get('version')} stays current")
        return {"swapped": False, **out}
    rolled = roll_out(rel["version"])
    if not rolled.get("ok"):
        record("swap_failed", version=rel["version"], previous=(prev or {}).get("version"), roll_out=rolled, request=request,
               summary=f"swap to {setting} ({rel['version']}): the roll-out under {rolled.get('app')} failed")
        return {"swapped": False, **out, "roll_out": rolled}
    subprocess.run([R.MODAL, "app", "stop", "--yes", R.app_for(rel["version"])], capture_output=True, timeout=120)
    if prev and prev.get("version") != rel["version"]:
        record("release_stopped", version=prev["version"], summary=f"{prev['version']} replaced under "
               f"{rolled['app']} by {rel['version']} ({setting}); requests in flight finished on it; its artifact stays")
    rule = rel["launch_rule"]
    mark(rel["version"], bool(rule.get("launchable", rel["launchable"])), rule_note(rule),
         by="launch rule (gate passed, and at or above vLLM at every load of the sweep)", public_claim=claim(rule))
    endpoint_record(rel, rolled["url"], app=rolled["app"])
    if refresh:
        _refresh_record(rel, prev, rolled)
    if fix_alert:
        _fix_record(rel, prev, rolled)
    return {"swapped": True, **out, "roll_out": rolled}


TREES = ledger.ROOT.parent / "autoresearch-claude-launch-trees"  # detached worktrees a rollback or a request serves from


def tree_at(commit: str) -> Path:
    """A detached worktree at `commit` (made once, never moved): the launcher or engine a release names."""
    d = TREES / commit[:12]
    if not d.exists():
        d.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "-C", str(ledger.ROOT), "worktree", "add", "--detach", str(d), commit], check=True,
                       capture_output=True, timeout=600)
    if _git("rev-parse", "HEAD", cwd=d) != commit or _git("status", "--porcelain", "--untracked-files=no", cwd=d):
        raise SystemExit(f"{d} is not a clean tree at {commit[:12]}")
    return d


def served_before(model: str = MODEL) -> list[str]:
    """The versions that were current under the stable name, oldest first (each once, by its last time)."""
    seen = [r["version"] for r in ledger.read(LINE, R.STREAM) if r.get("kind") == "current" and r.get("rolled_out")
            and r.get("app") == stable_app(model)]
    return list(dict.fromkeys(reversed(seen)))[::-1]


def rollback(version: str, request: str | None = None, model: str = MODEL) -> dict:
    """Serve an earlier release again under the stable name, blue/green: its own release.json (its artifact stayed; the
    version id is its whole identity, so nothing is rebuilt), rolled out by its own launcher commit on its own engine
    commit (detached worktrees), with that launcher's roll-out checks. Refused unless it was current before and is not
    now. Then the previous release is recorded stopped, the launch status marked by today's rule, the endpoint recorded."""
    prev = current()
    why = (f"{version} never served under {stable_app(model)}" if version not in served_before(model) else
           f"{version} is current already" if prev and prev.get("version") == version else None)
    rel = json.loads(rel_file(version).read_text()) if not why and rel_file(version).exists() else None
    if not why and rel is None:
        why = f"{version} has no release record ({rel_file(version)})"
    if why:
        record("swap_refused", version=version, request=request, rollback=True, summary=f"rollback refused: {why}")
        return {"swapped": False, "why": why}
    launcher, engine = tree_at(rel["launcher_commit"]), tree_at(rel["engine_commit"])
    record("rollback_started", version=version, request=request, previous=(prev or {}).get("version"),
           launcher=str(launcher), engine_tree=str(engine),
           summary=f"rollback to {version} from launcher {rel['launcher_commit'][:8]} on engine {rel['engine_commit'][:8]}")
    # the release's own launcher rolls it out; its engine_tree is the worktree at its engine commit
    copy = ledger.ROOT / "state" / "rollback" / f"{version}.release.json"  # the same record, its engine_tree the worktree
    copy.parent.mkdir(parents=True, exist_ok=True)
    copy.write_text(json.dumps({**rel, "engine_tree": str(engine)}, indent=1, sort_keys=True, default=str) + "\n")
    code = ("import json, sys; from pathlib import Path; from infra.launcher import launch as L; "
            "own = L.rel_file; L.rel_file = lambda v: Path(sys.argv[2]) if v == sys.argv[1] else own(v); "
            "print('ROLLED' + json.dumps(L.roll_out(sys.argv[1]), default=str))")
    p = subprocess.run([sys.executable, "-c", code, version, str(copy)], cwd=launcher,
                       capture_output=True, text=True, timeout=4 * 3600)
    out = next((json.loads(ln[6:]) for ln in p.stdout.splitlines() if ln.startswith("ROLLED")), None)
    if not (out and out.get("ok")):
        record("swap_failed", version=version, request=request, rollback=True, previous=(prev or {}).get("version"),
               roll_out=out, tail=(p.stderr or "")[-1500:],
               summary=f"rollback to {version} failed; {(prev or {}).get('version')} stays current")
        return {"swapped": False, "roll_out": out}
    if prev and prev.get("version") != version:
        record("release_stopped", version=prev["version"], request=request,
               summary=f"{prev['version']} replaced under {out['app']} by {version} (a rollback); requests in flight "
                       "finished on it; its artifact stays")
    rule = rel.get("launch_rule") or {}
    try:  # the launch status by today's rule, from the release's own measured load
        res = next(r for c, r in load_records("resin", model) if r.get("app_id") == (rel.get("measured_app_id") or
                   str((rule.get("ours") or {}).get("record", "")).split("app ")[-1].rstrip(")")))
        rule = launch_rule(res, registry_gate(model, rel["setting"]) or rel.get("gate"), model, rel["setting"])
    except (StopIteration, KeyError):
        pass
    mark(version, bool(rule.get("launchable")), rule_note(rule) if rule else "rolled back",
         by=f"rollback{f' (request {request[:12]})' if request else ''}", public_claim=claim(rule) if rule else None)
    endpoint_record(rel, out["url"], app=out["app"])
    return {"swapped": True, "roll_out": out}


def _app_of_result(f: Path) -> str | None:
    try:
        d = json.loads(f.read_text())
    except (OSError, ValueError):
        return None
    return d.get("app_id") if isinstance(d, dict) else None


def resolve_setting(setting: str, model: str = MODEL) -> dict:
    """What a hand swap is given, found for a setting: its latest valid fixed-benchmark load of ours (the job's
    result.json, by its app id, in any checkout's runs), the engine it measured, and an identity record showing a later
    commit of it bit-identical (the guarded engines), whose commit then serves; the gate from main's registry."""
    loads = [r for c, r in load_records("resin", model) if (r.get("named_setting") or {}).get("name") == setting]
    if not loads:
        raise SystemExit(f"{setting}: no valid fixed-benchmark load of ours on record")
    app_id = loads[-1].get("app_id")
    job = next((f for f in sorted(ledger.ROOT.parent.glob("autoresearch-claude*/runs/fixedbench-*/jobs/*/result.json"))
                if _app_of_result(f) == app_id), None)
    if job is None:
        raise SystemExit(f"{setting}: the job result of its load (app {app_id}) is in no checkout's runs")
    res = json.loads(job.read_text())
    code = res.get("code") or {}
    measured = (code.get("engine") or code.get("code") or {}).get("commit") or Path(str(res.get("resin_src"))).name
    ident = None
    for f in sorted(ledger.ROOT.glob("runs/*/*identity*.json"), key=lambda f: f.stat().st_mtime):
        try:
            d = json.loads(f.read_text())
        except ValueError:
            continue
        if d.get("bit_identical") and str(d.get("base_commit")) == measured and len(str(d.get("commit") or "")) == 40:
            ident = (f, d["commit"])
    return {"job": job, "measured_engine": measured, "engine_tree": tree_at(ident[1] if ident else measured),
            "identity": ident[0] if ident else None, "registry": ledger.ROOT}


def requests(poll_s: float = 30.0, once: bool = False) -> None:
    """Carry out the swap and rollback requests the app's Deployments screen records (swap_requested {setting},
    rollback_requested {version}), oldest first, one at a time: request_taken, the swap or rollback (its outcome records
    cite the request), request_done. A request is taken once: its record's sha is its id."""
    path = ledger._path(LINE, R.STREAM)
    while True:
        rows = [json.loads(ln) for ln in path.read_text().splitlines() if ln.strip()] if path.exists() else []
        taken = {r["rec"].get("request") for r in rows if r["rec"].get("kind") == "request_taken"}
        todo = [r for r in rows if r["rec"].get("kind") in ("swap_requested", "rollback_requested")
                and r["sha"] not in taken]
        if todo:
            row = todo[0]
            req, sha = row["rec"], row["sha"]
            record("request_taken", request=sha, request_kind=req["kind"], by=req.get("by"),
                   summary=f"{req['kind']} by {req.get('by')} taken: {req.get('setting') or req.get('version')}")
            try:
                if req["kind"] == "rollback_requested":
                    out = rollback(req["version"], request=sha)
                else:
                    r = resolve_setting(req["setting"])
                    out = swap(req["setting"], r["job"], r["engine_tree"], r["registry"], r["identity"], request=sha)
            except SystemExit as e:  # a refusal: said, with the request
                record("swap_refused", request=sha, setting=req.get("setting"), version=req.get("version"),
                       summary=f"{req['kind']} refused: {e}"[:600])
                out = {"swapped": False, "why": str(e)}
            record("request_done", request=sha, swapped=bool(out.get("swapped")),
                   summary=f"{req['kind']} {'done' if out.get('swapped') else 'not done'}")
            continue
        if once:
            return
        time.sleep(poll_s)


def public_url(app: str, cur: dict | None = None) -> str:
    """The stable app's address as its users reach it (for the landing page's links): the current record's URL when it
    is that app's, else Modal's answer for the app, else "" (the page then links relatively)."""
    if cur and cur.get("app") == app and cur.get("url"):
        return str(cur["url"])
    return R.server_url(app) or ""


PRIVATE_KEYS = ("owner", "smoke", "canary", "autoscaler", "replica")  # a private endpoint's keys: the owner's, the smoke test's, and the
#                                              internal key a canary's door is reached with
PUBLIC_NEEDS = ("before the endpoint is shared publicly, every roll-out is blue/green with a spare GPU: stop-first rolls "
                "(a few minutes of 503) are for the private endpoint only (the lead, 2026-12-04 05:4x)")


def status_of(version: str | None) -> dict:
    """A release's launch status as marked (launch.py mark), or {}."""
    try:
        import modal
        return modal.Dict.from_name(PRICE_DICT, create_if_missing=True).get(f"status:{version}") or {}
    except Exception:  # noqa: BLE001 - no status read: the caller refuses
        return {"unread": True}


def private_now(rel: dict, hours: float = 1.0) -> dict:
    """Whether the endpoint may be rolled stop-first: the new release is no launch candidate, the current one is not
    marked one, and the gateway's metering shows only the owner's and the smoke keys in the last `hours`."""
    from datetime import datetime
    cur = current() or {}
    why = []
    if rel.get("launchable") or (rel.get("launch_rule") or {}).get("launchable"):
        why.append(f"{rel.get('version')} is a launch candidate")
    st = status_of(cur.get("version")) if cur else {}
    if st.get("unread"):
        why.append(f"the launch status of {cur.get('version')} could not be read")
    elif st.get("launch_candidate"):
        why.append(f"{cur.get('version')} is marked a launch candidate")
    try:
        cutoff = time.time() - hours * 3600
        recent = [r for r in usage_records()
                  if datetime.strptime(r["t"], "%Y-%m-%dT%H:%M:%S%z").timestamp() >= cutoff]
        others = sorted({str(r.get("key_name")) for r in recent} - set(PRIVATE_KEYS))
    except Exception as e:  # noqa: BLE001 - unread metering is not private
        recent, others = [], None
        why.append(f"the gateway's metering could not be read: {type(e).__name__}: {e}"[:200])
    if others:
        why.append(f"keys other than {' and '.join(PRIVATE_KEYS)} were used in the last {hours:g} h: {others}")
    return {"ok": not why, "why": "; ".join(why), "requests_last_hour": len(recent), "other_keys": others}


def stop_first_roll(version: str, launcher: Path | None = None, engine: Path | None = None, request: str | None = None,
                    fallback: str | None = None, model: str = MODEL, wait_s: float = 2700.0,
                    every_s: float = 15.0) -> dict:
    """Roll a release onto the stable name on the endpoint's own reserved GPU, for a private endpoint with no spare
    GPU: stop the stable app (its container ends), deploy the release under the stable name from its own launcher
    commit on its own engine commit (`launcher`/`engine`, else this checkout and its engine_tree), and once /health
    names it, run the checks, the engine's read-back and the smoke on the stable URL. A few minutes of 503 in between,
    recorded. On any failure, `fallback` (a version that served before) is rolled back the same way."""
    rel = json.loads(rel_file(version).read_text())
    app = stable_app(model)
    launcher = Path(launcher or ROOT)
    engine = Path(engine or rel.get("engine_tree") or ENGINE_TREE)
    for tree, want in ((launcher, rel["launcher_commit"]), (engine, rel["engine_commit"])):
        if _git("rev-parse", "HEAD", cwd=tree) != want or _git("status", "--porcelain", "--untracked-files=no", cwd=tree):
            raise SystemExit(f"stop-first roll of {version}: {tree} is not a clean tree at {want[:12]}")
    prev = current()
    t0 = time.time()
    record("stop_first_started", version=version, previous=(prev or {}).get("version"), request=request, app=app,
           fallback=fallback, summary=f"stop-first roll of {version} under {app} on the endpoint's reserved GPU (a "
                                      f"private endpoint, no spare GPU): its URL answers 503 until the new one is up")
    app_id = app_id_of(app)
    if app_id:
        subprocess.run([R.MODAL, "app", "stop", "--yes", app_id], capture_output=True, timeout=120)
        t1 = time.time()
        while boxes_of(app_id) and time.time() - t1 < 300:  # never two containers: the old one is gone first
            time.sleep(5)
    stopped_s = round(time.time() - t0, 1)
    copy = ledger.ROOT / "state" / "rollback" / f"{version}.release.json"  # the same record; engine_tree the tree used
    copy.parent.mkdir(parents=True, exist_ok=True)
    copy.write_text(json.dumps({**rel, "engine_tree": str(engine)}, indent=1, sort_keys=True, default=str) + "\n")
    out = R.modal_deploy(copy, engine, "H200:1", launcher,
                         env={"ARC_SERVE_GATEWAY": "1", "ARC_SERVE_PRICE": json.dumps(rel["price"]), "ARC_SERVE_APP": app,
                              "ARC_SERVE_PUBLIC_URL": public_url(app, prev)})
    url = out.get("url") or R.server_url(app)
    res = {"ok": False, "app": app, "url": url, "stopped_s": stopped_s, "deploy_rc": out.get("rc"), "stop_first": True}
    if out.get("rc") == 0 and url:
        seen, t2 = None, time.time()
        while time.time() - t2 < wait_s:
            st, b = http("GET", f"{url}/health", timeout=60)
            seen = (b or {}).get("version") if isinstance(b, dict) and st == 200 else None
            if seen == version:
                break
            time.sleep(every_s)
        res["up_after_s"] = round(time.time() - t0, 1)  # the outage: from the stop until /health names the release
        if seen == version:
            key = key_of("smoke")
            res["checks"] = checks(url, key)
            res["engine_check"] = engine_check(url, key, rel)
            res["smoke"] = smoke(url, "smoke")
            res["ok"] = bool(res["checks"]["ok"] and res["engine_check"]["ok"] and res["smoke"]["ok"])
        else:
            res["why"] = f"/health never named {version} in {wait_s:.0f} s (last {seen})"
    else:
        res["why"] = f"deploy under {app} failed (rc {out.get('rc')}): {(out.get('tail') or '')[-400:]}"
    if res["ok"]:
        record("current", version=version, url=url, app=app, rolled_out=True, stop_first=True, request=request,
               checks=res["checks"], engine_check=res["engine_check"], smoke=res["smoke"],
               outage_s=res["up_after_s"], summary=f"{version} is the launch endpoint under {app} (stable URL), rolled "
                                                   f"stop-first: no answer for {res['up_after_s']:.0f} s")
        return res
    record("stop_first_failed", version=version, request=request, result=res,
           summary=f"stop-first roll of {version} failed: {res.get('why') or 'checks, read-back or smoke failed'}"[:600])
    if fallback and fallback != version:
        fb = json.loads(rel_file(fallback).read_text())
        res["fallback"] = stop_first_roll(fallback, tree_at(fb["launcher_commit"]), tree_at(fb["engine_commit"]),
                                          request=request, fallback=None, model=model)
    return res


# ---- replica autoscaling (infra/launcher/autoscale.py: the design, the policy, the router) -----------------------
AUTOSCALER_KEY, REPLICA_KEY = "autoscaler", "replica"  # internal: the router's load; the stable door to a replica
REPLICA_LABEL = "lane-bench-launch-endpoint-replica"


def _internal_key(name: str) -> str:
    have = json.loads(KEYS_FILE.read_text()) if KEYS_FILE.exists() else {}
    if name not in have:
        keys_add(name)
    return key_of(name)


def autoscale_set(min_replicas: int, max_replicas: int, target_ttft_p90_s: float, by: str | None = None, why: str = "",
                  model: str = MODEL, **knobs) -> dict:
    """The operator's autoscaling policy for the endpoint (the price Dict's "autoscale:<stable app>"), checked and
    recorded; the capacity comes from the serving release's sweep at each pass."""
    import modal

    from infra.launcher import autoscale as A
    conf = {"min_replicas": int(min_replicas), "max_replicas": int(max_replicas),
            "target_ttft_p90_s": float(target_ttft_p90_s), **knobs}
    A.Policy(**{k: v for k, v in conf.items() if k != "target_ttft_p90_s"})  # raises ValueError when it does not hold
    if conf["target_ttft_p90_s"] <= 0:
        raise ValueError("target_ttft_p90_s: a positive number of seconds")
    modal.Dict.from_name(PRICE_DICT, create_if_missing=True)[f"autoscale:{stable_app(model)}"] = conf
    record("autoscale_policy", policy=conf, by=by, why=why, summary=f"autoscaling: {conf['min_replicas']} to "
           f"{conf['max_replicas']} replicas, TTFT p90 target {conf['target_ttft_p90_s']:g} s"
           f"{f' (by {by}: {why})' if by else ''}")
    return conf


def autoscale_conf(model: str = MODEL) -> dict | None:
    import modal
    return modal.Dict.from_name(PRICE_DICT, create_if_missing=True).get(f"autoscale:{stable_app(model)}")


def pool_get(model: str = MODEL) -> list[dict]:
    import modal
    return list(modal.Dict.from_name(PRICE_DICT, create_if_missing=True).get(f"replicas:{stable_app(model)}") or [])


def pool_set(pool: list[dict], model: str = MODEL) -> None:
    import modal
    modal.Dict.from_name(PRICE_DICT, create_if_missing=True)[f"replicas:{stable_app(model)}"] = pool


def release_capacity(rel: dict, target_ttft_p90_s: float, model: str = MODEL) -> dict:
    """The release's capacity per replica from its setting's sweep (autoscale.capacity)."""
    from infra.launcher import autoscale as A
    pts = [r["points"][0] for c, r in load_records("resin", model)
           if (r.get("named_setting") or {}).get("name") == rel.get("setting")]
    return A.capacity(pts, target_ttft_p90_s)


def scale_up(rel: dict, name: str, lease_wait_s: float, model: str = MODEL, clock=time.time) -> dict | None:
    """One more replica: its launch-class lease within `lease_wait_s` (else refused and recorded: never over the cap),
    handed to a keeper; the release deployed warm as <stable>-<name>; its cold start measured; checked and smoked;
    then into the pool. None when refused or failed."""
    from arc import remote_end
    from arc.gpu_lease import gpu_lease
    app = f"{stable_app(model)}-{name}"[:63]
    cm = gpu_lease(1, REPLICA_LABEL, wait_s=lease_wait_s, priority="launch")
    try:
        lease = cm.__enter__()
    except TimeoutError:
        record("scale_refused", replica=name, app=app, lease_wait_s=lease_wait_s,
               summary=f"scale-up to {name} refused: no GPU lease within {lease_wait_s:.0f} s (the 8-GPU cap holds)")
        return None
    rec = ledger.ROOT / "runs" / LINE / "replicas" / f"{app}-{time.strftime('%Y%m%d-%H%M%S')}.apps.jsonl"
    rec.parent.mkdir(parents=True, exist_ok=True)
    remote_end.keep(lease, 1, REPLICA_LABEL, app, rec, None)  # held until Modal shows the app ended, whatever happens here
    t0 = clock()
    engine = Path(rel.get("engine_tree") or ENGINE_TREE)
    out = R.modal_deploy(rel_file(rel["version"]), engine, "H200:1", ROOT,
                         env={"ARC_SERVE_GATEWAY": "1", "ARC_SERVE_PRICE": json.dumps(rel["price"]), "ARC_SERVE_APP": app})
    url = out.get("url") or R.server_url(app)
    ok, res = False, {"rc": out.get("rc")}
    if out.get("rc") == 0 and url and wait_ready(url) is not None:
        res["cold_start_s"] = round(clock() - t0, 1)
        remote_end.note_event(rec, "started", app_id=app_id_of(app))
        key = key_of("smoke")
        res.update(checks=checks(url, key), engine_check=engine_check(url, key, rel), smoke=smoke(url, "smoke"))
        ok = bool(res["checks"]["ok"] and res["engine_check"]["ok"] and res["smoke"]["ok"])
    if not ok:
        subprocess.run([R.MODAL, "app", "stop", "--yes", app], capture_output=True, timeout=120)
        cm.__exit__(None, None, None)
        record("scale_up_failed", replica=name, app=app, result=res, summary=f"replica {name} failed its deploy or checks")
        return None
    entry = {"name": name, "app": app, "url": url, "token": _internal_key(REPLICA_KEY), "version": rel["version"],
             "cold_start_s": res["cold_start_s"], "since": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "lease": lease}
    pool_set([*[r for r in pool_get(model) if r.get("name") != name], entry], model)
    record("scale_up", replica=name, app=app, url=url, version=rel["version"], lease=lease,
           cold_start_s=res["cold_start_s"], summary=f"replica {name} serving after a {res['cold_start_s']:.0f} s cold start")
    return {"entry": entry, "cm": cm}


def scale_down(held: dict, load_fn, drain_s: float, model: str = MODEL, clock=time.time, sleep=time.sleep) -> dict:
    """One replica fewer: marked draining (the router sends it nothing new after its next pool read), its requests in
    flight waited for (up to `drain_s`), then its app stopped and its lease released (its keeper exits)."""
    from infra.launcher import autoscale as A
    name = held["entry"]["name"]
    pool_set([{**r, "draining": True} if r.get("name") == name else r for r in pool_get(model)], model)
    t0, left = clock(), None
    sleep(A.POOL_READ_S + 5)
    while clock() - t0 < drain_s:
        left = int((load_fn().get("inflight") or {}).get(name, 0))
        if left == 0:
            break
        sleep(5)
    subprocess.run([R.MODAL, "app", "stop", "--yes", held["entry"]["app"]], capture_output=True, timeout=120)
    held["cm"].__exit__(None, None, None)
    pool_set([r for r in pool_get(model) if r.get("name") != name], model)
    record("scale_down", replica=name, app=held["entry"]["app"], drained_s=round(clock() - t0, 1), inflight_left=left,
           summary=f"replica {name} drained ({left or 0} in flight left after {clock() - t0:.0f} s) and stopped")
    return {"replica": name, "inflight_left": left}


def autoscaler(poll_s: float = 30.0, once: bool = False, clock=time.time, sleep=time.sleep, model: str = MODEL) -> None:
    """The loop: every `poll_s`, the router's requests in flight (GET /internal/load on the stable URL, the autoscaler's
    key) against the serving release's capacity at the operator's TTFT p90 target, the scaler's decision, and a scale
    up or down; a replica of a release that no longer serves is drained first. Recorded: every change, and a pass
    every 5 minutes (autoscale_pass)."""
    from infra.launcher import autoscale as A
    held: dict[str, dict] = {}
    scaler, version, last_rec = None, None, 0.0
    key = _internal_key(AUTOSCALER_KEY)
    while True:
        now = clock()
        conf, cur = autoscale_conf(model), current() or {}
        if conf and cur.get("url"):
            rel = json.loads(rel_file(cur["version"]).read_text())
            cap = release_capacity(rel, conf["target_ttft_p90_s"], model)
            pol = A.Policy(**{k: v for k, v in conf.items() if k != "target_ttft_p90_s"}, capacity=cap["users"])
            if scaler is None or version != cur["version"]:
                for name in list(held):  # a replica of the release that served before: drained and stopped
                    if held[name]["entry"]["version"] != cur["version"]:
                        scale_down(held.pop(name), lambda: _load(cur["url"], key), pol.drain_s, model, clock, sleep)
                scaler, version = A.Scaler(pol), cur["version"]
            scaler.policy = pol
            load = _load(cur["url"], key)
            serving = len(load.get("replicas") or ["r0"])
            d = scaler.decide(now, serving, float(load.get("total") or 0))
            if d["action"] == "up":
                name = next(f"r{i}" for i in range(1, 64) if f"r{i}" not in held)
                got = scale_up(rel, name, pol.lease_wait_s, model, clock)
                if got:
                    held[name] = got
                else:
                    scaler.refused(clock())
            elif d["action"] == "down" and held:
                name = sorted(held, key=lambda n: int(n[1:]))[-1]
                scale_down(held.pop(name), lambda: _load(cur["url"], key), pol.drain_s, model, clock, sleep)
            if d["action"] != "hold" or now - last_rec >= 300:
                last_rec = now
                record("autoscale_pass", action=d["action"], why=d["why"], serving=serving, inflight=load.get("total"),
                       capacity=cap, replicas=sorted(held), summary=f"autoscale: {d['action']} ({d['why']}); "
                       f"{serving} replica(s), {load.get('total')} in flight, capacity {cap['users']}")
        if once:
            return
        sleep(poll_s)


def _load(url: str, key: str) -> dict:
    st, b = http("GET", f"{url}/internal/load", key=key, timeout=30)
    return b if st == 200 and isinstance(b, dict) else {"inflight": {}, "total": 0, "replicas": ["r0"]}


# ---- canary (infra/launcher/canary.py: the design, the test, the steps) --------------------------------------------
CANARY_KEY = "canary"  # the internal key the stable door forwards a canary's requests with
CANARY_DRAIN_S = 120.0  # after the share goes to 0: the door's next read of the config (60 s) and requests in flight
CANARY_RECORD_S = 300.0  # a waiting step is recorded at least this often (every change at once)


def canary_conf(model: str = MODEL) -> dict | None:
    import modal
    return modal.Dict.from_name(PRICE_DICT, create_if_missing=True).get(f"canary:{stable_app(model)}")


def set_canary(conf: dict | None, model: str = MODEL) -> None:
    """The stable door's canary config (serve_app reads it once a minute); None ends it."""
    import modal
    d = modal.Dict.from_name(PRICE_DICT, create_if_missing=True)
    d[f"canary:{stable_app(model)}"] = conf


def public_keys(hours: float = 24.0) -> list[str]:
    """The keys other than the owner's, the smoke test's and the canary's that were used in the last `hours`."""
    from datetime import datetime
    cutoff = time.time() - hours * 3600
    return sorted({str(r.get("key_name")) for r in usage_records()
                   if datetime.strptime(r["t"], "%Y-%m-%dT%H:%M:%S%z").timestamp() >= cutoff} - set(PRIVATE_KEYS))


def deploy_canary(version: str) -> dict:
    """A canary's own app (its release, warm), inside the caller's lease: deployed, ready, its checks, the engine's
    read-back and its smoke; never made current."""
    rel = json.loads(rel_file(version).read_text())
    engine = Path(rel.get("engine_tree") or ENGINE_TREE)
    out = R.modal_deploy(rel_file(version), engine, "H200:1", ROOT,
                         env={"ARC_SERVE_GATEWAY": "1", "ARC_SERVE_PRICE": json.dumps(rel["price"])})
    url = out.get("url") or R.server_url(R.app_for(version))
    res = {"ok": False, "url": url, "app": R.app_for(version), "rc": out.get("rc")}
    if out.get("rc") == 0 and url and wait_ready(url) is not None:
        key = key_of("smoke")
        res.update(checks=checks(url, key), engine_check=engine_check(url, key, rel), smoke=smoke(url, "smoke"))
        res["ok"] = bool(res["checks"]["ok"] and res["engine_check"]["ok"] and res["smoke"]["ok"])
    record("canary_deployed" if res["ok"] else "canary_failed", version=version, url=url, result=res,
           summary=f"canary {version}: {'deployed, checked and smoked' if res['ok'] else 'its deploy or checks failed'}")
    return res


def _canary_key() -> str:
    have = json.loads(KEYS_FILE.read_text()) if KEYS_FILE.exists() else {}
    if CANARY_KEY not in have:
        keys_add(CANARY_KEY)
    return key_of(CANARY_KEY)


def _arms(recs: list[dict], since: float, current: str, canary: str) -> tuple[list[dict], list[dict]]:
    """The meter's records of the step's window, by the release that answered (the canary's own door's records, under
    its internal key, left out)."""
    from datetime import datetime
    rs = [r for r in recs if r.get("key_name") != CANARY_KEY
          and datetime.strptime(r["t"], "%Y-%m-%dT%H:%M:%S%z").timestamp() >= since]
    return [r for r in rs if r.get("release") == current], [r for r in rs if r.get("release") == canary]


def canary(setting: str, job: Path, engine_tree: Path, registry: Path | None = None, identity: Path | None = None,
           policy: dict | None = None, poll_s: float = 60.0, lease_wait_s: float = 120.0, clock=time.time,
           sleep=time.sleep, model: str = MODEL) -> dict:
    """A canary roll-out of a setting's release (infra/launcher/canary.py): refused unless the endpoint is public, a
    spare GPU is had within `lease_wait_s` (a launch-class lease held for the whole canary) and the release could be
    swapped to; then the canary's own app, its share of keys by steps, the comparison every `poll_s`, and a promotion
    (the canary app stopped, then a blue/green roll-out of the stable app on the canary's GPU) or a rollback (the share
    to 0, the canary app stopped). Every step recorded (canary_*)."""
    from arc.gpu_lease import gpu_lease
    from infra.launcher import canary as C
    policy = policy or C.POLICY
    prev = current() or {}
    pub = public_keys()
    rel = (build(setting, job, engine_tree, registry, identity) if (registry or identity)
           else build(setting, job, engine_tree))
    rule, suite = rel.get("launch_rule") or {}, (rel.get("deploys_from") or {}).get("suite") or {}
    why = C.preconditions(public=bool(pub), spare_gpu=True, swappable=bool(rule.get("swappable", rel["launchable"])),
                          suite_ok=bool(suite.get("ok")))
    if why:
        record("canary_refused", setting=setting, version=rel["version"], public_keys=pub, summary=f"canary refused: {why}")
        return {"canary": False, "why": why}
    try:
        lease_cm = gpu_lease(1, LEASE_LABEL, wait_s=lease_wait_s, priority="launch")
        lease = lease_cm.__enter__()
    except TimeoutError:
        why = C.preconditions(public=True, spare_gpu=False, swappable=True, suite_ok=True)
        record("canary_refused", setting=setting, version=rel["version"], summary=f"canary refused: {why}")
        return {"canary": False, "why": why}
    version, cur_v = rel["version"], prev.get("version")
    try:
        f = rel_file(version)
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(json.dumps(rel, indent=1, sort_keys=True, default=str) + "\n")
        record("release_built", **{k: rel[k] for k in ("version", "engine_commit", "setting", "launcher_commit",
                                                       "checkpoint_revision", "source", "price", "launchable",
                                                       "launch_rule")}, summary=f"release {version} (a canary)")
        dep = deploy_canary(version)
        if not dep["ok"]:
            subprocess.run([R.MODAL, "app", "stop", "--yes", dep["app"]], capture_output=True, timeout=120)
            return {"canary": False, "why": "the canary's deploy or checks failed", "deploy": dep}
        conf = {"version": version, "url": dep["url"], "salt": secrets.token_hex(8), "token": _canary_key(),
                "share": policy["steps"][0], "started": clock()}
        set_canary(conf, model)
        record("canary_started", version=version, current=cur_v, share=conf["share"], lease=lease, url=dep["url"],
               policy={k: v for k, v in policy.items()}, public_keys=len(pub),
               summary=f"canary {version} against {cur_v}: {conf['share']:.0%} of keys")
        step, t_step, last_rec = 0, clock(), 0.0
        while True:
            sleep(poll_s)
            now = clock()
            a, b = _arms(usage_records(), t_step, cur_v, version)
            cmp = C.compare(a, b, now - t_step, policy)
            action = C.decide(step, cmp, now - t_step, policy)
            if action != "wait" or now - last_rec >= CANARY_RECORD_S:
                last_rec = now
                record("canary_step", version=version, step=step, share=policy["steps"][step], action=action,
                       window_s=round(now - t_step, 1), compare=cmp,
                       summary=f"canary {version} at {policy['steps'][step]:.0%}: {cmp['verdict']} -> {action}")
            if action == "wait":
                continue
            if action == "advance":
                step, t_step = step + 1, now
                set_canary({**conf, "share": policy["steps"][step]}, model)
                continue
            set_canary(None, model)  # promote or roll back: no new request goes to the canary
            sleep(CANARY_DRAIN_S)
            subprocess.run([R.MODAL, "app", "stop", "--yes", R.app_for(version)], capture_output=True, timeout=120)
            if action == "rollback":
                bad = [k for k, m in cmp["metrics"].items() if m.get("regression")]
                record("canary_rolled_back", version=version, current=cur_v, step=step, regressions=bad, compare=cmp,
                       summary=f"canary {version} rolled back at {policy['steps'][step]:.0%}: "
                               f"{', '.join(bad) or 'not judged in time'}; {cur_v} serves every key")
                return {"canary": True, "promoted": False, "regressions": bad, "compare": cmp}
            rolled = roll_out(version, model, lease_held=True)  # the canary's GPU is the roll-out's spare
            if not rolled.get("ok"):
                record("canary_failed", version=version, roll_out=rolled,
                       summary=f"canary {version} passed, but its roll-out under {rolled.get('app')} failed")
                return {"canary": True, "promoted": False, "roll_out": rolled}
            if cur_v and cur_v != version:
                record("release_stopped", version=cur_v, summary=f"{cur_v} replaced by {version} after its canary")
            mark(version, bool(rule.get("launchable")), rule_note(rule), by="canary (promoted)",
                 public_claim=claim(rule))
            endpoint_record(rel, rolled["url"], app=rolled["app"])
            record("canary_promoted", version=version, previous=cur_v, compare=cmp,
                   summary=f"canary {version} promoted: it serves every key under {rolled['app']}")
            return {"canary": True, "promoted": True, "roll_out": rolled}
    finally:
        lease_cm.__exit__(None, None, None)


def roll_out(version: str, model: str = MODEL, wait_s: float = 2700.0, every_s: float = 15.0,
             lease_held: bool = False) -> dict:
    """Deploy a release under the model's stable name (its URL never changes) and wait until traffic is on it. Measured
    on a CPU Server (2026-12-04 03:55): a redeploy under the same name kept answering from the old version until the new
    one was up (45 s cold start: every probe 200), then answered from the new one; three 90 s requests in flight on the
    old one finished 200. Held under a launch-class lease for the new container (the old one is on the reservation)
    until Modal lists one container again; then the line's current record names the stable app and URL."""
    from arc.gpu_lease import gpu_lease
    rel = json.loads(rel_file(version).read_text())
    app = stable_app(model)
    engine = Path(rel.get("engine_tree") or ENGINE_TREE)
    import contextlib
    with (contextlib.nullcontext() if lease_held else gpu_lease(1, LEASE_LABEL, wait_s=6 * 3600, priority="launch")):
        out = R.modal_deploy(rel_file(version), engine, "H200:1", ROOT,
                             env={"ARC_SERVE_GATEWAY": "1", "ARC_SERVE_PRICE": json.dumps(rel["price"]),
                                  "ARC_SERVE_APP": app, "ARC_SERVE_PUBLIC_URL": public_url(app, current())})
        url = out.get("url") or R.server_url(app)
        if out["rc"] != 0 or not url:
            return {"ok": False, "app": app, "rc": out["rc"], "tail": out["tail"][-600:]}
        t0, seen = time.time(), None
        while time.time() - t0 < wait_s:
            st, body = http("GET", f"{url}/health", timeout=120)
            seen = body.get("version") if isinstance(body, dict) else None
            if st == 200 and seen == version:
                break
            time.sleep(every_s)
        if seen != version:
            return {"ok": False, "app": app, "url": url, "why": f"traffic not on {version} after {wait_s:.0f} s"}
        key = key_of("smoke")
        got = checks(url, key)
        got["engine_check"] = engine_check(url, key, rel)  # on the stable URL too: the engine customers meet
        app_id = app_id_of(app)
        t1 = time.time()
        while app_id and len(boxes_of(app_id)) > 1 and time.time() - t1 < 1800:  # the old version drains
            time.sleep(every_s)
    record("current", version=version, url=url, app=app, rolled_out=True, checks=got,
           summary=f"{version} is the launch endpoint under {app} (stable URL); traffic moved at "
                   f"{time.time() - t0:.0f} s")
    return {"ok": got["ok"], "app": app, "url": url, "checks": got, "moved_after_s": round(time.time() - t0, 1)}


def endpoint_record(rel: dict, url: str, app: str | None = None) -> str:
    c = rel["price"]
    return record("endpoint", model=MODEL, setting=rel["setting"], engine_commit=rel["engine_commit"][:8],
                  version=rel["version"], url=url, app=app or R.app_for(rel["version"]), stable=bool(app),
                  gpu="H200", count=1, price_usd_per_1m_input=None,
                  price_usd_per_1m_output=None,
                  price_basis="not set (the owner's call). Cost at measured throughput, a calculation and not a "
                              f"price: ${c['cost_usd_per_1m_tokens']} per 1M tokens, prompt and output together "
                              f"({c['arithmetic']}); no split by kind (the load did not record GPU time by phase). "
                              f"Rate: {c['rate_source']}",
                  cost_usd_per_1m_tokens=c["cost_usd_per_1m_tokens"], arithmetic=c["arithmetic"],
                  measured_by=c["measured_by"],
                  status="live" if rel.get("launchable") else "private test, not a launch candidate",
                  launch_rule=rel.get("launch_rule"),
                  auth="per-key (Authorization: Bearer); every path but /health and /v1/pricing",
                  scale_to_zero=True, summary=f"launch endpoint live (private: per-key auth): {MODEL}, setting "
                                              f"{rel['setting']}, engine {rel['engine_commit'][:8]}, {rel['version']}")


# ---- smoke and usage --------------------------------------------------------------------------------------------------
def usage_records() -> list[dict]:
    import modal
    vol = modal.Volume.from_name(GATEWAY_VOLUME)
    out = []
    for e in vol.listdir("/usage"):
        data = b"".join(vol.read_file(e.path))
        out += [json.loads(x) for x in data.decode().splitlines() if x.strip()]
    return out


def smoke(url: str, key_name: str) -> dict:
    """From this computer, as a client would: what each call returned, then the meter's records of them."""
    key, t0 = key_of(key_name), time.time()
    out = {"url": url, "key_name": key_name}
    out["health"] = http("GET", f"{url}/health", timeout=3600)
    out["no_key"] = http("GET", f"{url}/v1/models")[0]
    st, b = http("GET", f"{url}/v1/models", key=key)
    model = b["data"][0]["id"] if st == 200 else None
    out["models"] = [st, [m["id"] for m in b.get("data", [])] if st == 200 else b]
    msg = [{"role": "user", "content": "In one sentence, what is a lighthouse for?"}]
    st, b = http("POST", f"{url}/v1/chat/completions", key=key,
                 body={"model": model, "messages": msg, "max_tokens": 256, "temperature": 0})
    out["chat"] = {"status": st, "finish_reason": (b.get("choices") or [{}])[0].get("finish_reason") if st == 200 else None,
                   "text": ((b.get("choices") or [{}])[0].get("message") or {}).get("content", "")[:300] if st == 200 else b,
                   "usage": b.get("usage") if st == 200 else None}
    st, raw = http("POST", f"{url}/v1/chat/completions", key=key, raw=True,
                   body={"model": model, "messages": msg, "max_tokens": 64, "temperature": 0, "stream": True,
                         "stream_options": {"include_usage": True}})
    events = [x[5:].strip() for x in raw.split("\n") if x.startswith("data:")] if st == 200 else []
    last = next((json.loads(e) for e in reversed(events) if e not in ("[DONE]", "")), {})
    out["stream"] = {"status": st, "events": len(events), "ends_with_done": bool(events) and events[-1] == "[DONE]",
                     "usage": last.get("usage")}
    out["pricing"] = http("GET", f"{url}/v1/pricing")
    out["own_usage"] = http("GET", f"{url}/v1/usage", key=key)
    time.sleep(20)  # the container commits its records every 15 s
    since = time.gmtime(t0 - 5)  # the container writes UTC times
    mine = [r for r in usage_records() if r.get("key_name") == key_name
            and time.strptime(r["t"][:19], "%Y-%m-%dT%H:%M:%S") >= since]
    out["metered"] = mine
    out["ok"] = (out["health"][0] == 200 and out["no_key"] == 401 and out["models"][0] == 200
                 and out["chat"]["status"] == 200 and out["stream"]["status"] == 200 and out["stream"]["ends_with_done"]
                 and len(mine) >= 2 and all(r.get("prompt_tokens") is not None for r in mine))
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m infra.launcher.launch")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("release").add_argument("--setting", default="release")
    k = sub.add_parser("keys")
    k.add_argument("op", choices=("add", "list", "revoke", "limits", "capture"))
    k.add_argument("arg", nargs="?")
    k.add_argument("--name")
    for f in ("requests-per-minute", "concurrent-requests", "tokens-per-day"):
        k.add_argument(f"--{f}", type=int, default=None)
    for f in ("usd-per-day", "usd-per-month"):
        k.add_argument(f"--{f}", type=float, default=None)
    k.add_argument("--clear", action="store_true", help="limits: remove every limit of the key")
    k.add_argument("--on", action="store_true", help="capture: keep this key's prompts and answers (debugging)")
    k.add_argument("--retain-days", type=float, default=7.0)
    k.add_argument("--for-hours", type=float, default=24.0)
    k.add_argument("--by", default=None)
    k.add_argument("--why", default="")
    d = sub.add_parser("deploy")
    d.add_argument("version")
    d.add_argument("--no-wake", action="store_true", help="deploy only: no container is started (no GPU), no checks")
    mk = sub.add_parser("mark", help="a release's launch status, shown on /health and recorded")
    mk.add_argument("version")
    mk.add_argument("--candidate", choices=("yes", "no"), required=True)
    mk.add_argument("--note", required=True)
    mk.add_argument("--by", required=True)
    s = sub.add_parser("smoke")
    s.add_argument("--url", required=True)
    s.add_argument("--key-name", default="smoke")
    sub.add_parser("usage")
    w = sub.add_parser("warden", help="a GPU lease for every second the endpoint's container runs; a standing one later")
    w.add_argument("--reserve-at", default=None, help="HH:MM (local): from then on hold one GPU for the endpoint")
    w.add_argument("--once", action="store_true", help="end after the first container comes and goes (a dry wake)")
    w.add_argument("--check", action="store_true", help="take a lease in turn first, hold it through a planned wake")
    w.add_argument("--reserve", action="store_true", help="hold one GPU for the endpoint from now on (a warm launch)")
    sw = sub.add_parser("swap", help="serve another setting: build, deploy, check, smoke, then make it current")
    sw.add_argument("--setting", required=True)
    sw.add_argument("--job", required=True, type=Path, help="the setting's fixed-benchmark load (its result.json)")
    sw.add_argument("--engine-tree", required=True, type=Path, help="a clean checkout at the engine it measured")
    sw.add_argument("--identity", type=Path, default=None,
                    help="a record that the engine tree's commit is bit-identical to the measured one (serving path)")
    sw.add_argument("--registry", type=Path, default=None,
                    help="the checkout whose settings file records the gate now (its lane's head); else the engine tree")
    sw.add_argument("--stop-first", action="store_true",
                    help="no spare GPU: replace the private endpoint's container on its reserved GPU (refused unless private)")
    sw.add_argument("--fallback", default=None, help="the version to roll back to, stop-first, if the roll fails")
    sw.add_argument("--refresh", action="store_true",
                    help="a launcher-only re-roll of the serving release (private endpoint only)")
    sw.add_argument("--fix-alert", default=None,
                    help="an engine fix: the sha of the open quality alert on the serving release it resolves")
    rb = sub.add_parser("rollback", help="serve an earlier release again under the stable name (its own launcher and engine)")
    rb.add_argument("version")
    asx = sub.add_parser("autoscale-set", help="the endpoint's autoscaling policy (min/max replicas, TTFT p90 target)")
    asx.add_argument("--min", type=int, required=True)
    asx.add_argument("--max", type=int, required=True)
    asx.add_argument("--ttft-p90", type=float, required=True, help="seconds")
    asx.add_argument("--by", default=None)
    asx.add_argument("--why", default="")
    asr = sub.add_parser("autoscaler", help="run the autoscaler loop (its own scope)")
    asr.add_argument("--once", action="store_true")
    asr.add_argument("--poll", type=float, default=30.0)
    sub.add_parser("text-purge", help="remove captured prompts and answers past their retention")
    rq = sub.add_parser("requests", help="carry out the app's swap and rollback requests (the Deployments screen)")
    rq.add_argument("--once", action="store_true")
    rq.add_argument("--poll", type=float, default=30.0)
    sub.add_parser("price")
    vd = sub.add_parser("verdict", help="the launch rule's verdict for a model's latest fixed-benchmark load of ours")
    vd.add_argument("--model", required=True)
    vd.add_argument("--setting", default=None)
    vd.add_argument("--registry", type=Path, default=None, help="the checkout whose settings file holds the gate")
    ps = sub.add_parser("price-set", help="the owner's price per 1M tokens (input, cached input, output)")
    ps.add_argument("--input", type=float, required=True)
    ps.add_argument("--cached", type=float, required=True)
    ps.add_argument("--output", type=float, required=True)
    ps.add_argument("--by", required=True)
    ps.add_argument("--why", required=True)
    a = ap.parse_args(argv)
    if a.cmd == "release":
        rel = build(a.setting)
        f = rel_file(rel["version"])
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(json.dumps(rel, indent=1, sort_keys=True, default=str) + "\n")
        record("release_built", **{k: rel[k] for k in ("version", "engine_commit", "setting", "launcher_commit",
                                                       "checkpoint_revision", "source", "price", "launchable",
                                                       "launch_rule")},
               summary=f"release {rel['version']}: {rel['source']}"[:600])
        print(json.dumps({"version": rel["version"], "file": str(f), "launchable": rel["launchable"],
                          "launch_rule": rel["launch_rule"]}, indent=1))
        if not rel["launchable"]:
            print(f"not launchable: {rel['launch_rule']['why']} (a private test at most)", file=sys.stderr)
    elif a.cmd == "keys":
        if a.op == "add":
            e = keys_add(a.name or a.arg)
            print(json.dumps({**e, "key_file": str(KEYS_FILE)}))
        elif a.op == "list":
            print(json.dumps(keys_list(), indent=1))
        elif a.op == "capture":
            print(json.dumps(keys_capture(a.arg, a.on, a.retain_days, a.for_hours, a.by, a.why), indent=1, default=str))
        elif a.op == "limits":
            given = {n: getattr(a, n) for n in G.LIMITS if getattr(a, n) is not None}
            print(json.dumps(keys_limits(a.arg, given or None, a.by, a.why, a.clear), indent=1, default=str))
        else:
            print(json.dumps({"revoked": keys_revoke(a.arg)}))
    elif a.cmd == "mark":
        print(json.dumps(mark(a.version, a.candidate == "yes", a.note, a.by), indent=1))
    elif a.cmd == "deploy" and a.no_wake:
        out = deploy_only(a.version)
        print(json.dumps(out, indent=1, default=str))
        return 0 if out.get("rc") == 0 else 1
    elif a.cmd == "deploy":
        out = deploy(a.version)
        print(json.dumps(out, indent=1, default=str))
        return 0 if out.get("deployed") and (out.get("smoke") or {}).get("ok") else 1
    elif a.cmd == "smoke":
        out = smoke(a.url, a.key_name)
        record("smoke", url=a.url, ok=out["ok"], result=out, summary=f"smoke from outside the container: "
               f"{'passed' if out['ok'] else 'failed'}")
        print(json.dumps(out, indent=1, default=str))
        return 0 if out["ok"] else 1
    elif a.cmd == "usage":
        recs = usage_records()
        per: dict[str, dict] = {}
        for r in recs:
            t = per.setdefault(r.get("key_name") or r["key_id"], {"requests": 0, "prompt_tokens": 0, "cached_tokens": 0,
                                                                  "output_tokens": 0, "usd": 0.0})
            t["requests"] += 1
            for f in ("prompt_tokens", "cached_tokens", "output_tokens"):
                t[f] += r.get(f) or 0
            t["usd"] = round(t["usd"] + (r.get("usd") or 0), 6)
        print(json.dumps({"records": len(recs), "per_key": per}, indent=1))
    elif a.cmd == "warden" and a.check:
        print(json.dumps(warden_check()))
    elif a.cmd == "warden":
        warden(a.reserve_at, once=a.once, reserve=a.reserve)
    elif a.cmd == "swap":
        out = swap(a.setting, a.job, a.engine_tree, a.registry, a.identity, stop_first=a.stop_first,
                   fallback=a.fallback, refresh=a.refresh, fix_alert=a.fix_alert)
        print(json.dumps(out, indent=1, default=str))
        return 0 if out.get("swapped") else 1
    elif a.cmd == "rollback":
        out = rollback(a.version)
        print(json.dumps(out, indent=1, default=str))
        return 0 if out.get("swapped") else 1
    elif a.cmd == "text-purge":
        print(json.dumps(text_purge()))
    elif a.cmd == "autoscale-set":
        print(json.dumps(autoscale_set(a.min, a.max, a.ttft_p90, a.by, a.why), indent=1))
    elif a.cmd == "autoscaler":
        autoscaler(a.poll, a.once)
    elif a.cmd == "requests":
        requests(a.poll, a.once)
    elif a.cmd == "verdict":
        print(json.dumps(verdict(a.model, a.setting, a.registry), indent=1))
    elif a.cmd == "price-set":
        print(json.dumps(price_set(a.input, a.cached, a.output, a.by, a.why), indent=1))
    else:
        print(json.dumps(price(), indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
