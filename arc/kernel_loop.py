"""The kernel loop: kernel work that starts by itself and builds on itself (docs/kernel_loop.md). Off unless the run's
spec turns it on (spec.kernel_loop.enabled).

The orchestrator's loop phase calls turn() once per round. A turn is one kernel round:

  profile   the engine as it is now, per site (op): time per step, traced shapes, floors from the GPU's probed rates. A
            profile of another commit, or an old one, is stale: the engine is measured again first
  rank      gaps by seconds lost per hour of served traffic against the floor; structural causes ranked the same way
            and proposed as levers (arc/kernel_structural.py)
  task      for the largest gaps: a kar task whose baseline is the best kernel so far (arc/kernel_tasks.py)
  run       kar, through the same request and sandbox an agent's kar request gets
  gate      the loop's own correctness check with planted faults, in a GPU box (arc/kernel_check.py); then the engine gate
            (fidelity, accuracy, independent review) and the site's own measured time, never kar's claim
  merge     into the integration branch, which is gated and measured again; a regression there is rolled back
  repeat    floors and gaps from that new measurement

A gap ends in one of two ways. `gap_closed`: measured at a probed floor. `gap_stopped`: no accepted gain for N attempts,
or too small to matter, or out of attempts, with the numbers; it is reported as still open and reopens when its numbers
change. No text reason can close a gap (closing_numbers).

State lives only in the ledger (stream `kloop`, plus kar, jobs, gate and loop): every step looks for its own record first,
so an orchestrator that died continues with the step it was in.
"""
from __future__ import annotations

import json
import math
import os
import re
import subprocess
import time
from pathlib import Path

from arc import accounting, agents, gpu_jobs, kernel_groups, kernel_mocks, kernel_structural, kernel_tasks, ledger
from arc.gpu_lease import ROOT
from infra.launcher.kernel_trace import TRACE_FORMAT

HOUR = 3600.0
FLOOR_SLACK = 0.25  # a floor more than this above the measured time is not used: wider than timing noise and than a
# floor_tol-closed gap, far below the misses it catches (whole KV pools and every expert counted: 3-10x the time)
NO_PID = 4_194_305  # above Linux's largest pid: "no process of its own" (kar's driver is tracked by its request)
TASK_TAG = re.compile(r"(^|-)kt-r\d+")
# what a measurement made in another checkout measured (KernelLoop.engine_tree): the engine, the loop's kernels and site map, the engine settings
ENGINE_PATHS = ("engine", "arc_kernels", "arc_levers", "arc_engine.json", "infra/launcher/deepseek_v41.json")
SETTINGS_FILES = ("infra/launcher/deepseek_v41.json",)  # named settings: compared by what the engine runs with
NOTES = ("about", "from", "gate_facts", "not_used", "note", "notes")  # what a named-settings file says, not runs


def _runtime(x):
    """A settings file without its notes."""
    if isinstance(x, dict):
        return {k: _runtime(v) for k, v in x.items() if k not in NOTES}
    if isinstance(x, list):
        return [_runtime(v) for v in x]
    return x
OPINION = re.compile(r"at (the|its) (hardware )?limit|cannot be improved|can't be improved|no (more )?headroom|good enough|"
                     r"nothing (left|more) to|optimal|as fast as it gets", re.I)
MAX_KERNEL_BYTES = 1_000_000
NOT_RAN = ("over_budget", "cancelled")  # a box job's statuses that mean its command never ran
NOT_RAN_RETRIES = 2
COULD_NOT_RUN = "the check could not run"  # arc/kernel_check.py: its box ran, its harness did not (e.g. out of memory)


RESOURCE = ("OutOfMemoryError", "out of memory", "MemoryError", "TimeoutExpired")  # the box's limits, not the code given


def not_ran(res: dict) -> bool:
    """A check that judged nothing: its box never ran (NOT_RAN), or it ran and the check ran out of memory (run
    1204-013634: the reference check ran out of memory building its inputs, and both references counted as refused).
    Any other error is the reference's or kernel's own (a wrong signature, an exception in it): a refusal, which goes
    back to its author with the failure."""
    why = str(res.get("why") or "")
    return res.get("box_status") in NOT_RAN or (why.startswith(COULD_NOT_RUN) and any(m in why for m in RESOURCE))
NOT_RUN = ("not_run", "refused", "failed")  # a task that measured nothing: no evidence about its gap, never an attempt on it
ROUND_CAP = 3  # all rounds, measured or not, at most this many times the spec's max_rounds
MAX_NOT_RUN = 3  # in a row on one site: the site waits, reported as not run
VOID_NOISE_PCT = 8.0  # untouched sites moved more than this between two measurements: the measurement proves nothing


PROBE_RETRIES = 2  # a probe whose job ended without rates is asked again this many times a round


class NoNumbers(ValueError):
    """A gap may not end without the numbers that end it."""


def closing_numbers(rec: dict) -> dict:
    """The record that ends a gap, checked: every number it needs is there, and no opinion stands in for one."""
    need = {"gap_closed": ("measured_us", "floor_us", "ratio", "tolerance"),
            "gap_stopped": ("measured_us", "floor_us", "lost_s_per_h", "attempts")}[rec["kind"]]
    missing = [k for k in need if not isinstance(rec.get(k), (int, float, list)) or isinstance(rec.get(k), bool)]
    if missing:
        raise NoNumbers(f"{rec.get('site')}: no {', '.join(missing)}")
    if not rec.get("profile"):
        raise NoNumbers(f"{rec.get('site')}: names no measurement")
    if OPINION.search(str(rec.get("why") or "")):
        raise NoNumbers(f"{rec.get('site')}: {rec['why']!r} is an opinion, not a measurement")
    if rec["kind"] == "gap_closed":
        if not rec.get("floor_probed"):
            raise NoNumbers(f"{rec['site']}: the floor is not from a probe of this GPU")
        if rec["ratio"] > 1 + rec["tolerance"]:
            raise NoNumbers(f"{rec['site']}: measured {rec['ratio']:.3f}x its floor, above 1 + {rec['tolerance']}")
    return rec


FAMILY = {"gemm": "gemm", "moe": "moe", "attention": "attention", "sampling": "sampling", "collectives": "collective",
          "elementwise": "elementwise"}  # arc/accounting.py's categories as kernel families


def regime_name(step_regime: dict) -> str:
    b, ctx = int(step_regime.get("batch") or 1), int(step_regime.get("context_tokens") or 4096)
    return f"decode b{b}" + (f" @{ctx // 1000}k" if ctx >= 1000 else "")  # as arc/accounting.py names its rows


def accounting_cells(traffic: dict) -> list[dict]:
    """The served traffic's measured time (arc/time_accounting.py traffic_shares of a fixed-benchmark load) as cells
    {kind: decode | prompt, users, tokens, share}. Decode-only time is decode at its users and context; prompt-only time
    is prompt reading at its depth; a mixed key (replies while a prompt is read) splits by its own step time against
    the decode step at the same users (both measured): that decode step is its decode part (at the context those users
    hold in decode), the rest is prompt reading at the prompt's length. Shares are of the load's busy time."""
    ev, sh = traffic.get("evidence") or {}, traffic.get("shares") or {}
    dec: dict[int, list[tuple[int, float, float]]] = {}  # users bucket: (context, step ms, share) of decode-only keys
    for k, v in sh.items():
        kind, _, t = k.split("/")
        e = ev.get(k) or {}
        if kind == "decode" and e.get("mean_step_ms"):
            dec.setdefault(int(e["bucket"][1]), []).append((int(t), float(e["mean_step_ms"]), float(v)))
    out = []
    for k, v in sh.items():
        kind, u, t = k.split("/")
        u, t, e = int(u), int(t), ev.get(k) or {}
        if kind != "mixed":
            out.append({"kind": "decode" if kind == "decode" else "prompt", "users": u, "tokens": t, "share": float(v)})
            continue
        b = int((e.get("bucket") or [kind, u])[1])
        rows = dec.get(b) or (dec[min(dec, key=lambda x: abs(math.log2(x / max(1, b))))] if dec else [])
        m = e.get("mean_step_ms")
        if not rows or not m:  # nothing to split it by: all of it counts as prompt reading, and the cell says so
            out.append({"kind": "prompt", "users": u, "tokens": t, "share": float(v), "unsplit": True})
            continue
        w = sum(r[2] for r in rows) or 1.0
        d_ms = sum(r[1] * r[2] for r in rows) / w
        ctx = int(sum(r[0] * r[2] for r in rows) / w)
        f = min(1.0, d_ms / float(m))
        out.append({"kind": "decode", "users": u, "tokens": ctx, "share": float(v) * f, "from": k})
        out.append({"kind": "prompt", "users": 1, "tokens": t, "share": float(v) * (1 - f), "from": k})
    return out


def _decode_shape(name: str) -> tuple[int, int] | None:
    m = re.fullmatch(r"decode b(\d+)(?: @(\d+)k)?", name)
    return (int(m.group(1)), int(m.group(2)) * 1000 if m.group(2) else 1000) if m else None


def _prompt_depth(name: str) -> int | None:
    m = re.fullmatch(r"prefill \d+ tok(?: @(\d+)k)?", name)
    return (int(m.group(1)) * 1000 if m.group(1) else 0) if m else None


def cell_weights(regimes: dict, cells: list[dict]) -> dict[str, float]:
    """Each measured regime's share of the served time: every traffic cell goes to the nearest regime of its kind
    (decode: users on a log scale plus the relative difference in context; prompt: depth in tokens), split evenly on a
    tie; shares of cells with no regime of their kind are left out and the rest scaled to 1."""
    dec = {k: x for k in regimes if (x := _decode_shape(k))}
    pre = {k: x for k in regimes if (x := _prompt_depth(k)) is not None}
    out = {k: 0.0 for k in regimes}
    for c in cells:
        if c["kind"] == "decode" and dec:
            dist = {k: abs(math.log2(c["users"] / u)) + abs(c["tokens"] - t) / max(c["tokens"], t, 1)
                    for k, (u, t) in dec.items()}
        elif c["kind"] == "prompt" and pre:  # a chunk's history costs in proportion to its depth: nearest in tokens
            dist = {k: abs(c["tokens"] - d) for k, d in pre.items()}
        else:
            continue
        best = min(dist.values())
        near = [k for k, x in dist.items() if x - best < 1e-9]
        for k in near:
            out[k] += c["share"] / len(near)
    total = sum(out.values())
    return {k: v / total for k, v in out.items()} if total else out


def weights(regimes: dict, wr: dict | None) -> dict[str, float]:
    """Each regime's share of the served workload's step time (as the orchestrator's lever ranking weighs them). Several
    prompt-reading regimes (one per depth) share the prompt-reading share. With the served traffic's measured cells
    (wr["cells"], accounting_cells), each regime gets the time of the cells nearest to it (cell_weights)."""
    if (wr or {}).get("cells"):
        return cell_weights(regimes, wr["cells"])
    shares = {int(c): v for c, v in (wr or {}).get("shares", {}).items()}
    dec = [k for k in regimes if k.startswith("decode")]
    pre = [k for k in regimes if k.startswith("prefill")]
    out = {}
    for k in regimes:
        if not shares:
            out[k] = 0.2 / len(pre) if k.startswith("prefill") else 0.8 / max(1, len(dec))
        elif k.startswith("prefill"):
            split = wr.get("prefill_split") or {}  # each prompt regime's part of the prompt-reading time, when measured
            out[k] = wr["prefill_share"] * (split[k] if set(pre) <= set(split) else 1 / len(pre))
        else:
            m = re.match(r"decode b(\d+)", k)
            near = min(shares, key=lambda c: abs(c - int(m.group(1)))) if m else None
            out[k] = (1.0 - (shares[near] if near is not None else wr["prefill_share"])) / max(1, len(dec))
    return out


def tables(res: dict) -> dict[str, list[dict]]:
    """The measured GPU kernels of each regime."""
    step = res.get("step") or {}
    out = {regime_name(r): r.get("kernels") or [] for r in step.get("regimes") or []}
    pf = step.get("prefill") or {}
    out[f"prefill {int(pf.get('tokens') or 0)} tok"] = pf.get("kernels") or []
    for p in step.get("prefills") or []:  # stage v1's prompt-reading windows, one per depth (arc/kernel_v1.py)
        out[p["name"]] = p.get("kernels") or []
    return out


def build_profile(res: dict, wr: dict | None, probe: dict, names: dict[str, list[str]] | None = None) -> dict:
    """Sites with their floors and the seconds per hour they lose, from one engine measurement. A site is what the
    engine's tracer names (shapes included); without a trace, a kernel by name, which can be ranked but not yet tasked.
    names: {site: GPU kernel names} of the loop's own kernels, which the site map cannot know: their time is the site's."""
    step = res.get("step") or {}
    regs = {}
    for r in step.get("regimes") or []:
        if r.get("wall_ms"):
            regs[regime_name(r)] = {"wall_us": float(r["wall_ms"]) * 1e3, "host_gap_us": float(r.get("host_gap_ms") or 0) * 1e3,
                                    "kind": "decode", "context_tokens": int(r.get("context_tokens") or 4096)}
    pf = step.get("prefill") or {}
    if pf.get("wall_ms"):
        regs[f"prefill {int(pf.get('tokens') or 0)} tok"] = {"wall_us": float(pf["wall_ms"]) * 1e3, "host_gap_us": 0.0,
                                                             "kind": "prefill", "depth": 0, "tokens": int(pf.get("tokens") or 0)}
    for p in step.get("prefills") or []:
        if p.get("wall_ms"):
            regs[p["name"]] = {"wall_us": float(p["wall_ms"]) * 1e3, "host_gap_us": float(p.get("host_gap_ms") or 0) * 1e3,
                               "kind": "prefill", "depth": int(p.get("depth") or 0), "tokens": int(p.get("tokens") or 0)}
    for k, w in weights(regs, wr).items():
        regs[k]["weight"] = w
    traced = {s["site"]: s for s in (res.get("trace") or {}).get("sites") or []}
    traced_any = bool(traced)
    for site, own in (names or {}).items():
        for reg, rows in tables(res).items():
            if site not in traced or reg not in traced[site]["regimes"]:
                continue
            r = traced[site]["regimes"][reg]
            us = sum(float(k.get("us_per_step") or 0) for k in rows if k["name"] in own and k["name"] not in (r.get("counted") or []))
            if us:
                traced[site]["regimes"][reg] = {**r, "us": float(r.get("us") or 0) + us}
    v1 = res.get("v1") or {}  # stage v1's records (arc/kernel_v1.py): each kernel's group and its share of v0.5's bound
    # GPU kernels no traced site counts (all of them without a trace): each a site of its own, ranked but not tasked until
    # a site map names the op that launches it. With a trace, elementwise kernels are left to the fusion levers, and a
    # kernel whose name says nothing is of family "unknown" until a site map names its op
    claimed = {n for s in traced.values() for r in s["regimes"].values() for n in r.get("counted") or []}
    if traced_any:  # the loop's own kernels are their sites' time
        claimed |= {n for own in (names or {}).values() for n in own}
    for reg, rows in tables(res).items():
        if reg not in regs:
            continue
        for k in rows:
            if k["name"] in claimed or k["name"] == "other" or k["name"].startswith(("Memcpy", "Memset")):
                continue
            b = ((v1.get(reg) or {}).get("bounds") or {}).get(k["name"]) or {}
            fam = b.get("family") or FAMILY.get(accounting.category(k["name"]), "other")
            if traced_any and fam == "elementwise":
                continue
            fam = "unknown" if traced_any and fam not in kernel_tasks.KERNEL_FAMILIES else fam
            s = traced.setdefault(k["name"], {"site": k["name"], "family": fam, "regimes": {}, "traced": False,
                                              **({"unmapped": True} if traced_any else {})})
            s["regimes"][reg] = {"us": float(k.get("us_per_step") or 0), "calls": k.get("calls"), "shapes": []}
            if b:
                s.setdefault("v1", {})[reg] = {x: b.get(x) for x in ("group", "limit_row", "floor_us", "basis")}
    sites = floored(traced.values(), regs, probe)
    comm = comm_sites((step.get("comm") or {}).get("by_regime") or {}, regs, traced, probe)
    return {"sites": sites + comm, "regimes": regs, "probe": probe, "floor_probed": kernel_tasks.probed(probe),
            "op_model": kernel_tasks.OP_MODEL, "trace_format": int((res.get("trace") or {}).get("format") or 1),
            "bound_kernels": res.get("kernels_bound"),
            "names": sorted({k["name"] for rows in tables(res).values() for k in rows}),
            # the comm sites split the collective kernels' own time (skew, exposed transfer): not added to the total
            "lost_s_per_h": round(sum(s["lost_s_per_h"] for s in kernel_groups.leaves(sites)), 4),
            **({"comm_lost_s_per_h": round(sum(s["lost_s_per_h"] for s in comm), 4)} if comm else {})}


def floored(found, regs: dict, probe: dict) -> list[dict]:
    """Each site's floor per regime (kernel_tasks.site_floor) and the seconds per hour it loses above it, ranked.
    `found`: the sites as measured (or as a profile recorded them: refloor)."""
    sites = []
    for s in found:
        fl = kernel_tasks.site_floor(s, probe, regs)
        for reg, b in (s.get("v1") or {}).items():  # untraced: its share of v0.5's bound, until the tracer gives shapes
            if reg not in fl:
                fl[reg] = {"floor_us": float(b["floor_us"] or 0.0), "bound": b.get("limit_row") or "none", "source": "v0.5 share"}
        lost = us = floor = 0.0
        top, top_lost = None, -1.0
        above = {}  # regimes whose floor is above the measured time: a floor no kernel can be under is not one
        for reg, r in s["regimes"].items():
            g = regs.get(reg)
            if not g or not r.get("us"):  # a site that does not run in this regime
                continue
            r["weight"] = g["weight"]
            f = (fl.get(reg) or {}).get("floor_us") or 0.0
            if f > r["us"] * (1 + FLOOR_SLACK):  # e.g. the bytes of a whole KV pool or of every expert, of which a call
                above[reg] = round(f, 4)          # reads a part: unknown, so nothing of the time counts as at the floor
                f = 0.0
            x = g["weight"] * HOUR * max(0.0, r["us"] - f) / g["wall_us"]
            lost += x
            us += g["weight"] * r["us"]
            floor += g["weight"] * f
            if x > top_lost:
                top, top_lost = reg, x
        if top is None:
            continue
        sites.append({"site": s["site"], "ref": s.get("ref"), "family": s.get("family") or "other", "phase": s.get("phase"),
                      **({"self": list(s["self"])} if s.get("self") else {}),
                      "inside": list(s.get("inside") or []), "entry": s.get("entry"), "golden": s.get("golden"), "traced": s.get("traced", True),
                      **({"unmapped": True} if s.get("unmapped") else {}),
                      "lost_s_per_h": round(lost, 4), "us": round(us, 4), "floor_us": round(floor, 4),
                      "ratio": round(us / floor, 4) if floor else None, "bound": (fl.get(top) or {}).get("bound"),
                      "top_regime": top, "regimes": s["regimes"], **({"v1": s["v1"]} if s.get("v1") else {}),
                      "floors": {k: (0.0 if k in above else round(v["floor_us"], 4)) for k, v in fl.items()},
                      **({"floor_above_measured": above} if above else {})})
    for s in sites:
        s["members"] = kernel_groups.children(sites, s["site"])
    member_floors(sites, regs)  # a region counts its members' floors (lane-v2-merge), then the ranking
    sites.sort(key=lambda s: (-s["lost_s_per_h"], s["site"]))
    return sites


COMM_PART = (("skew", "skew_ms"), ("exposed transfer", "exposed_transfer_ms"))


def message_bytes(traced: dict, reg: str, kernel: str) -> tuple[float | None, str | None]:
    """A collective call's message bytes per rank, from the traced site whose regime counted that kernel: the call's
    largest floating-point input (an op's own state tensors, such as a transport's workspace, left out). (None, None)
    when no traced site counted it."""
    for s in traced.values():
        r = (s.get("regimes") or {}).get(reg) or {}
        if kernel not in (r.get("counted") or []):
            continue
        shapes = sorted(r.get("shapes") or [], key=lambda c: -float(c.get("count") or 0))
        if not shapes:
            continue
        own = len(s.get("self") or [])
        ins = [x for x in shapes[0].get("tensors") or [] if x.get("role") == "in"]
        ins = ins[:len(ins) - own] if own else ins
        best = max((math.prod(x["shape"]) * kernel_tasks.DTYPE_BYTES.get(x.get("dtype"), 2) for x in ins
                    if x.get("shape") and str(x.get("dtype", "")).startswith(("bf16", "fp16", "f32", "float"))),
                   default=None)
        if best:
            return float(best), s["site"]
    return None, None


def comm_sites(by_regime: dict, regs: dict, traced: dict, probe: dict) -> list[dict]:
    """Sites for the collectives' own losses, from the engine job's comm windows (every rank recorded,
    arc/comm_accounting.py), one per collective kind and part: "comm <kind> skew" (floor 0: a perfectly balanced split
    waits for nobody) and "comm <kind> exposed transfer" (floor: the message bytes over the probed bus bandwidth of that
    collective, or its probed latency; 0 when the bytes or the probe are missing, said in floor_basis). They rank with
    the kernels in seconds per hour; their levers are structural (balance, overlap, chunking, fusion), never a kernel task."""
    from arc import comm_accounting as ca
    out: dict = {}
    for reg, acc in by_regime.items():
        g = regs.get(reg)
        if not g or not g.get("wall_us") or acc.get("error"):
            continue
        world = int(acc.get("world") or 0)
        # a kind whose collectives overlap on a rank (a PDL-launched kernel inside the one before it) has its exposed
        # transfer counted once over the rank's union (comm_accounting): its names' shares scale to that total
        scale = {}
        for kind, bk in (acc.get("by_kind") or {}).items():
            named = sum(float(c.get("exposed_transfer_ms") or 0.0) for c in (acc.get("collectives") or {}).values()
                        if c.get("kind") == kind)
            if str(bk.get("counted") or "").startswith("rank union") and named > 0:
                scale[kind] = float(bk.get("exposed_transfer_ms") or 0.0) / named
        for name, c in (acc.get("collectives") or {}).items():
            kind = c.get("kind") or "other"
            for part, key in COMM_PART:
                site = f"comm {kind} {part}"
                s = out.setdefault(site, {"site": site, "family": "comm", "phase": "collectives", "traced": False,
                                          "golden": None, "inside": [], "kind": kind, "part": part, "regimes": {},
                                          "floors": {}, "floor_basis": {}, "kernels": []})
                ms = float(c.get(key) or 0.0) * (scale.get(kind, 1.0) if part == "exposed transfer" else 1.0)
                r = s["regimes"].setdefault(reg, {"us": 0.0, "calls": 0.0, "shapes": []})
                r["us"] += ms * 1e3
                r["calls"] += float(c.get("calls_per_step") or 0)
                if name not in s["kernels"]:
                    s["kernels"].append(name)
                f = 0.0
                if part == "exposed transfer":
                    nbytes, src = message_bytes(traced, reg, name)
                    peak = probe.get(ca.PROBE_GBS.get(kind, ""))
                    lat = probe.get(ca.PROBE_US.get(kind, "")) or 0.0
                    calls = float(c.get("calls_per_step") or 0)
                    if nbytes and world and kind in ca.BUS_FACTOR and calls and c.get("transfer_ms"):
                        # what the link achieved, by the collective's own transfer time (waiting excluded), per rank
                        xfer_us = float(c["transfer_ms"]) * 1e3 / calls
                        s.setdefault("link", {}).setdefault(reg, {})[name] = {
                            "bytes_per_call": nbytes, "transfer_us_per_call": round(xfer_us, 3),
                            "bus_gbs": round(nbytes * ca.BUS_FACTOR[kind](world) / (xfer_us * 1e-6) / 1e9, 2),
                            "peak_gbs": peak, "calls_per_step": calls, "wait_ms": c.get("wait_ms"),
                            "exposed_ms": c.get("exposed_ms"), "hidden_ms": c.get("hidden_ms")}
                    if nbytes and peak and world and kind in ca.BUS_FACTOR:
                        per_call_us = max(nbytes * ca.BUS_FACTOR[kind](world) / (peak * 1e9) * 1e6, lat)
                        f = min(ms * 1e3, per_call_us * float(c.get("calls_per_step") or 0))
                        s["floor_basis"][reg] = (f"{nbytes:.0f} bytes per call from {src}, {peak} GB/s probed, " + (
                            f"{lat} us probed in-graph latency" if lat else "no probed in-graph latency (bandwidth only)"))
                    else:
                        s["floor_basis"][reg] = "0: message bytes or the probed bus bandwidth missing"
                s["floors"][reg] = round(float(s["floors"].get(reg, 0.0)) + f, 4)
    sites = []
    for s in out.values():
        lost = us = floor = 0.0
        top, top_lost = None, -1.0
        for reg, r in s["regimes"].items():
            g = regs[reg]
            r["weight"] = g.get("weight") or 0.0
            f = min(float(s["floors"].get(reg) or 0.0), r["us"])
            x = r["weight"] * HOUR * max(0.0, r["us"] - f) / g["wall_us"]
            lost += x
            us += r["weight"] * r["us"]
            floor += r["weight"] * f
            if x > top_lost:
                top, top_lost = reg, x
        if top is None:
            continue
        sites.append({**s, "lost_s_per_h": round(lost, 4), "us": round(us, 4), "floor_us": round(floor, 4),
                      "ratio": round(us / floor, 4) if floor else None, "bound": "network", "top_regime": top,
                      "members": [], "entry": None, "ref": None})
    return sorted(sites, key=lambda s: -s["lost_s_per_h"])


def member_floors(sites: list[dict], regs: dict) -> None:
    """A region's floor counts the ops that run inside it. Its own floor comes from the tensors it takes and returns, so
    a region that reads weights inside (run 143750's routed_experts_ep: the experts' weights, 57.9 us against 28 ms
    measured) ranked as if all of its time were lost. Per regime the floor becomes the larger of its own and the sum of
    its direct members' floors (members not inside another member), when that is not above the measured time."""
    by = {s["site"]: s for s in sites}
    for s in sites:
        desc = [c for c in s.get("members") or [] if c in by]
        if s.get("family") != "region" or not desc:
            continue
        direct = [c for c in desc if not any(d in (by[c].get("inside") or []) for d in desc if d != c)]
        floors, raised = dict(s.get("floors") or {}), {}
        for reg, r in s["regimes"].items():
            inner = sum(float((by[c].get("floors") or {}).get(reg) or 0.0) for c in direct)
            if inner > float(floors.get(reg) or 0.0) and r.get("us") and inner <= float(r["us"]) * (1 + FLOOR_SLACK):
                floors[reg] = raised[reg] = round(inner, 4)
        if not raised:
            continue
        lost = us = floor = 0.0
        for reg, r in s["regimes"].items():
            g = regs.get(reg)
            if not g or not r.get("us"):
                continue
            f = min(float(floors.get(reg) or 0.0), float(r["us"]))
            lost += g["weight"] * HOUR * max(0.0, r["us"] - f) / g["wall_us"]
            us += g["weight"] * r["us"]
            floor += g["weight"] * f
        s.update(floors=floors, floor_from_members=raised, lost_s_per_h=round(lost, 4), us=round(us, 4),
                 floor_us=round(floor, 4), ratio=round(us / floor, 4) if floor else None)


def site_us(prof: dict, w: dict) -> dict[str, float]:
    """Each site's time with the regime weights of `w`. Two measurements are only comparable with one set of weights: a
    faster engine spends a different share of its time in each regime, which would pass for a kernel's gain."""
    return {s["site"]: sum((w["regimes"].get(reg) or {}).get("weight", 0.0) * float(r.get("us") or 0) for reg, r in s["regimes"].items())
            for s in prof["sites"]}


def compare(before: dict, after: dict, site: str) -> dict:
    """A change of one site between two measurements, at the first one's weights: the site's gain, the A/A noise (how far
    the untouched sites moved, 95th percentile, at no extra GPU cost), and the time of all kernels. What runs inside the
    site, or around it, is not untouched. Totals count every op once (a fused region in place of its ops)."""
    b, a = site_us(before, before), site_us(after, before)
    near = kernel_groups.relatives(before["sites"], site) | kernel_groups.relatives(after["sites"], site)
    d = sorted(abs(100 * (a[k] / b[k] - 1)) for k in b if k not in near and k in a and b[k])
    once = {w: {s["site"] for s in kernel_groups.leaves(p["sites"])} for w, p in (("b", before), ("a", after))}
    out = {"before_us": round(b.get(site, 0.0), 4), "after_us": round(a.get(site, 0.0), 4),
           "noise_pct": round(d[min(len(d) - 1, int(0.95 * len(d)))], 3) if d else 0.0,
           "all_before_us": round(sum(v for k, v in b.items() if k in once["b"]), 4),
           "all_after_us": round(sum(v for k, v in a.items() if k in once["a"]), 4)}
    out["gain_pct"] = round(100 * (1 - out["after_us"] / out["before_us"]), 3) if out["before_us"] and out["after_us"] else None
    return out


BLIND_LANES_TEXT = ("ktask", "kernels", "ksites")  # arc/orchestrator.py BLIND_LANES


class KernelLoop:
    def __init__(self, orch):
        self.o = orch
        if self.cfg.enabled:  # every engine measurement names the commit it measured, so a stale one is seen
            measure = orch.engine_job

            def engine_job(src, tag, diagnostic, **kw):  # kw: a caller's engine_config, benchmark (stage v0)
                commit = agents.head(src)
                return {**measure(src, tag=tag, diagnostic=diagnostic, **kw), "engine_commit": commit}
            orch.engine_job = engine_job
        if orch.dry and os.environ.get("ARC_KLOOP_CRASH"):
            kernel_mocks.crash_after(orch, os.environ["ARC_KLOOP_CRASH"])

    # ---- settings and records ----------------------------------------------------------------------------------------
    @property
    def cfg(self):
        return self.o.spec.kernel_loop

    def recs(self, kind: str | None = None) -> list[dict]:
        return [r for r in self.o.read("kloop") if kind is None or r.get("kind") == kind]

    def last(self, kind: str, **match) -> dict | None:
        hits = [r for r in self.recs(kind) if all(r.get(k) == v for k, v in match.items())]
        return hits[-1] if hits else None

    def rec(self, kind: str, **kw) -> None:
        self.o.rec("kloop", kind, **kw)

    def head(self) -> str:
        return agents.head(self.o.integration()[0])

    # ---- the orchestrator's two questions ----------------------------------------------------------------------------
    def turn(self) -> None:
        """One kernel round, or nothing when the loop is off or has stopped on the engine as it is now."""
        if not self.cfg.enabled:
            return
        self.settle()
        if self.more():
            self.round()

    def prepare(self) -> None:
        """Stage v2, before any GPU job: the first ranking from stage v1's records and the site map of its hot kernels,
        committed into the integration branch, so the engine phase's own job already traces the hot ops (their shapes
        and recorded calls) and no separate measurement is needed before the first task. Once; a no-op without v1's
        records or when a site map was already tried."""
        if self.cfg.enabled:
            self.adopt_map()
        if not self.cfg.enabled or not self.cfg.profile_from or self.recs("site_map"):
            return
        prof = self.profile()
        if prof.get("source") != "v1":
            return
        gaps = self.rank(prof)
        unmapped = self.unmapped(gaps)
        if unmapped:
            self.map_sites(prof, unmapped)

    def more(self) -> bool:
        """Whether another kernel round could still do something: not stopped, or stopped on another engine, or a resume
        asked to trace again what the stop left untraced (retrace_due)."""
        if not self.cfg.enabled:
            return False
        stop = self.last("stop")
        if stop is None or self.open_round() or self._retrace_after(stop):
            return True
        if self.void_stop(stop):
            return True  # a stop on a measurement that timed nothing decided nothing: measure again
        if stop["verdict"] == "rounds" and self.rounds_measured() < self.cfg.max_rounds and not self.rounds_capped():
            return True  # stopped when rounds that measured nothing still counted (run 143750, 2026-12-04)
        return stop["verdict"] not in ("rounds", "budget") and stop.get("commit") != self.head()

    UNTRACED = "no traced shapes"  # a stop's open gap that no task could take: the tracer did not reach its op

    def untraced(self, stop: dict | None = None) -> list[dict]:
        """The open gaps of the last stop that stayed untraced and cost at least min_lost_s_per_h each."""
        stop = stop or self.last("stop") or {}
        return [g for g in stop.get("open") or [] if str(g.get("how", "")).startswith(self.UNTRACED)
                and float(g.get("lost_s_per_h") or 0) >= self.cfg.min_lost_s_per_h]

    def _retrace_after(self, rec: dict | None) -> bool:
        r = self.last("retrace")
        return bool(r and rec and r.get("t", "") >= rec.get("t", ""))

    def retrace_due(self) -> bool:
        """A resumed run whose kernel loop stopped with gaps it could not trace (Inkling v2, 2026-12-04: the job snapshot
        left out arc_kernels, so the tracer never ran): the loop reopens once per stop and measures the engine again before
        it ranks. False when the stop left nothing untraced, or a retrace was already asked after it."""
        stop = self.last("stop")
        return bool(self.cfg.enabled and stop and self.untraced(stop) and not self._retrace_after(stop))

    def retrace_open(self) -> bool:
        """A retrace was asked after the last stop and has not measured the engine yet (no profile since): a process that
        takes over the run (a reload's successor, a second resume) must reopen the loop to finish it."""
        r, stop, prof = self.last("retrace"), self.last("stop"), self.last("profile")
        return bool(self.cfg.enabled and r and self._retrace_after(stop) and not (prof and prof.get("t", "") >= r.get("t", "")))

    def ask_retrace(self, why: str) -> None:
        gaps = self.untraced()
        self.rec("retrace", sites=[g["site"] for g in gaps], lost_s_per_h=round(sum(float(g["lost_s_per_h"]) for g in gaps), 1),
                 why=why, summary=f"retrace on resume: {len(gaps)} gap(s) the last stop left untraced "
                                  f"({sum(float(g['lost_s_per_h']) for g in gaps):,.1f} s per hour); {why}")

    def rounds_measured(self) -> int:
        """Rounds in which a task measured a kernel. A round whose every task measured nothing (NOT_RUN: refused, not
        run, failed) does not use up the spec's max_rounds: run 143750 spent all 4 on references that could not be
        checked and stopped with nothing measured and 3,417 s per hour open."""
        verdicts: dict = {}
        for x in self.recs("task_done"):
            verdicts.setdefault(x["round"], []).append(x["verdict"])
        return sum(1 for r in self.recs("round_done") if any(v not in NOT_RUN for v in verdicts.get(r["round"], [])))

    def rounds_capped(self) -> bool:
        """Every round, measured or not, is capped at ROUND_CAP times max_rounds, so refusals alone end the loop too."""
        return len(self.recs("round_start")) >= ROUND_CAP * self.cfg.max_rounds

    def open_round(self) -> dict | None:
        starts = self.recs("round_start")
        done = {r["round"] for r in self.recs("round_done")}
        return starts[-1] if starts and starts[-1]["round"] not in done else None

    def settle(self) -> None:
        """On entering: a kar driver that died with an earlier orchestrator is judged interrupted (its task runs again
        under a new request), and any of its processes still alive are stopped first, so one folder has one driver."""
        kar = self.o.read("kar")
        judged = {r["request"] for r in kar if r.get("kind") == "kar_verdict"}
        for r in kar:
            if r.get("kind") != "kar_started" or r["request"] in judged or r["request"] in self.o.kar_runs \
                    or not TASK_TAG.search(r["request"]):
                continue
            self.stop_orphans(self.o.dir / "kar" / r["agent"])
            judged.add(r["request"])
            self.o.rec("kar", "kar_verdict", request=r["request"], agent=r["agent"], status="interrupted", rc=None,
                       minutes=0, task=r["agent"], op=r["agent"],
                       log_tail="the orchestrator stopped while kar ran; the task runs again under a new request")

    @staticmethod
    def stop_orphans(run_root: Path) -> None:
        for p in Path("/proc").glob("[0-9]*"):
            try:
                cwd = os.readlink(p / "cwd")
                if cwd.startswith(str(run_root) + os.sep) and int(p.name) != os.getpid():
                    agents.stop(os.getpgid(int(p.name)))
            except (OSError, ValueError):
                continue

    def mocked(self, name: str, params: dict, res: dict) -> dict:
        """Dry runs: the mock engine with the tree's kernels, and kar on a task the loop wrote (arc/kernel_mocks.py)."""
        if not self.cfg.enabled:
            return res
        if name == "kar":
            return kernel_mocks.make(params.get("path") or "") or res
        return kernel_mocks.overlay(self.o, params, res) if name == "resin" and not res.get("error") else res

    # ---- measurement -------------------------------------------------------------------------------------------------
    def link_probe(self) -> dict:
        """The collectives' bus bandwidth and latency for the comm sites' floors (arc/hwprofile.py: the hardware probe's
        measurement in the KB, else the datasheet), {} on one GPU or when they cannot be read."""
        o = getattr(self, "o", None)
        hw = getattr(getattr(o, "spec", None), "hardware", None)
        if hw is None or int(hw.count) < 2:
            return {}
        try:
            from arc import hwprofile
            got = hwprofile.resolve(hw.gpu, int(hw.count), hwprofile.measured(hw.gpu, int(hw.count), 30))
        except Exception:  # noqa: BLE001 - the floors fall back to 0, said in floor_basis
            return {}
        return {q: got[q]["value"] for q in ("allreduce_gbs", "alltoall_gbs", "allgather_gbs", "allreduce_graph_us",
                                             "alltoall_graph_us") if q in got and got[q].get("value")}

    def probe(self) -> dict:
        """The GPU's measured rates: probed once per run and again when a kernel beat a floor (round `again`). A probe
        whose job ended without rates (the spec sheet stands in) is asked again at the next call, at most
        PROBE_RETRIES times a round, under a request name of its own."""
        done = self.recs("probe")
        again = len(self.recs("floor_beaten"))
        retry = 0
        if done and done[-1]["again"] >= again:
            tries = sum(1 for r in done if r["again"] == done[-1]["again"])
            if self.o.dry or kernel_tasks.probed(done[-1]["probe"]) or tries > PROBE_RETRIES:
                return done[-1]["probe"]
            retry = tries
        if self.o.dry:
            p = kernel_mocks.probe(self.o.spec)
        else:
            v, out = self.box(f"kt-r0-probe{again}" + (f"-retry{retry}" if retry else ""), "probe",
                              {"kernel_probe.py": (ROOT / "arc" / "kernel_probe.py").read_text()},
                              ["python", "kernel_probe.py", "--out", "probe.json"], ["probe.json"], 600)
            p = {}
            if v.get("status") == "ok" and out:
                try:
                    p = json.loads((out / "probe.json").read_text())
                except (OSError, ValueError):
                    p = {}
            if not kernel_tasks.probed(p):
                p = {**kernel_tasks.spec_sheet(self.o.spec.gpu()), "why": f"probe job {v.get('status')}: {p.get('why')}"}
        self.rec("probe", again=again, retry=retry, probe=p,
                 summary=f"GPU rates{f' (retry {retry})' if retry else ''}: {p.get('source')}; DRAM {p.get('dram_gbs')} "
                         f"GB/s, launch {p.get('launch_us')} us")
        return p

    def profile(self) -> dict:
        """The engine as it is now. The first one, when the spec names stage v1's records (kernel_loop.profile_from), is
        those records, if they are of this engine. Adopts the orchestrator's own measurement when it measured exactly this
        engine; else the one on record is stale, and the engine is measured again before anything is ranked."""
        head, last = self.head(), self.last("profile")
        if last and not self.void(last) and last.get("op_model", 1) != kernel_tasks.OP_MODEL and last.get("source") != "v1":
            last = self.refloor(last)  # the same measurement, its floors from the current op model
        if last and self.unrecorded(last):
            return self.remeasure(f"kt-r{len(self.recs('round_start'))}-remeasure{len(self.recs('remeasured'))}",
                                  f"the tracer records calls differently now (format {TRACE_FORMAT}, the profile's "
                                  f"{last.get('trace_format') or 1}): "
                                  f"{', '.join(s['site'] for s in self.unrecorded(last))[:200]} measured again")
        if last and last["commit"] == head and not self.old(last) and not self._retrace_after(last) and not self.void(last):
            return last
        if last and self._retrace_after(last):  # a retrace: the engine as it is, measured again with the tracer installed
            return self.remeasure(f"kt-r{len(self.recs('round_start'))}-remeasure{len(self.recs('remeasured'))}",
                                  "a retrace: the last profile left gaps untraced")
        if last is None and self.cfg.profile_from:
            got = self.from_v1(head)
            if got is not None:
                return got
        res = self.o.baseline()
        if res.get("engine_commit") and self.tree(res["engine_commit"]) == self.tree(head) and not (last and last["commit"] == head):
            return self.record_profile(res, head, "the orchestrator's own measurement of this engine")
        have = (last or {}).get("commit") or res.get("engine_commit")
        why = "the profile on record is too old" if have == head else \
            f"the engine moved: the last measurement is of {str(have)[:12]}, the engine is at {head[:12]}"
        if not self.last("profile_stale", head=head, have=have):
            self.rec("profile_stale", head=head, have=have, why=why, summary=f"re-measuring before ranking: {why}")
        return self.remeasure(f"kt-r{len(self.recs('round_start'))}-remeasure{len(self.recs('remeasured'))}", why)

    @staticmethod
    def tree(commit: str) -> str:
        """The content of a commit: a merge and its revert leave the engine that was measured before."""
        p = subprocess.run(["git", "rev-parse", f"{commit}^{{tree}}"], cwd=str(ROOT), capture_output=True, text=True)
        return p.stdout.strip() if p.returncode == 0 else commit

    @staticmethod
    def engine_tree(commit: str, cwd: Path = ROOT) -> str:
        """What a measurement from another checkout measured, for records made outside this run (stage v1's): the
        engine's code, the loop's kernels and site map, the levers' files, the engine settings and the model's named
        settings (ENGINE_PATHS). The app's own code (the orchestrator, the profile tools) is not part of it."""
        parts = []
        for path in ENGINE_PATHS:
            p = subprocess.run(["git", "rev-parse", f"{commit}:{path}"], cwd=str(cwd), capture_output=True, text=True)
            got = p.stdout.strip() if p.returncode == 0 else "-"
            if got != "-" and path in SETTINGS_FILES:  # the settings it runs with, not the notes written beside them
                body = subprocess.run(["git", "show", f"{commit}:{path}"], cwd=str(cwd), capture_output=True, text=True).stdout
                try:
                    got = kernel_tasks.sha(json.dumps(_runtime(json.loads(body)), sort_keys=True))
                except ValueError:
                    pass
            parts.append(f"{path}={got}")
        if all(x.endswith("=-") for x in parts):  # not a commit of this repository
            return commit
        return kernel_tasks.sha("\n".join(parts))

    def from_v1(self, head: str) -> dict | None:
        """Stage v1's records as the first profile: their ranking (each kernel against its share of v0.5's bound) and
        every kernel's time, if they measured this engine. Used to rank and to map sites; a gate's gain is never judged
        against them (another tool and other prompts): the engine is measured by its own job first."""
        folder = Path(self.cfg.profile_from)
        folder = folder if folder.is_absolute() else ROOT / folder
        from arc import kernel_v1
        repo = subprocess.run(["git", "rev-parse", "--show-toplevel"], cwd=str(folder), capture_output=True, text=True).stdout.strip()
        made = subprocess.run(["git", "log", "-1", "--format=%H", "--", "."], cwd=str(folder), capture_output=True,
                              text=True).stdout.strip()
        theirs, ours = (self.engine_tree(made, Path(repo)) if made else "not in git"), self.engine_tree(head)
        if theirs != ours:
            if not self.last("v1_refused"):
                self.rec("v1_refused", folder=str(folder), made=made, head=head, summary=(
                    f"stage v1's records in {folder} are of another engine (commit {made[:12] or 'unknown'}): the engine "
                    "is measured again instead"))
            return None
        try:
            res = kernel_v1.engine_result(folder, self.o.dir / "kloop" / "v1")
        except (kernel_v1.V1Error, OSError, ValueError, KeyError) as e:
            self.rec("v1_refused", folder=str(folder), made=made, head=head, summary=f"stage v1's records could not be read: {e}"[:300])
            return None
        res["engine_commit"] = head
        return self.record_profile(res, head, f"stage v1's records ({folder.name}, made at {made[:12]}, the same engine "
                                              f"as {head[:12]}), each kernel against its share of v0.5's bound", source="v1")

    def traffic(self) -> dict | None:
        """How the served traffic splits the GPUs' time between prompt reading and decoding (the regime weights): the
        run's workload accounting when it has one, else stage v2's own split from its measured v0 point and prompt
        chunks (KernelLoop.share_from), else None (the loop's default split)."""
        t = self.last("traffic_share")
        if t and t.get("cells"):  # the fixed benchmark's own measured traffic (spec.kernel_loop.traffic_from)
            return {"cells": t["cells"]}
        wr = self.o.workload_regime()
        if wr:
            return wr
        if t and t.get("prefill_share") is not None:
            return {"shares": {int(c): v for c, v in t["shares"].items()}, "prefill_share": t["prefill_share"],
                    "prefill_split": t.get("prefill_split") or {}}
        return None

    @staticmethod
    def share_from(point: dict, conc: int, chunks: list[dict], gpus: int) -> dict:
        """The prompt-reading share of the GPUs' time under the served traffic, from measured inputs: prompt tokens read
        per second (the load's input tokens per second, times one minus its prefix-cache hit rate) times the time one
        chunk takes, per chunk token. `chunks`: prompt chunks measured at depths ({name, tokens, depth, wall_ms}); with
        several, the uncached tokens are taken as spread evenly over the depths between them (a cold prompt is read from
        its start, an appended turn deep), so a chunk costs their mean time and each regime gets its part of the
        prompt-reading time (prefill_split). Recorded with its inputs; a missing input says why."""
        chunks = sorted((c for c in chunks if isinstance(c.get("wall_ms"), (int, float)) and c.get("tokens")),
                        key=lambda c: c.get("depth") or 0)
        out = {"conc": conc, "chunks": [{k: c.get(k) for k in ("name", "tokens", "depth", "wall_ms")} for c in chunks],
               "tput_per_gpu": point.get("tput_per_gpu"), "output_tput_per_gpu": point.get("output_tput_per_gpu"),
               "cache_hit_rate": point.get("cache_hit_rate"), "gpus": gpus,
               "formula": "share = (tput - output) x gpus x (1 - hit) x mean(chunk_s / chunk_tokens)",
               "assumed": "uncached prompt tokens spread evenly over the measured depths; a chunk's time linear in depth"}
        need = ("tput_per_gpu", "output_tput_per_gpu", "cache_hit_rate")
        missing = [k for k in need if not isinstance(out.get(k), (int, float))] + ([] if chunks else ["prompt chunk"])
        if missing:
            return {**out, "prefill_share": None, "why": f"not measured: {', '.join(missing)}"}
        uncached = (out["tput_per_gpu"] - out["output_tput_per_gpu"]) * gpus * (1 - out["cache_hit_rate"])
        per_tok = [c["wall_ms"] / 1000 / c["tokens"] for c in chunks]
        share = min(1.0, uncached * sum(per_tok) / len(per_tok))
        split = {c["name"]: round(x / sum(per_tok), 4) for c, x in zip(chunks, per_tok)}
        return {**out, "uncached_tok_s": round(uncached, 1), "prefill_share": round(share, 4),
                "shares": {str(conc): round(share, 4)}, "prefill_split": split}

    def measured(self, commit: str) -> dict | None:
        """The last profile of `commit` that a gain can be judged against: the engine job's own, never stage v1's."""
        hits = [r for r in self.recs("profile") if r["commit"] == commit and r.get("source", "engine job") != "v1"]
        last = hits[-1] if hits else self.last("profile", commit=commit)
        return last if last and last.get("source", "engine job") != "v1" else None

    def refloor(self, last: dict) -> dict:
        """A profile recorded under an older op model (kernel_tasks.OP_MODEL), floored again: the same measurement, the
        same probe, each site's floor, bound and lost time from the current model, recorded as a new profile with the
        floors before and after for every site that moved."""
        import copy
        comm = [s for s in last["sites"] if s.get("family") == "comm"]  # floored from the bus, not an op model: kept
        sites = floored(copy.deepcopy([s for s in last["sites"] if s.get("family") != "comm"]), last["regimes"], last["probe"])
        n = len(self.recs("profile"))
        was = {s["site"]: s for s in last["sites"]}
        moved = [{"site": x["site"], "floor_us": [was[x["site"]]["floor_us"], x["floor_us"]],
                  "bound": [was[x["site"]].get("bound"), x.get("bound")], "ratio": [was[x["site"]].get("ratio"), x.get("ratio")],
                  "lost_s_per_h": [was[x["site"]]["lost_s_per_h"], x["lost_s_per_h"]],
                  "floors": [was[x["site"]].get("floors"), x.get("floors")]}
                 for x in sites if x["site"] in was and (x["floor_us"], x.get("bound")) != (was[x["site"]]["floor_us"], was[x["site"]].get("bound"))]
        lost = round(sum(x["lost_s_per_h"] for x in kernel_groups.leaves(sites)), 4)
        self.rec("profile", **{**{k: v for k, v in last.items() if k not in ("t", "kind", "summary")}, "id": f"P{n}",
                               "sites": sites + comm, "lost_s_per_h": lost, "op_model": kernel_tasks.OP_MODEL,
                               "refloored_from": last["id"], "how": f"{last['how']}; floored again with op model "
                                                                     f"{kernel_tasks.OP_MODEL} (was {last.get('op_model', 1)})",
                               "floors_moved": moved},
                 summary=f"P{n}: {last['id']}'s measurement floored again with op model {kernel_tasks.OP_MODEL}: "
                         f"{last['lost_s_per_h']:.1f} -> {lost:.1f} s per hour above the floors; "
                         + "; ".join(f"{m['site'][:48]} floor {m['floor_us'][0]:,.0f} -> {m['floor_us'][1]:,.0f} us "
                                     f"({m['bound'][0]} -> {m['bound'][1]})" for m in moved[:3]))
        return self.last("profile")

    @staticmethod
    def unrecorded(prof: dict) -> list[dict]:
        """Traced sites a measurement now records differently, in a profile from an older tracer: format 1, sites without
        recorded calls (TRACE_FORMAT 2 records paged calls compacted); format 2, sites with recordings, which may hold
        paged calls read from a captured graph's reused buffers (TRACE_FORMAT 3 drops those)."""
        if int(prof.get("trace_format") or 1) >= TRACE_FORMAT or prof.get("source") == "v1":
            return []
        if int(prof.get("trace_format") or 1) >= 2:  # format 3 drops recordings format 2 kept (paged_valid): measure again
            return [s for s in prof.get("sites") or [] if s.get("traced") and s.get("golden")]
        return [s for s in prof.get("sites") or [] if s.get("traced") and "golden" in s and not s.get("golden")]

    @staticmethod
    def void(prof: dict | None) -> bool:
        """A profile that timed no kernel at all (every regime of its measurement failed): not a measurement. Recorded
        before this check existed (run 1204-013634's P1); record_profile refuses one now."""
        return bool(prof) and not prof.get("sites")

    def void_stop(self, stop: dict | None = None) -> bool:
        """The last stop was made on a profile that timed nothing (void): it decided nothing, and a resume reopens the
        loop (Orchestrator.run)."""
        stop = stop or self.last("stop")
        return bool(stop and stop.get("profile") and self.void(self.last("profile", id=stop["profile"])))

    def old(self, prof: dict) -> bool:
        return time.time() - float(prof.get("at") or 0) > self.cfg.profile_max_age_h * 3600

    def remeasure(self, tag: str, why: str) -> dict:
        """Measure the integration head as it is and make that the run's baseline."""
        integ, branch = self.o.integration()
        head = agents.head(integ)
        res = self.o.engine_job(integ, tag=tag, diagnostic=True)
        if res.get("error"):
            raise RuntimeError(f"re-measuring the engine failed: {res['error'][:300]}")
        self.o.rec("loop", "integration", round=self.o.round_no, branch=branch, merged=[], commit=head, verdict="remeasured",
                   reason=why, result=res)
        self.o.record_points(res, role="ours", round_no=self.o.round_no, tag=tag)
        self.o.account(res, round_no=self.o.round_no, tag=tag)
        self.rec("remeasured", tag=tag, commit=head, why=why)
        return self.record_profile(res, head, f"re-measured: {why}")

    def record_profile(self, res: dict, commit: str, how: str, source: str = "engine job") -> dict:
        p = build_profile(res, self.traffic(), {**self.probe(), **self.link_probe()}, self.kernel_names())
        if not p["sites"]:  # never a stop on nothing: the measurement failed, and the run says how
            step = res.get("step") or {}
            errs = sorted({str(r.get("error"))[:200] for r in (step.get("regimes") or []) + (step.get("prefill_errors") or [])
                           if r.get("error")})
            raise RuntimeError(f"the measurement of {commit[:12]} timed no kernel ({how}); its regimes' errors: "
                               + ("; ".join(errs) or "none recorded"))
        p["source"] = source  # "v1": ranks and maps sites, never the base of a gain (comparable() is False)
        for s in p["sites"]:  # a recording the engine job brought home, by its path in the run's artifacts
            if s.get("golden") and not os.path.isabs(s["golden"]):
                hit = next((a for a in res.get("artifacts") or [] if a.endswith("/" + s["golden"])), None)
                s["golden"] = str(ROOT / hit) if hit else None
        broken = [s for s in p["sites"] if s["floor_us"] and s["us"] < 0.98 * s["floor_us"]]
        n = len(self.recs("profile"))
        for s in broken:
            if not self.last("floor_beaten", site=s["site"]):
                self.rec("floor_beaten", site=s["site"], measured_us=s["us"], floor_us=s["floor_us"], profile=f"P{n}",
                         summary=f"{s['site']} measured {s['us']:.2f} us, under its floor of {s['floor_us']:.2f} us: that floor is "
                                 "wrong; the GPU's rates are probed again and this gap cannot close on it")
        self.rec("profile", id=f"P{n}", commit=commit, how=how, at=time.time(), **p,
                 summary=f"P{n} of {commit[:10]}: {p['lost_s_per_h']:.1f} s per hour above the kernel floors; largest: "
                         + ", ".join(f"{s['site']} {s['lost_s_per_h']:.1f}" for s in p["sites"][:3]))
        return self.last("profile")

    # ---- ranking and ending gaps -------------------------------------------------------------------------------------
    def dones(self, site: str) -> list[dict]:
        return [r for r in self.recs("task_done") if r["site"] == site]

    def ended(self, s: dict) -> dict | None:
        """The record that ended this site's gap, while its numbers still hold (10% either way in any regime, and it did
        not grow past `too small`); else it is open again."""
        ends = [r for r in self.recs() if r.get("kind") in ("gap_closed", "gap_stopped", "gap_reopened") and r["site"] == s["site"]]
        if not ends or ends[-1]["kind"] == "gap_reopened":
            return None
        e, now = ends[-1], self.by_regime(s)
        moved = max((abs(x / y - 1) for reg, was in e["by_regime"].items() for x, y in zip(now.get(reg) or was, was) if y), default=0.0)
        grew = e.get("how") == "too_small" and s["lost_s_per_h"] >= self.cfg.min_lost_s_per_h
        rewritten = e.get("how") in ("could_not_run", "no_reference") and e.get("task_format", 1) != kernel_tasks.TASK_FORMAT
        miscounted = (e.get("how") == "could_not_run" and not rewritten and len(self.not_run(s["site"])) < MAX_NOT_RUN
                      and any(r["site"] == s["site"] and r["t"] <= e["t"] for r in self.recs("gap_reopened")))
        if miscounted:  # stopped on tasks from before its last reopening (counted before not_run() cut at it)
            self.rec("gap_reopened", site=s["site"], moved_pct=0.0, measured_us=s["us"], floor_us=s["floor_us"],
                     lost_s_per_h=s["lost_s_per_h"], task_format=kernel_tasks.TASK_FORMAT,
                     summary=f"{s['site']}: its stop counted tasks from before it was opened again: open again")
            return None
        if rewritten:  # tasks are written another way now: the site gets them again
            self.rec("gap_reopened", site=s["site"], moved_pct=0.0, measured_us=s["us"], floor_us=s["floor_us"],
                     lost_s_per_h=s["lost_s_per_h"], task_format=kernel_tasks.TASK_FORMAT,
                     summary=f"{s['site']}: tasks are written another way now (format {kernel_tasks.TASK_FORMAT}): open again")
            return None
        if moved > 0.10 or grew:
            self.rec("gap_reopened", site=s["site"], moved_pct=round(100 * moved, 2), measured_us=s["us"], floor_us=s["floor_us"],
                     lost_s_per_h=s["lost_s_per_h"], summary=f"{s['site']}: " + (f"it now costs {s['lost_s_per_h']:.1f} s per hour"
                     if grew else f"its numbers moved {100 * moved:.0f}%") + f" since it was {e['kind'][4:]}; open again")
            return None
        return e

    @staticmethod
    def by_regime(s: dict) -> dict[str, list[float]]:
        return {reg: [round(float(r["us"]), 4), round(float((s.get("floors") or {}).get(reg) or 0), 4)]
                for reg, r in s["regimes"].items() if r.get("us")}

    def streak(self, site: str) -> list[dict]:
        """The latest attempts on a site without an accepted gain."""
        out = []
        for r in reversed(self.dones(site)):
            if r["verdict"] == "merged":
                break
            if r["verdict"] not in NOT_RUN:
                out.append(r)
        since = [r for r in self.recs("gap_reopened") if r["site"] == site]
        cut = since[-1]["t"] if since else ""
        return [r for r in reversed(out) if r["t"] >= cut]

    def not_run(self, site: str) -> list[dict]:
        """The latest tasks on a site that could not run, in a row, since the site was last opened again (as streak()
        counts): run 1204-013634's attention gap was opened again for a new task format and stopped in the same second
        on the three tasks the old format could not run."""
        out = []
        for r in reversed(self.dones(site)):
            if r["verdict"] not in NOT_RUN:
                break
            out.append(r)
        since = [r for r in self.recs("gap_reopened") if r["site"] == site]
        cut = since[-1]["t"] if since else ""
        return [r for r in out[::-1] if r["t"] >= cut]

    def rank(self, prof: dict) -> list[dict]:
        """The open kernel gaps, most seconds lost first. Ends the ones their numbers end, on the record."""
        tol, out = self.cfg.floor_tol, []
        beaten = {r["site"] for r in self.recs("floor_beaten")}
        for s in prof["sites"]:
            if s["family"] not in (*kernel_tasks.KERNEL_FAMILIES, "region", "unknown", "comm"):
                continue  # fusion targets: proposed as structural levers
            if self.ended(s):
                continue
            base = dict(site=s["site"], measured_us=s["us"], floor_us=s["floor_us"], ratio=s["ratio"] or 0.0,
                        lost_s_per_h=s["lost_s_per_h"], profile=prof["id"], floor_probed=prof["floor_probed"],
                        by_regime=self.by_regime(s))
            att = [{k: r.get(k) for k in ("task", "verdict", "gain_pct", "reason")} for r in self.dones(s["site"])
                   if r["verdict"] not in NOT_RUN]
            streak = self.streak(s["site"])
            idle = self.not_run(s["site"])
            if s["ratio"] and s["ratio"] <= 1 + tol and prof["floor_probed"] and s["site"] not in beaten and not s.get("v1") \
                    and not s.get("floor_above_measured"):
                self.end("gap_closed", **base, tolerance=tol, attempts=att,
                         why=f"measured {s['us']:.2f} us against a probed floor of {s['floor_us']:.2f} us")
            elif s["lost_s_per_h"] < self.cfg.min_lost_s_per_h:
                self.end("gap_stopped", **base, attempts=att, how="too_small",
                         why=f"all of it is {s['lost_s_per_h']:.2f} s per hour, under {self.cfg.min_lost_s_per_h:g}")
            elif streak and streak[-1]["verdict"] == "blocked":
                self.end("gap_stopped", **base, attempts=att, how="waiting_on_review",
                         why=f"a kernel measured {streak[-1].get('gain_pct') or 0:+.2f}% passed its gate and waits on its review "
                             f"({streak[-1]['reason'][:120]}); no second kernel is built on the same base meanwhile")
            elif self.references_used_up(s["site"]):
                self.end("gap_stopped", **base, attempts=att, how="no_reference", task_format=kernel_tasks.TASK_FORMAT,
                         why=f"its {self.cfg.max_attempts} written references were refused under this task format "
                             f"({self.references_used_up(s['site'])[:160]}); {s['lost_s_per_h']:.1f} s per hour stay open "
                             "until the task format changes")
            elif len(idle) >= MAX_NOT_RUN:
                self.end("gap_stopped", **base, attempts=att, how="could_not_run", failures=[r["reason"][:200] for r in idle],
                         task_format=kernel_tasks.TASK_FORMAT,
                         why=f"{len(idle)} tasks in a row could not run, so nothing was measured about this kernel "
                             f"({idle[-1]['reason'][:120]}); {s['lost_s_per_h']:.1f} s per hour stay open")
            elif len(streak) >= self.cfg.no_progress_rounds:
                best = max((r.get("gain_pct") or 0.0 for r in streak), default=0.0)
                self.end("gap_stopped", **base, attempts=att, how="no_progress", best_gain_pct=best, needed_pct=self.cfg.min_gain_pct,
                         why=f"{len(streak)} attempts in a row without an accepted gain (best measured {best:+.2f}%, needed "
                             f"{self.cfg.min_gain_pct:g}%); {s['lost_s_per_h']:.1f} s per hour stay open")
                self.escalate(s)
            elif len(att) >= self.cfg.max_tasks_per_gap:
                self.end("gap_stopped", **base, attempts=att, how="attempts", why=f"{len(att)} attempts used; "
                                                                                 f"{s['lost_s_per_h']:.1f} s per hour stay open")
                self.escalate(s)
            else:
                out.append({**s, "why_not": self.why_not(s)})
        return kernel_groups.arms(out, self.recs("task_done"), self.splits(prof))

    @staticmethod
    def why_not(s: dict) -> str | None:
        """Why a gap cannot be tasked, or None. A task's reference and kernel are checked against the engine's recorded
        calls, so a site the tracer measured but kept no calls of (golden missing: its inputs were over the tracer's
        limit) cannot be checked: run 143750 spent a round on moe_a2a_transport (a 315 MB workspace) to learn that."""
        if s.get("family") == "comm":
            return ("a collective's own loss: its levers are structural (balance the work before it, overlap it with "
                    "compute, chunk it, fuse it), proposed by the structural pass, not a kernel task")
        if not (s["traced"] and all(r.get("shapes") for r in s["regimes"].values())):
            return "no traced shapes: the engine's tracer is off or did not reach this op"
        if "golden" in s and not s["golden"]:
            return "no recorded calls: the tracer kept none of this op's inputs (over its size limit), so no task can be checked"
        return None

    def references_used_up(self, site: str) -> str | None:
        """The last refusal, when every written reference of a site was refused under this task format and none was
        accepted since: the site cannot be tasked until the format changes. None otherwise."""
        refused = [x for x in self.recs("reference_refused") if x["site"] == site
                   and x.get("task_format", 1) == kernel_tasks.TASK_FORMAT]
        if len(refused) < self.cfg.max_attempts or self.last("reference", site=site):
            return None
        return str(refused[-1].get("why") or "refused")

    def known(self) -> dict[str, list[str]]:
        """Which regions each op was ever seen inside of."""
        return {s["site"]: s["inside"] for p in self.recs("profile") for s in p["sites"] if s.get("inside")}

    def splits(self, prof: dict) -> list[dict]:
        """The ops of fused regions whose own attempts stopped paying, as they were last measured: taking one back out, with
        a new kernel of its own, is a choice too. Once per op and fused kernel."""
        out, now = [], {s["site"] for s in prof["sites"]}
        for s in prof["sites"]:
            e = self.ended(s) if s["family"] == "region" and not s.get("members") else None
            if not e or e["kind"] != "gap_stopped" or e.get("how") not in ("no_progress", "attempts"):
                continue
            for site in sorted(k for k, v in self.known().items() if s["site"] in v and k not in now):
                was = next(p for p in reversed(self.recs("profile")) if any(x["site"] == site for x in p["sites"]))
                x = next(x for x in was["sites"] if x["site"] == site)
                if not any(d.get("approach") == "split" for d in self.dones(site)):
                    out.append({**x, "unfuse": s["site"], "was": was["id"], "why_not": None})
        return out

    def end(self, kind: str, **kw) -> None:
        body = closing_numbers({"kind": kind, **kw})
        self.rec(kind, **{k: v for k, v in body.items() if k != "kind"}, summary=f"{kw['site']}: {kind[4:]}: {kw['why']}"[:300])

    def escalate(self, s: dict) -> None:
        """A kernel that stopped improving on its own becomes a structural question."""
        self.propose([{"lever": f"Change what surrounds {s['site']}: fuse it with its neighbours or remove calls to it",
                       "lane": "step", "phase": s.get("phase"), "regime": s.get("top_regime"), "lost_s_per_h": s["lost_s_per_h"],
                       "est_gain_pct": round(100 * s["lost_s_per_h"] / HOUR, 2), "cause": "kernel_stopped",
                       "evidence": f"kernel attempts stopped paying; {s['lost_s_per_h']:.1f} s per hour above its floor remain",
                       "numbers": {"us": s["us"], "floor_us": s["floor_us"]}}])

    def propose(self, items: list[dict]) -> int:
        """Structural proposals as levers (the same stream and lanes an agent's proposals use), once per name; a cause
        whose bound is small stays on record and is not proposed."""
        from arc.orchestrator import LEVER_LANES
        known, n = set(self.o.lever_states()), 0
        for it in items:
            ok = it["lane"] in LEVER_LANES and self.o.spec.lanes.enabled(it["lane"]) and it["lever"] not in known and \
                (it["lost_s_per_h"] is None or it["lost_s_per_h"] >= self.cfg.min_lost_s_per_h)
            if not ok:
                continue
            known.add(it["lever"])
            n += 1
            self.o.rec("levers", "lever_proposed", lever=it["lever"], lane=it["lane"], phase=it["phase"], regime=it["regime"],
                       est_gain_pct=it["est_gain_pct"], evidence=(it["evidence"] + (
                           "" if it["lost_s_per_h"] is None else f" (bound: {it['lost_s_per_h']:.1f} s per hour)"))[:1000],
                       provides=[], status="proposed", source="kernel-loop",
                       approach=kernel_groups.CAUSE.get(it.get("cause")) or kernel_groups.approach_of(it))
        return n

    # ---- one round -----------------------------------------------------------------------------------------------------
    def spent(self) -> float:
        """What the kernel loop's own jobs have cost: its kar runs, boxes, gates, merges and re-measurements."""
        usd = 0.0
        for r in self.o.read("jobs"):
            tag = str(r.get("tag") or r.get("request") or "")
            if not TASK_TAG.search(tag):
                continue
            if r.get("kind") == "job_done":
                usd += float(r.get("sim_minutes") or r.get("minutes") or 0) / 60 * self.o.price_h
            elif r.get("kind") == "job_verdict" and not self.o.dry:
                usd += float(r.get("usd") or 0)
        return round(usd, 4)

    def budget(self) -> float:
        return self.cfg.budget_usd if self.cfg.budget_usd is not None else 0.3 * self.o.spec.budget_usd

    def task_cost(self) -> float:
        return self.o.job_cost("kar") + 2 * self.o.job_cost("resin")  # kar, the gate, the merge's re-measurement

    def round(self) -> None:
        serve = getattr(self.o, "serve_operator_jobs", None)
        if serve and not getattr(self.o, "dry", False):  # an operator's job between rounds (runs.request_job)
            serve()
        r = self.open_round()
        if r is None:
            prof = self.profile()
            gaps = self.rank(prof)
            n = len(self.recs("round_start")) + 1
            if not self.last("structural", profile=prof["id"]):
                items = kernel_structural.propose({**prof, "sites": kernel_groups.leaves(prof["sites"])}, self.o.latest_signals(), self.o.baseline().get("step"),
                                                  self.o.spec.model_dump())
                added = self.propose(items)
                self.rec("structural", profile=prof["id"], items=items, proposed=added,
                         summary=f"{len(items)} structural causes measured, {added} new lever(s); largest: "
                                 + "; ".join(f"{i['cause']} {i['lost_s_per_h']}" for i in items[:3]))
            unmapped = self.unmapped(gaps)
            if unmapped and self.map_sites(prof, unmapped):
                return  # the next turn measures the engine with its tracer on
            stop = self.stopping(n, prof, gaps)
            if stop:
                self.rec("stop", commit=self.head(), profile=prof["id"], **stop)
                self.o.log(f"kernel loop: {stop['verdict']}: {stop['reason']}")
                return
            open_ = self.o.decider.kernel_order(n, prof, [s for s in gaps if not s["why_not"]])  # arc/decider.py; as it is when off
            chosen = kernel_groups.choose(open_, self.cfg.max_open, self.known())
            picks = [s["site"] for s in chosen]
            self.rec("round_start", round=n, profile=prof["id"], base=prof["commit"], picks=picks,
                     arms={s["site"]: {k: s.get(k) for k in ("approach", "odds", "value", "unfuse", "was")} for s in chosen}, spent_usd=self.spent(),
                     budget_usd=self.budget(), ranked=[{**{k: s[k] for k in ("site", "approach", "odds", "value", "lost_s_per_h",
                                                                             "us", "floor_us", "ratio", "why_not")},
                                                        "kb": [x.split("] ", 1)[0].rsplit(", ", 1)[-1] for x in self.kb_for(s["site"])]}
                                                       for s in gaps[:12]],
                     summary=f"kernel round {n} on {prof['id']}: " + ", ".join(f"{s['site']} ({s['approach']})" for s in chosen))
            r = self.open_round()
        for site in r["picks"]:  # every task is written and asked for first, so kar works on them side by side
            self.begin(r, site)
        for site in r["picks"]:
            self.drive(r, site)
        prof = self.profile()
        done = [x for x in self.recs("task_done") if x["round"] == r["round"]]
        self.rec("round_done", round=r["round"], profile=prof["id"], lost_s_per_h=prof["lost_s_per_h"],
                 tasks=[{k: x.get(k) for k in ("task", "verdict", "gain_pct")} for x in done],
                 summary=f"kernel round {r['round']}: " + "; ".join(f"{x['site']} {x['verdict']}" for x in done)
                         + f"; {prof['lost_s_per_h']:.1f} s per hour above the floors now")
        self.o.anchor.commit()

    def offered(self) -> set[str]:
        """The GPU kernels accepted site maps were asked about (a refused map's kernels are asked about again, up to
        max_attempts). A record from before `offered` was kept: every kernel of the profile it was made from (the last
        one before it) that no trace reached."""
        out, prof = set(), None
        for r in self.recs():
            if r.get("kind") == "profile":
                prof = r
            elif r.get("kind") == "site_map" and r.get("ok"):
                out |= set(r.get("offered") or [s["site"] for s in (prof or {}).get("sites") or [] if not s.get("traced", True)])
        return out

    def unmapped(self, gaps: list[dict]) -> list[dict]:
        """Kernels no site map was asked about yet, when one of them would be picked if it could be tasked: it loses at
        least as much as the open gap the round's last pick would be (all of them when nothing can be tasked). Prompt
        reading at depth, or a kernel the engine started to launch, brings kernels the first map never saw."""
        seen = self.offered()
        new = [s for s in gaps if not s.get("traced", True) and s["site"] not in seen]
        if not new:
            return []
        top = sorted((s["lost_s_per_h"] for s in gaps if not s["why_not"]), reverse=True)
        bar = top[self.cfg.max_open - 1] if len(top) >= self.cfg.max_open else 0.0
        return new if any(s["lost_s_per_h"] >= bar for s in new) else []

    def map_sites(self, prof: dict, gaps: list[dict]) -> bool:
        """Hot kernels that no trace reaches: an agent writes which engine op each belongs to (arc_kernels/sites.json),
        once per set of kernels (`unmapped`). A later map adds to the one in the engine and keeps its ops. The map decides
        only what the tracer wraps; a wrong one shows as an op with no calls or no recorded outputs, and gets no task.
        True when the map is new in the engine."""
        tried = self.recs("site_map")
        since = tried[next((i + 1 for i in range(len(tried) - 1, -1, -1) if tried[i]["ok"]), 0):]
        if len(since) >= self.cfg.max_attempts:
            return False
        integ, _ = self.o.integration()
        n, rel = len(tried), f"{self.agent_folder()}/sites.json"
        name = f"ktask-sites-{n + 1}"
        if self.cfg.blind:  # a blind test: the site-map author sees the blind base too (its map is read as data)
            wt, branch = agents.blind_clone(self.o.rid, name, self.blind_base(agents.head(integ)))
        else:
            wt, branch = agents.lane_clone(self.o.rid, name, agents.head(integ), sparse=self.o.sparse)
        if not any(x.get("kind") == "agent_start" and x["agent"] == name for x in self.o.read("agents")):
            hot = "\n".join(f"- `{s['site']}`: {s['lost_s_per_h']:.1f} s per hour, family {s['family']}" for s in gaps[:20])
            self.o.start_agent(name, "ksites", wt, branch, {
                "lever": "site map for the engine's hot kernels", "path": rel, "kernels": [
                    {k: s.get(k) for k in ("site", "family", "phase")} for s in gaps]}, extra={"conflicts": hot})
        src, who = self.authored(name, wt, branch, rel)
        ok, why, sites = self.check_map(src, gaps) if src else (False, who, [])
        if ok:
            have = self.site_map(integ)
            merged = self.merge_maps(have, sites)
            self.commit(integ, {"arc_kernels/sites.json": json.dumps(merged, indent=1, sort_keys=True) + "\n"},
                        "kernel loop: site map for the tracer" + (f" ({len(sites)} ops added to {len(have)})" if have else ""))
        self.rec("site_map", ok=ok, why=why, author=name, sites=[s["site"] for s in sites], commit=self.head(),
                 offered=[s["site"] for s in gaps], summary=f"site map {'accepted' if ok else 'refused'}: {why}"[:300])
        return True

    def earlier_map(self) -> tuple[str, str, list[dict]] | None:
        """(run id, commit, sites) of the newest site map another run of this model on this hardware committed into its
        integration branch (only an accepted map is committed); None when there is none. Dry runs are not looked at."""
        from arc.spec import run_id
        stem = run_id(self.o.spec, 0).rsplit("-", 2)[0] + "-"  # "<model>-<gpu>x<count>-"
        refs = subprocess.run(["git", "for-each-ref", "--format=%(refname:short)", "refs/heads/run/"], cwd=str(ROOT),
                              capture_output=True, text=True).stdout.split()
        best = None
        for ref in refs:
            rid = ref[len("run/"):-len("/integration")] if ref.endswith("/integration") else ""
            if not re.fullmatch(re.escape(stem) + r"\d{4}-\d{6}(-\d+)?", rid) or rid == self.o.rid:
                continue
            got = subprocess.run(["git", "log", "-1", "--format=%H %ct", ref, "--", "arc_kernels/sites.json"], cwd=str(ROOT),
                                 capture_output=True, text=True).stdout.split()
            if len(got) == 2 and (best is None or int(got[1]) > best[2]):
                best = (rid, got[0], int(got[1]))
        if best is None:
            return None
        body = subprocess.run(["git", "show", f"{best[1]}:arc_kernels/sites.json"], cwd=str(ROOT), capture_output=True,
                              text=True).stdout
        try:
            sites = [s for s in json.loads(body) if isinstance(s, dict) and s.get("site")]
        except (ValueError, TypeError):
            return None
        return (best[0], best[1], sites) if sites else None

    def adopt_map(self) -> bool:
        """Before the first engine job: when this engine has no site map and an earlier run of the same model and hardware
        made one (KernelLoop.earlier_map), commit it into the integration branch, so the first engine job already traces
        the hot ops (shapes and message bytes included) instead of being measured once untraced and again after a map is
        written. Recorded as an accepted site map whose author is that run. Not in a blind test or a dry run; once."""
        if self.cfg.blind or self.o.dry or self.recs("site_map"):
            return False
        integ, _ = self.o.integration()
        if self.site_map(integ):
            return False
        got = self.earlier_map()
        if got is None:
            return False
        rid, commit, sites = got
        self.commit(integ, {"arc_kernels/sites.json": json.dumps(sites, indent=1, sort_keys=True) + "\n"},
                    f"kernel loop: site map of run {rid} ({len(sites)} ops, its commit {commit[:12]})")
        self.rec("site_map", ok=True, why=f"adopted from run {rid} (its commit {commit[:12]})", author=f"run {rid}",
                 sites=[s["site"] for s in sites], commit=self.head(), offered=[], adopted=commit,
                 summary=f"site map adopted from run {rid}: {len(sites)} ops, so the first engine job traces them")
        return True

    @staticmethod
    def merge_maps(have: list[dict], new: list[dict]) -> list[dict]:
        """The engine's site map with a later one's entries added: its ops stay; an entry of the same name is replaced."""
        names = {s["site"] for s in new}
        return [s for s in have if s.get("site") not in names] + list(new)

    @staticmethod
    def site_map(wt: Path) -> list[dict]:
        """The site map in a checkout's committed tree ([] when it has none)."""
        p = subprocess.run(["git", "show", "HEAD:arc_kernels/sites.json"], cwd=str(wt), capture_output=True, text=True)
        try:
            got = json.loads(p.stdout) if p.returncode == 0 else []
        except ValueError:
            return []
        return [s for s in got if isinstance(s, dict)] if isinstance(got, list) else []

    @staticmethod
    def check_map(text: str, gaps: list[dict]) -> tuple[bool, str, list[dict]]:
        try:
            items = json.loads(text)
        except ValueError as e:
            return False, f"not JSON: {e}", []
        out, names = [], {s["site"]: s for s in gaps}
        for it in items if isinstance(items, list) else []:
            if not (isinstance(it, dict) and re.fullmatch(r"[A-Za-z_][\w.]*:[A-Za-z_][\w.]*", str(it.get("ref"))) and
                    (it.get("self") is None or (isinstance(it["self"], list) and len(it["self"]) <= 8 and
                                                all(isinstance(x, str) and x.isidentifier() for x in it["self"]))) and
                    it.get("family") in (*kernel_tasks.KERNEL_FAMILIES, "region", "elementwise", "other")
                    and isinstance(it.get("site"), str) and 0 < len(it["site"]) <= 80
                    and isinstance(it.get("kernels"), list) and all(isinstance(k, str) and len(k) <= 200 for k in it["kernels"])):
                return False, f"entry {str(it)[:120]} is not {{site, ref, family, phase, kernels}}", []
            try:
                hits = [n for n in names if any(re.search(k, n) for k in it["kernels"])]
            except re.error as e:
                return False, f"{it['site']}: {e}", []
            if hits or it["family"] == "region":
                out.append({k: it.get(k) for k in ("site", "ref", "family", "phase", "kernels", "entry", "self") if
                            k != "self" or it.get("self")})
                for h in hits:
                    names.pop(h, None)
        total = sum(s["lost_s_per_h"] for s in gaps) or 1.0
        cover = 1 - sum(s["lost_s_per_h"] for s in names.values()) / total
        if not out or cover < 0.5:
            return False, f"the map names ops for {100 * cover:.0f}% of the lost time, under 50%", []
        return True, f"{len(out)} ops cover {100 * cover:.0f}% of the lost time", out

    def stopping(self, n: int, prof: dict, gaps: list[dict]) -> dict | None:
        """Whether the loop ends here, with the number behind it for every gap still open."""
        taskable = [s for s in gaps if not s["why_not"]]
        left = self.budget() - self.spent()
        measured = self.rounds_measured()
        if taskable and (measured >= self.cfg.max_rounds or self.rounds_capped()):
            v, why = "rounds", (f"{measured} kernel rounds measured a kernel, the spec's max_rounds" if
                                measured >= self.cfg.max_rounds else
                                f"{n - 1} kernel rounds run ({measured} measured a kernel), {ROUND_CAP} x the spec's max_rounds")
        elif taskable and left < self.task_cost():
            v, why = "budget", f"${self.spent():.2f} of the kernel loop's ${self.budget():.2f} spent; one task needs about ${self.task_cost():.2f}"
        elif taskable:
            return None
        else:
            v, why = None, None
        ends = {}
        for r in self.recs():
            if r.get("kind") in ("gap_closed", "gap_stopped", "gap_reopened"):
                ends[r["site"]] = r
        still = [{"site": s["site"], "how": s["why_not"] or v or "open", "lost_s_per_h": s["lost_s_per_h"], "measured_us": s["us"],
                  "floor_us": s["floor_us"]} for s in gaps]
        still += [{"site": r["site"], "how": r["how"], "lost_s_per_h": r["lost_s_per_h"], "measured_us": r["measured_us"],
                   "floor_us": r["floor_us"], "attempts": len(r["attempts"]), "best_gain_pct": r.get("best_gain_pct")}
                  for r in ends.values() if r["kind"] == "gap_stopped"]
        closed = [{k: r[k] for k in ("site", "measured_us", "floor_us", "ratio")} for r in ends.values() if r["kind"] == "gap_closed"]
        if v is None:
            v = "all_at_floor" if not still else "gaps_remain"
            why = (f"{len(closed)} kernel gaps measured at their probed floors" if v == "all_at_floor" else
                   f"{len(closed)} gaps at their floors; {len(still)} still open, each with the number that stopped it, "
                   f"{sum(x['lost_s_per_h'] for x in still):.1f} s per hour in all")
        return {"verdict": v, "reason": why, "closed": closed, "open": still, "rounds": n - 1, "spent_usd": self.spent(),
                "summary": f"kernel loop stops: {v}: {why}"[:300]}

    # ---- one task, step by step; each step looks for its own record first -------------------------------------------
    def begin(self, r: dict, site: str) -> None:
        task, arm = f"kt-r{r['round']}-{kernel_tasks.slug(site)}", r["arms"][site]
        if self.last("task_done", task=task):
            return
        prof = next(p for p in self.recs("profile") if p["id"] == (arm.get("was") or r["profile"]))
        s = {**next(x for x in prof["sites"] if x["site"] == site), **{k: arm.get(k) for k in ("approach", "unfuse")}}
        try:
            t = self.last("task", task=task) or self.write_task(r, task, s, prof)
            if not self.last("made", task=task):
                self.ask(t, 1)
        except kernel_tasks.TaskError as e:
            self.refuse(r, task, site, e)

    def drive(self, r: dict, site: str) -> None:
        task = f"kt-r{r['round']}-{kernel_tasks.slug(site)}"
        if self.last("task_done", task=task):
            return
        t = self.last("task", task=task)
        try:
            made = self.last("made", task=task) or self.make(t)
            if not made.get("sha256"):
                return self.finish(t, "no_candidate" if made.get("ran") else "not_run", made["why"])
            v = self.gate(t, made)
            if v["verdict"] != "confirmed":
                k = v.get("kernel") or {}
                return self.finish(t, v["verdict"], v["reason"], claim=made.get("claim"),
                                   **{x: k.get(x) for x in ("gain_pct", "before_us", "after_us", "noise_pct", "needed_pct")})
            self.merge(t, v)
        except kernel_tasks.TaskError as e:
            self.refuse(r, task, site, e)

    def refuse(self, r: dict, task: str, site: str, e: Exception) -> None:
        t = self.last("task", task=task) or {"task": task, "site": site, "round": r["round"], "lever": None,
                                             "approach": r["arms"][site]["approach"]}
        self.finish(t, "refused", str(e))

    def finish(self, t: dict, verdict: str, reason: str, **kw) -> None:
        gain = kw.get("gain_pct")
        self.rec("task_done", task=t["task"], site=t["site"], round=t["round"], approach=t.get("approach"), verdict=verdict, reason=str(reason)[:500],
                 attempt_no=t.get("attempt_no"), base_kernel=t.get("base_kernel"), **kw,
                 summary=f"{t['task']}: {verdict}" + (f" ({gain:+.2f}%)" if isinstance(gain, (int, float)) else "") + f": {reason}"[:200])
        self.post(t, verdict, reason, kw)
        if t.get("lever") and (self.o.lever_states().get(t["lever"]) or {}).get("status") in ("kernel_task", "testing", "void", "refused"):
            self.o.set_lever(t["lever"], {"rejected": "rejected", "neutral": "neutral"}.get(verdict, "failed"), owner=t["task"],
                             evidence=str(reason)[:300])
        if any(x.get("kind") == "agent_start" and x["agent"] == t["task"] for x in self.o.read("agents")):
            self.o.rec("agents", "agent_done", agent=t["task"], lane="kernels", turns=0, cost_usd=0.0, denials=0, result=reason[:500],
                       subtype=verdict, tool_calls=0)

    def installed(self, site: str, commit: str) -> str | None:
        """The kernel merged for a site in the engine at `commit`: the best so far."""
        p = subprocess.run(["git", "show", f"{commit}:arc_kernels/{kernel_tasks.slug(site)}/kernel.py"], cwd=str(ROOT),
                           capture_output=True, text=True)
        return p.stdout if p.returncode == 0 else None

    def write_task(self, r: dict, task: str, s: dict, prof: dict) -> dict:
        """The task folder, committed on a branch of its own off the engine it was measured on."""
        base = r["base"]
        best = self.installed(s["site"], base)
        reference = self.reference(s, base)
        seed = None if best else self.seed(s)  # no kernel of the loop's yet: start from the engine's own implementation
        files = kernel_tasks.write(
            s, task=task, attempt_no=len(self.dones(s["site"])), base_commit=base, profile=prof["id"], probe=prof["probe"],
            baseline=best or seed or "from reference import reference as kernel_fn  # noqa: F401\n",
            base_kernel=kernel_tasks.sha(best) if best else "engine", reference=reference, arch=self.arch(),
            measured={k: round(v["us"], 4) for k, v in s["regimes"].items()},
            findings=[f"{d['task']}: {d['verdict']}: {d['reason'][:160]}" for d in self.dones(s["site"])[-4:]],
            engine_inputs=kernel_mocks.INPUTS if self.o.dry else None, recorded=self.recorded(s),
            approach=s.get("approach") or "kernel", board=self.board(), known=self.kb_for(s["site"]))
        wt, branch = agents.worktree(self.o.rid, task, base, sparse=self.o.sparse)
        rel = f"arc_kernels/tasks/{task}"
        commit = self.commit(wt, {f"{rel}/{k}": v for k, v in files.items()}, f"kernel task {task} (written by the kernel loop)")
        lever = f"kernel loop round {r['round']}: {s['site']} ({s['approach']}) from {'the engine op' if not best else 'kernel ' + kernel_tasks.sha(best)[:10]}"
        self.o.rec("levers", "lever_proposed", lever=lever, lane="kernels", phase=s.get("phase"), regime=s["top_regime"],
                   est_gain_pct=round(100 * s["lost_s_per_h"] / HOUR, 2), provides=[], status="kernel_task", source="kernel-loop",
                   approach=s["approach"],
                   evidence=f"{s['lost_s_per_h']:.1f} s per hour above the floor ({prof['id']}); kernel task {task}")
        self.o.rec("agents", "agent_start", agent=task, lane="kernels", pid=NO_PID, mode="kar (kernel loop)", worktree=str(wt),
                   branch=branch, base_commit=base, lever=lever, phase=s.get("phase"), regime=s["top_regime"],
                   round=self.o.round_no, budget_usd=self.o.spec.lanes.max_agent_usd, sandbox="bubblewrap", session=None,
                   stream_file=None, brief=None, spool=None, git_config_sha=None, allowed_tools=None)
        self.rec("task", task=task, site=s["site"], round=r["round"], attempt_no=len(self.dones(s["site"])), base_commit=base,
                 base_kernel=kernel_tasks.sha(best) if best else "engine", folder=str(wt / rel), rel=rel, commit=commit,
                 branch=branch, spec_sha=kernel_tasks.generated_sha(files), lever=lever, approach=s["approach"],
                 unfuse=s.get("unfuse"), scope=s.get("unfuse") or s["site"], phase=s.get("phase"),
                 before_us=s["us"], floor_us=s["floor_us"], lost_s_per_h=s["lost_s_per_h"], profile=prof["id"],
                 summary=f"{task}: {s['us']:.2f} us against a floor of {s['floor_us']:.2f} us; starts from "
                         + ("the engine's op" if not best else f"kernel {kernel_tasks.sha(best)[:10]}"))
        return self.last("task", task=task)

    def arch(self) -> str:
        return "sm_" + str(self.o.spec.gpu().get("cc", "any")).replace(".", "")

    @staticmethod
    def task_files(folder: Path) -> dict[str, str | bytes]:
        return {f.name: f.read_bytes() if f.name == kernel_tasks.RECORDED else f.read_text() for f in folder.iterdir() if f.is_file()}

    def recorded(self, s: dict) -> bytes | None:
        """The engine's own recorded calls of a site, when they are in the run's folder and small enough to travel."""
        g = s.get("golden")
        return kernel_tasks.fit(Path(g).read_bytes()) if g and self.inside(Path(g), self.o.dir) else None

    @staticmethod
    def names_site(structured: dict, site: str) -> bool:
        """Whether a finding is about a site: structured.site names it, or a regex in structured.kernels matches its
        name (an untraced site is named by its GPU kernel, e.g. Inkling's `void humming<...>`)."""
        import re
        if structured.get("site") == site:
            return True
        try:
            return any(re.search(k, site) for k in structured.get("kernels") or [])
        except re.error:
            return False

    def kb_for(self, site: str, limit: int = 6) -> list[str]:
        """The knowledge base's findings about one op in this run's scope (structured.site names it), newest first:
        rooflines, levers measured elsewhere (another model's or a lane's), levers designed for it. They reach the
        ranking record and the task's brief; the ranking itself stays by this run's measured seconds. A KB that cannot
        be read gives nothing, never an error."""
        try:
            from arc.kb import store as kb
            scope = self.o.kb_scope() if hasattr(self.o, "kb_scope") else {}
            fs = [f for f in kb.load() if self.names_site(f.structured or {}, site) and f.matches(**scope)]
            blind = getattr(self.cfg, "blind", None)
            if blind:  # a blind test: what its authors may not see, its kar agents do not see either
                from arc.kb.brief import blind_filter
                hide = blind_filter(blind)
                fs = [f for f in fs if not hide(f)]
        except Exception:  # noqa: BLE001 - the KB informs a task; it never stops one
            return []
        fs.sort(key=lambda f: f.date, reverse=True)
        return [f"[{f.kind}, {f.confidence}, {f.date}, {f.id}] {f.claim}"[:1200] for f in fs[:limit]]

    def board(self, n: int = 12) -> list[str]:
        """What every task of this run measured, for every task written from now on: facts with numbers, never advice."""
        return [r["text"] for r in self.recs("post")[-n:]]

    def post(self, t: dict, verdict: str, reason: str, nums: dict) -> None:
        gain = nums.get("gain_pct")
        self.rec("post", task=t["task"], site=t["site"], approach=t.get("approach"), verdict=verdict, gain_pct=gain,
                 text=f"{t['site']} ({t.get('approach') or 'kernel'}): {verdict}"
                      + (f", {gain:+.1f}%" if isinstance(gain, (int, float)) else "") + f": {str(reason)[:180]}")

    def commit(self, wt: Path, files: dict[str, str | bytes | None], msg: str) -> str:
        """Commit files into one of the loop's own checkouts, through the index: `git add` skips a tracked file outside a
        sparse checkout's folders, which would leave the old kernel in place. The commit is checked to hold every file."""
        git = ["git", "-c", "user.name=arc kernel loop", "-c", "user.email=kernel-loop@arc.local", "-c", "core.hooksPath=/dev/null"]

        def run(*a, **kw) -> subprocess.CompletedProcess:
            return subprocess.run(git + list(a), cwd=str(wt), capture_output=True, **kw)
        for rel, body in files.items():
            if body is None:  # taken out of the tree (a split takes the fused kernel out)
                run("update-index", "--force-remove", "--", rel, check=True)
                continue
            data = body if isinstance(body, bytes) else body.encode()
            f = wt / rel
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_bytes(data)
            blob = run("hash-object", "-w", "--stdin", input=data, check=True).stdout.decode().strip()
            run("update-index", "--add", "--cacheinfo", f"100644,{blob},{rel}", check=True)
        if run("diff", "--cached", "--quiet").returncode:
            run("commit", "-q", "-m", msg, check=True)
        head = agents.head(wt)
        for rel, body in files.items():
            p = run("show", f"{head}:{rel}")
            if (p.returncode == 0) != (body is not None) or (body is not None and p.stdout != (
                    body if isinstance(body, bytes) else body.encode())):
                raise RuntimeError(f"{head[:12]} does not hold {rel} as it was written")
        return head

    # ---- the reference: the engine's own op, checked against what the engine really returned ------------------------
    def reference(self, s: dict, base: str) -> str:
        """reference.py of a site: the one on record, else one a task-author agent writes from the engine's op. It is used
        only after it reproduced the engine's recorded outputs in a box; a wrong one goes back with the failure, once."""
        known = self.last("reference", site=s["site"])
        store = self.o.dir / "kloop" / "refs" / kernel_tasks.slug(s["site"]) / "reference.py"
        if known and store.is_file() and kernel_tasks.sha(store.read_text()) == known["sha256"]:
            return store.read_text()
        tried = [x for x in self.recs("reference_refused") if x.get("task_format", 1) == kernel_tasks.TASK_FORMAT
                 and x.get("golden") == s.get("golden")]  # judged on these recordings (run 1204-013634: on invalid ones)
        n0 = sum(1 for x in tried if x["site"] == s["site"])
        for n in range(n0, self.cfg.max_attempts):
            src, who = self.author(s, base, n, next((x["why"] for x in reversed(tried) if x["site"] == s["site"]), None))
            res = self.check_reference(s, src, f"kt-r0-ref{n}-{kernel_tasks.slug(s['site'])}") if src else {"pass": False, "why": who}
            for again in range(1, NOT_RAN_RETRIES + 1):  # a check whose box never ran says nothing about the reference
                if not src or not not_ran(res) or (again > 1 and res.get("box_status") not in NOT_RAN):
                    break  # (a check that ran but could not run its harness is tried once more: it may not be transient)
                self.rec("check_not_run", site=s["site"], status=res.get("box_status"), why=str(res.get("why"))[:300],
                         summary=f"{s['site']}: the reference's check never ran ({res.get('box_status')}: "
                                 f"{str(res.get('why'))[:120]}); checked again")
                res = self.check_reference(s, src, f"kt-r0-ref{n}-again{again}-{kernel_tasks.slug(s['site'])}")
            if src and not_ran(res):  # still never ran: nothing is known about the reference, so no try is used up
                self.rec("check_not_run", site=s["site"], status=res.get("box_status"), why=str(res.get("why"))[:300],
                         final=True, summary=f"{s['site']}: the reference's check could not run, so the reference was not "
                                             f"judged (not counted as a refusal): {str(res.get('why'))[:160]}")
                raise kernel_tasks.TaskError(f"{s['site']}: the reference's check could not run: {str(res.get('why'))[:200]}")
            if res.get("pass") and (res.get("golden") or {}).get("ok"):
                store.parent.mkdir(parents=True, exist_ok=True)
                store.write_text(src)
                self.rec("reference", site=s["site"], sha256=kernel_tasks.sha(src), author=who, golden=res["golden"],
                         summary=f"{s['site']}: reference accepted, reproduces {res['golden']['checked']} recorded engine calls")
                self.check_seed(s, src, who, n)
                return src
            why = res.get("why") if not res.get("pass") else "no recorded engine outputs to check the reference against"
            self.rec("reference_refused", site=s["site"], author=who, why=str(why)[:400], n=n, golden=s.get("golden"),
                     task_format=kernel_tasks.TASK_FORMAT, summary=f"{s['site']}: the written reference was refused: {why}"[:300])
            tried = [x for x in self.recs("reference_refused") if x.get("task_format", 1) == kernel_tasks.TASK_FORMAT
                 and x.get("golden") == s.get("golden")]  # judged on these recordings (run 1204-013634: on invalid ones)
        raise kernel_tasks.TaskError(f"{s['site']}: no reference reproduced the engine's recorded outputs in "
                                     f"{self.cfg.max_attempts} tries")

    def seed(self, s: dict) -> str | None:
        """The engine's own implementation of a site as a self-contained kernel, when its author wrote one and it passed
        the loop's own check (planted faults, the engine's recorded calls): the first task starts from it, so kar starts
        from the kernel the engine runs today (earlier kernel work), not from the plain reference."""
        rec = self.last("seed", site=s["site"])
        f = self.o.dir / "kloop" / "refs" / kernel_tasks.slug(s["site"]) / "seed.py"
        if rec and rec.get("passed") and f.is_file() and kernel_tasks.sha(f.read_text()) == rec["sha256"]:
            return f.read_text()
        return None

    def check_seed(self, s: dict, reference: str, who: str, n: int) -> None:
        """Read the author's seed.py (if it wrote one) from its branch and check it as an untrusted candidate against the
        accepted reference; record the outcome either way."""
        if self.last("seed", site=s["site"]):
            return
        src = self._authored_file(who, f"{self.agent_folder()}/refs/{kernel_tasks.slug(s['site'])}/seed.py")
        if src is None:
            self.rec("seed", site=s["site"], passed=False, sha256=None, author=who,
                     summary=f"{s['site']}: no seed (the engine's own implementation) was written; the first task starts "
                             "from the reference")
            return
        files = kernel_tasks.write(s, task=f"kt-r0-seed{n}", attempt_no=0, base_commit="", profile="", probe=self.probe(),
                                   baseline="", base_kernel="", reference=reference, arch=self.arch(), measured={},
                                   engine_inputs=kernel_mocks.INPUTS if self.o.dry else None)
        res = self.check_box(f"kt-r0-seed{n}-{kernel_tasks.slug(s['site'])}", files, src, s.get("golden"), what="seed")
        ok = bool(res.get("pass"))
        if ok:
            f = self.o.dir / "kloop" / "refs" / kernel_tasks.slug(s["site"]) / "seed.py"
            f.write_text(src)
        self.rec("seed", site=s["site"], passed=ok, sha256=kernel_tasks.sha(src), author=who, why=str(res.get("why"))[:400],
                 timing=res.get("timing"), summary=f"{s['site']}: the engine's own implementation as the starting kernel: "
                                                   + ("accepted" if ok else f"refused: {res.get('why')}")[:240])

    def _authored_file(self, name: str, rel: str) -> str | None:
        """Another file the same author agent committed on its branch (read as data), or None."""
        start = next((x for x in self.o.read("agents") if x.get("kind") == "agent_start" and x["agent"] == name), None)
        if not start or not start.get("worktree"):
            return None
        head = agents.head(Path(start["worktree"]))
        p = subprocess.run(["git", "show", f"{head}:{rel}"], cwd=str(ROOT), capture_output=True, text=True)
        return p.stdout if p.returncode == 0 and p.stdout.strip() else None

    def agent_folder(self) -> str:
        """Where an author agent writes in its clone (a dry run checks out only arc_levers/)."""
        return "arc_levers" if self.o.sparse else "arc_kernels"

    def record_conditions(self) -> None:
        """A blind test's conditions, once, before any author round: what the authors are kept from and how, and the pass
        criterion written before the loop runs (KernelLoop.blind), so the grading is honest."""
        bl = self.cfg.blind
        if not bl or self.last("test_conditions"):
            return
        self.rec("test_conditions", blind=bl, how={
            "authors' code": "arc/kernel_loop.py KernelLoop.author -> blind_base (one commit, no parent: stock_paths at "
                             "stock_commit, every file matching deny left out, verified by git grep) -> agents.blind_clone "
                             "(depth-1 clone of that branch alone, no shared objects, remote removed)",
            "authors' KB view": "arc/orchestrator.py kb_brief for lanes " + ", ".join(BLIND_LANES_TEXT)
                                + " -> arc/kb/brief.py blind_filter (kb_exclude ids, deny on claims)",
            "kar agents": "see only the task folder the loop writes (reference.py and seed from the blind authors, the run's "
                          "own board), never the repository"},
                 criterion=bl.get("criterion"),
                 summary=f"blind test: {bl['reason']}"[:400] + (f"; pass criterion: {bl['criterion']}"[:400] if bl.get("criterion") else ""))

    def blind_base(self, base: str) -> str:
        """A blind test's base for the authors (KernelLoop.blind): one commit with no parent holding `base`'s tree with the
        stock paths taken from stock_commit and every other file that matches a deny pattern left out, on branch
        blind/<rid>/<base[:12]> of the main repository; refused unless no file of it matches a deny pattern. Recorded."""
        bl = self.cfg.blind
        branch = f"blind/{self.o.rid}/{base[:12]}"
        have = subprocess.run(["git", "rev-parse", "--verify", "--quiet", f"refs/heads/{branch}"], cwd=str(ROOT),
                              capture_output=True, text=True)
        if have.returncode == 0:
            return branch
        import tempfile
        git = lambda *a, env=None: subprocess.run(["git", *a], cwd=str(ROOT), capture_output=True, text=True, check=True,  # noqa: E731
                                                  env=env).stdout
        pattern = "|".join(f"({x})" for x in bl["deny"])  # POSIX extended regexes (git grep -E): no (?:...), no \\b

        def grep(what: str) -> list[str]:
            p = subprocess.run(["git", "grep", "-l", "-i", "-E", pattern, what], cwd=str(ROOT), capture_output=True, text=True)
            if p.returncode > 1:  # an error, not "no match": a bad pattern must never pass as a clean base
                raise RuntimeError(f"blind base: git grep failed ({p.stderr.strip()[:300]})")
            return p.stdout.split()
        with tempfile.TemporaryDirectory() as td:
            env = {**os.environ, "GIT_INDEX_FILE": str(Path(td) / "index")}
            git("read-tree", base, env=env)
            stock = list(bl.get("stock_paths") or [])
            for path in stock:
                blob = git("rev-parse", f"{bl['stock_commit']}:{path}").strip()
                git("update-index", "--cacheinfo", f"100644,{blob},{path}", env=env)
            hits = grep(base)
            removed = sorted({h.split(":", 1)[1] for h in hits} - set(stock))
            for path in removed:
                git("update-index", "--force-remove", path, env=env)
            tree = git("write-tree", env=env).strip()
        left = grep(tree)
        if left:
            raise RuntimeError(f"blind base of {base[:12]}: still matches the deny patterns in {left[:5]}")
        commit = git("commit-tree", tree, "-m", f"blind base of {base[:12]} for run {self.o.rid}: {bl['reason']}"[:500]).strip()
        git("branch", branch, commit)
        self.rec("blind_base", base=base, commit=commit, branch=branch, tree=tree, stock_commit=bl["stock_commit"],
                 stock_paths=stock, removed=removed, deny=bl["deny"],
                 summary=f"blind base {commit[:12]} of {base[:12]}: {len(stock)} file(s) at {bl['stock_commit'][:12]}, "
                         f"{len(removed)} file(s) left out, no history; no file matches the deny patterns")
        return branch

    def author(self, s: dict, base: str, n: int, failure: str | None) -> tuple[str | None, str]:
        """One task-author agent (arc/briefs/ktask.md) writes the reference in a clone of its own (a blind test: a clone of
        the blind base alone, KernelLoop.blind)."""
        name = f"ktask-{kernel_tasks.slug(s['site'])}-{n + 1}"
        rel = f"{self.agent_folder()}/refs/{kernel_tasks.slug(s['site'])}/reference.py"
        if self.cfg.blind:
            wt, branch = agents.blind_clone(self.o.rid, name, self.blind_base(base))
        else:
            wt, branch = agents.lane_clone(self.o.rid, name, base, sparse=self.o.sparse)
        if not any(x.get("kind") == "agent_start" and x["agent"] == name for x in self.o.read("agents")):
            note = (f"- The op: {s['site']} (`{s.get('ref') or 'not named by the trace'}`), family {s['family']}.\n- Write: `{rel}`\n"
                    f"- And, if the engine's op is a kernel of its own (Triton, CUDA, ...): `{rel.rsplit('/', 1)[0]}/seed.py`\n"
                    f"- The last try failed because: {failure or 'this is the first try'}\n")
            planted = (kernel_mocks.outcomes().get("authors") or {}).get(s["site"]) if self.o.dry else None
            seeded = (kernel_mocks.outcomes().get("seeds") or {}).get(s["site"]) if self.o.dry else None
            self.o.start_agent(name, "ktask", wt, branch, {
                "lever": f"reference for {s['site']}", "phase": s.get("phase"), "regime": s.get("top_regime"), "site": s["site"],
                "family": s["family"], "path": rel, "attempt": n, "author_plan": planted, "seed_plan": seeded},
                extra={"conflicts": note})
        return self.authored(name, wt, branch, rel)

    def authored(self, name: str, wt: Path, branch: str, rel: str) -> tuple[str | None, str]:
        """The file an author agent committed, read from its branch as data (its clone's git config must be untouched)."""
        self.o.wait_agents([name], limit_s=(5 * 60 if self.o.mock_agents else 90 * 60))
        start = next(x for x in self.o.read("agents") if x.get("kind") == "agent_start" and x["agent"] == name)
        if start.get("git_config_sha") and agents.git_config_sha(wt) != start["git_config_sha"]:
            return None, "the author's clone changed its .git/config"
        head = agents.head(wt)
        if not agents.fetch(wt, branch, head):
            return None, "the author's branch could not be read"
        p = subprocess.run(["git", "show", f"{head}:{rel}"], cwd=str(ROOT), capture_output=True, text=True)
        return (p.stdout, name) if p.returncode == 0 else (None, f"{name} committed no {rel}")

    def check_reference(self, s: dict, src: str, task: str) -> dict:
        files = kernel_tasks.write(s, task=task, attempt_no=0, base_commit="", profile="", probe=self.probe(), baseline="",
                                   base_kernel="", reference=src, arch=self.arch(), measured={},
                                   engine_inputs=kernel_mocks.INPUTS if self.o.dry else None)
        kernel = src + "\n\nkernel_fn = reference\n"
        # the request is named by what it checks (the task's files, the reference, the checker): a request is asked once
        # and its verdict reused, which is right for the same inputs and wrong for changed ones (run 1204-013634: rounds
        # 6-9 reused verdicts of checks made before the task's pools were compacted and before the checker changed)
        what = json.dumps({k: kernel_tasks.sha(v if isinstance(v, bytes) else v.encode()) for k, v in sorted(files.items())})
        tag = kernel_tasks.sha(what + kernel + (ROOT / "arc" / "kernel_check.py").read_text())[:8]
        return self.check_box(f"{task}-{tag}", files, kernel, s.get("golden"), trusted=True)

    # ---- boxes: untrusted code on the run's GPU, no network, signed verdict (docs/gpu_jobs.md) -----------------------
    def box(self, task: str, what: str, files: dict[str, str | bytes], command: list[str], outputs: list[str],
            seconds: int, store: bool = False) -> tuple[dict, Path | None]:
        """Run one command on the run's GPU type and wait for its signed verdict. Asked once: a request on record is
        waited for, never sent twice."""
        rq = f"j-{task}-{what}"
        recs = self.o.read("jobs")
        if not any(r.get("kind") == "job_requested" and r["request"] == rq for r in recs):
            d = self.o.dir / "jobs" / rq
            gpu_jobs.keep_aside(d)
            man = []
            for rel, body in files.items():
                f = d / "inputs" / "in" / rel
                f.parent.mkdir(parents=True, exist_ok=True)
                data = body if isinstance(body, bytes) else body.encode()
                f.write_bytes(data)
                man.append({"path": f"in/{rel}", "bytes": len(data), "sha256": kernel_tasks.sha(data)})
            man.sort(key=lambda m: m["path"])
            (d / "manifest.json").write_text(json.dumps(man))
            args = {"name": rq[:64], "image": "cuda-torch", "inputs_from": "spool", "inputs": ["in"], "workdir": "in",
                    "command": command, "outputs": outputs, "gpu": {"type": self.o.spec.hardware.gpu, "count": 1},
                    "max_seconds": seconds, **({"store": True} if store else {}),
                    "max_usd": min(self.o.spec.lanes.max_job_usd, max(
                        1.0, 1.2 * self.o.usd_per_s(1) * (seconds + gpu_jobs.GRACE_S + gpu_jobs.OVERHEAD_S)))}
            job = gpu_jobs.validate(args, gpu_type=self.o.spec.hardware.gpu, gpu_count=self.o.spec.hardware.count,
                                    max_job_usd=self.o.spec.lanes.max_job_usd)
            self.o.rec("jobs", "job_requested", request=rq, agent=task, job=job, commit=None, via="kernel-loop",
                       request_sha256=gpu_jobs.request_sha256(args), inputs_sha256=gpu_jobs.inputs_sha256(man),
                       inputs={"files": len(man), "bytes": sum(m["bytes"] for m in man)})
        v = self.await_(lambda: next((r for r in self.o.read("jobs") if r.get("kind") == "job_verdict" and r["request"] == rq), None))
        out = ROOT / v["results"] / "outputs"
        return v, (out if out.is_dir() else None)

    def await_(self, ready):
        while True:
            got = ready()
            if got is not None:
                return got
            self.o.serve_requests()
            got = ready()
            if got is not None:
                return got
            self.o.check()
            time.sleep(self.o.poll)

    def check_box(self, task: str, files: dict[str, str], kernel: str, golden: str | None, trusted: bool = False,
                  what: str = "check") -> dict:
        ship: dict[str, str | bytes] = {f"task/{k}": v for k, v in files.items()}
        ship.update({"kernel.py": kernel, "kernel_check.py": (ROOT / "arc" / "kernel_check.py").read_text()})
        cmd = ["python", "kernel_check.py", "--task", "task", "--kernel", "kernel.py", "--out", "result.json"]
        store = False
        if golden and self.inside(Path(golden), self.o.dir):
            ship["golden.npz"] = Path(golden).read_bytes()
            cmd += ["--golden", "golden.npz"]
            store = by_content(Path(golden))
            cmd += ["--store", gpu_jobs.STORE_MOUNT] if store else []
        v, out = self.box(task, what, ship, cmd + (["--trusted-kernel"] if trusted else []), ["result.json"],
                          self.check_seconds(files), store=store)
        try:
            res = json.loads((out / "result.json").read_text()) if v.get("status") == "ok" and out else {}
        except (OSError, ValueError):
            res = {}
        return {**(res or {"pass": False, "why": f"the check's job ended {v.get('status')}: {v.get('reason')}"}),
                "request": v["request"], "box_status": v.get("status")}

    @staticmethod
    def check_seconds(files: dict) -> int:
        """The check box's command time: 900 s at least, else what its workers may take (kernel_check.worker_timeout:
        4 s per shape and pass, the candidate's pass and 7 planted faults') for the task's scored and nearby shapes,
        with the reference's own pass and two minutes to start."""
        try:
            spec = json.loads(files.get("spec.json") or "{}")
        except ValueError:
            spec = {}
        n = 3 * len(spec.get("cases") or [])  # each scored shape and about two nearby ones
        return max(900, int(120 + 4.0 * n * (1 + 1 + 7)))

    @staticmethod
    def inside(p: Path, root: Path) -> bool:
        return p.is_file() and not p.is_symlink() and root.resolve() in p.resolve().parents

    # ---- kar ---------------------------------------------------------------------------------------------------------
    def ask(self, t: dict, n: int) -> str:
        """Ask for kar on the request path an agent uses. A task whose generated files changed is refused."""
        rq, folder = f"k-{t['task']}-{n}", Path(t["folder"])
        if not any(r.get("kind") == "kar_requested" and r["request"] == rq for r in self.o.read("kar")):
            kernel_tasks.verify(self.task_files(folder), t["spec_sha"])
            self.o.rec("kar", "kar_requested", request=rq, agent=t["task"], task=str(folder), cmd="run",
                       minutes=self.cfg.kar_minutes, commit=t["commit"], via="kernel-loop", lanes=self.cfg.agents_per_task)
        return rq

    def make(self, t: dict) -> dict:
        """kar on the task. A run that the orchestrator's death cut off, or that failed, runs again: at most max_attempts."""
        for n in range(1, self.cfg.max_attempts + 1):
            rq = self.ask(t, n)
            v = self.await_(lambda: next((r for r in self.o.read("kar") if r.get("kind") == "kar_verdict" and r["request"] == rq), None))
            if v.get("status") == "interrupted" or (v.get("status") == "failed" and not v.get("candidate")):
                if n < self.cfg.max_attempts:
                    continue
            return self.take(t, rq, v)
        raise AssertionError("unreachable")

    def take(self, t: dict, rq: str, v: dict) -> dict:
        """Copy kar's candidate into the run's own store: a path kar names is data from a sandbox, so it must be a plain
        file inside kar's run folder (or the mock's), and small."""
        out: dict = {"task": t["task"], "request": rq, "claim": v.get("speedup"), "sha256": None, "ran": v.get("status") == "ok",
                     "why": f"kar ended {v.get('status')}: {str(v.get('log_tail') or 'no candidate')[:200]}"}
        c = v.get("candidate")
        p = Path(c) if c else None
        roots = [self.o.dir / "kar" / t["task"]] + ([Path(t["folder"]).parent] if self.o.dry else [])
        if p is not None and any(self.inside(p, r) for r in roots) and p.stat().st_size <= MAX_KERNEL_BYTES:
            text = p.read_text(errors="replace")
            f = self.o.dir / "kloop" / "candidates" / t["task"] / "kernel.py"
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_text(text)
            out.update(sha256=kernel_tasks.sha(text), file=str(f), why="kar's candidate")
        elif c:
            out["why"] = f"kar named a candidate outside its run folder, or too large: {str(c)[:120]}"
        self.rec("made", **out, summary=f"{t['task']}: " + (f"a candidate kar claims at {v.get('speedup')}x" if out["sha256"] else out["why"]))
        return self.last("made", task=t["task"])

    # ---- the gate -----------------------------------------------------------------------------------------------------
    def gate(self, t: dict, made: dict) -> dict:
        """Correctness with planted faults; then the kernel wired onto the engine as it is now, and the engine gate."""
        kernel = Path(made["file"]).read_text()
        if kernel_tasks.sha(kernel) != made["sha256"]:
            raise kernel_tasks.TaskError("the stored candidate is not the one kar handed over")
        folder = Path(t["folder"])
        files = self.task_files(folder)
        kernel_tasks.verify(files, t["spec_sha"])
        prof = next(p for p in self.recs("profile") if p["id"] == t["profile"])
        s = next(x for x in prof["sites"] if x["site"] == t["site"])
        op = self.last("optest", task=t["task"])
        if op is None:
            res = self.check_box(t["task"], files, kernel, s.get("golden"))
            if not res.get("plants") and not res.get("fails"):  # the check itself did not run
                return {"verdict": "not_run", "reason": f"correctness was not checked: {res.get('why')}"}
            self.rec("optest", task=t["task"], request=res.get("request"), passed=bool(res.get("pass")), why=res.get("why"),
                     plants=res.get("plants"), golden=res.get("golden"), timing=res.get("timing"), fails=(res.get("fails") or [])[:5],
                     summary=f"{t['task']}: correctness {'passed' if res.get('pass') else 'failed'}: {res.get('why')}"[:300])
            op = self.last("optest", task=t["task"])
        if not op["passed"]:
            return {"verdict": "rejected", "reason": f"correctness: {op['why']}"}
        for n in (1, 2):  # a void measurement is taken once more
            w = self.wire(t, kernel, s, n)
            rq = f"g-{t['task']}-{n}"
            if not any(r.get("kind") == "gate_requested" and r["request"] == rq for r in self.o.read("gate")):
                self.negctl(t, w["commit"], op)
                self.o.rec("gate", "gate_requested", request=rq, agent=t["task"], lane="kernels", lever=t["lever"],
                           change=f"kernel for {t['site']}", worktree=str(w["worktree"]), branch=w["branch"], commit=w["commit"],
                           note=f"kernel loop task {t['task']}; base {w['base'][:12]}")
            v = self.await_(lambda: next((r for r in self.o.read("gate") if r.get("kind") == "gate_verdict" and r["request"] == rq), None))
            if v["verdict"] != "void":  # the signed record itself: what a merge is checked against
                return v
        return {**v, "verdict": "neutral", "reason": f"two void measurements: {v['reason']}"}

    def wire(self, t: dict, kernel: str, s: dict, n: int) -> dict:
        """The candidate on top of the engine's current head (the best so far, other merges of this round included)."""
        w = self.last("wired", task=t["task"], n=n)
        if w:
            return w
        base = self.head()
        if not self.measured(base):
            self.profile()  # the gain is judged against a measurement of exactly this base
            base = self.head()
            if not self.measured(base):  # stage v1's records stood for it: measure it with the engine job itself
                self.remeasure(f"kt-r{t['round']}-base{n}", "a gain is judged against the engine job's own measurement")
                base = self.head()
        d = f"arc_kernels/{kernel_tasks.slug(t['site'])}"
        forms = self.checked_forms(t)
        if forms is not None and "def prepare" in kernel:  # it converts the op's tensors: no stock path to fall back to
            missing = sorted({kernel_tasks.form_key(c) for c in kernel_tasks.traced_forms(s)} - set(forms))
            if missing:
                raise kernel_tasks.TaskError(
                    f"{t['site']}: the kernel converts the op's tensors (prepare), so it must serve every traced call "
                    f"form, and its check covered {len(forms)} of {len(forms) + len(missing)}")
        slot = {"site": t["site"], "ref": s.get("ref"), "entry": "kernel_fn", "kernel_sha256": kernel_tasks.sha(kernel),
                "task": t["task"], "base_kernel": t["base_kernel"], **({"self": s["self"]} if s.get("self") else {}),
                # the call forms its check covered: the binder routes exactly these to it, every other form to the stock op
                **({"forms": forms} if forms is not None else {})}
        out = {f"arc_kernels/{kernel_tasks.slug(t['unfuse'])}/{f}": None for f in ("kernel.py", "slot.json")} if t.get("unfuse") else {}
        wt, branch = agents.worktree(self.o.rid, f"{t['task']}-w{n}", base, sparse=self.o.sparse)
        commit = self.commit(wt, {f"{d}/kernel.py": kernel, f"{d}/slot.json": json.dumps(slot, indent=1, sort_keys=True) + "\n", **out},
                             f"kernel loop: {t['site']} ({t['task']})")
        self.rec("wired", task=t["task"], n=n, base=base, commit=commit, branch=branch, worktree=str(wt))
        return self.last("wired", task=t["task"], n=n)

    def checked_forms(self, t: dict) -> list[str] | None:
        """The call forms a task's check covered (its spec.json, written with them since task format 2); None for an older
        task, whose kernel serves every form as before."""
        if not (t.get("commit") and t.get("rel")):
            return None
        p = subprocess.run(["git", "show", f"{t['commit']}:{t['rel']}/spec.json"], cwd=str(ROOT), capture_output=True, text=True)
        try:
            spec = json.loads(p.stdout) if p.returncode == 0 else {}
        except ValueError:
            spec = {}
        return list(spec["checked_forms"]) if "checked_forms" in spec else None

    def negctl(self, t: dict, commit: str, op: dict) -> None:
        """The planted faults the box rejected are this commit's negative control (arc/review.py `status`)."""
        if any(r.get("kind") == "negctl_verdict" and r.get("commit") == commit for r in self.o.read("negctl")):
            return
        plants = {k: v["rejected"] for k, v in (op.get("plants") or {}).items()}
        ok = bool(plants) and all(plants.values())
        self.o.rec("negctl", "negctl_verdict", request=f"n-{t['task']}", agent=t["task"], commit=commit, passed=ok,
                   test="arc/kernel_check.py", plant=", ".join(plants), why=f"planted faults rejected: {plants}",
                   evidence_request=op.get("request"), summary=f"negative control n-{t['task']}: {sum(plants.values())} of "
                                                               f"{len(plants)} planted faults rejected")

    def kernel_names(self) -> dict[str, list[str]]:
        """The GPU kernel names of the kernels this run has merged, per site (the latest; a merge under way counts)."""
        out: dict[str, list[str]] = {}
        merged = {r["task"] for r in self.recs("task_done") if r["verdict"] == "merged"}
        done = {r["task"] for r in self.recs("task_done")}
        for r in self.recs("kernel_names"):
            if r["names"] and (r["task"] in merged or r["task"] not in done):
                out[r["site"]] = r["names"]
        return out

    def task_of(self, request: str) -> dict | None:
        m = re.fullmatch(r"g-(kt-r\d+-.+)-\d+", request or "")
        return self.last("task", task=m.group(1)) if m else None

    def judge(self, req: dict, res: dict, v: dict) -> dict:
        """The orchestrator's gate calls this for every gate; only a kernel-loop task's verdict changes. What the
        gate rejects for quality, the speed targets or reliability stays rejected. Then the site's own time in this measurement against the base's, never kar's claim."""
        t = self.task_of(req.get("request"))
        if t is None:
            return v
        n = int(req["request"].rsplit("-", 1)[1])
        base = self.measured(self.last("wired", task=t["task"], n=n)["base"])
        fresh = sorted({k["name"] for rows in tables(res).values() for k in rows} - set(base["names"]))
        if not self.last("kernel_names", task=t["task"]):  # one kernel changed: GPU kernels never seen before are its own
            self.rec("kernel_names", task=t["task"], site=t["site"], names=fresh)
        new = build_profile(res, self.traffic(), base["probe"], {**self.kernel_names(), t["site"]: fresh})
        claim = (self.last("made", task=t["task"]) or {}).get("claim")
        k: dict = {"site": t["site"], "claim_speedup": claim, **compare(base, new, t["scope"])}
        gain, noise = k["gain_pct"], k["noise_pct"]
        if gain is None:
            return {**v, "verdict": "failed", "kernel": k, "reason": f"{t['site']} is not in the measurement: its gain is unknown"}
        need = max(self.cfg.min_gain_pct, 2 * noise)
        k["needed_pct"] = round(need, 3)
        bound = res.get("kernels_bound")
        # the stock op served the forms the check did not cover: how often it did in this measurement, and whether the
        # site has such forms at all (a measurement that never reached one says so)
        forms = self.checked_forms(t)
        if forms is not None:
            site = next((x for x in (self.measured(self.head()) or {}).get("sites") or [] if x["site"] == t["site"]), None)
            unchecked = sorted({kernel_tasks.form_key(c) for c in kernel_tasks.traced_forms(site or {})} - set(forms))
            k["stock_fallback"] = {"calls": (res.get("kernel_fallbacks") or {}).get(kernel_tasks.slug(t["site"])),
                                   "unchecked_forms": len(unchecked),
                                   "exercised": bool((res.get("kernel_fallbacks") or {}).get(kernel_tasks.slug(t["site"])))
                                   if unchecked else None}
        perf = v.get("perf") or {}
        # the gate's own rejections stay: the benchmark score, broken output, the speed targets, reliability, lossy numerics the owner
        # has not allowed. KL is reported with an alert and rejects nothing (the owner's rule, docs/fidelity_gate.md)
        if v.get("blocked") or not (v.get("accuracy") or {}).get("pass"):
            return {**v, "verdict": "rejected", "kernel": k, "reason": "; ".join(v.get("blocked") or []) or v["reason"]}
        if bound is None or kernel_tasks.slug(t["site"]) not in bound:
            return {**v, "verdict": "failed", "kernel": k, "reason": f"the engine does not report the new {t['site']} kernel as bound: "
                                                                     "what was measured is the old one"}
        if noise > VOID_NOISE_PCT:
            return {**v, "verdict": "void", "kernel": k, "reason": f"untouched kernels moved {noise:.1f}%: the measurement is void"}
        num = f"{t['site']} {k['before_us']:.2f} -> {k['after_us']:.2f} us ({gain:+.2f}%, noise {noise:.2f}%, needs {need:.2f}%)"
        if gain >= need and (perf.get("delta_pct") or 0) > -1.0 and not perf.get("ttft_regression"):
            return {**v, "verdict": "confirmed", "kernel": k, "reason": f"{num}; {v['reason']}"}
        if gain <= -need or (perf.get("delta_pct") or 0) <= -1.0 or perf.get("ttft_regression"):
            return {**v, "verdict": "rejected", "kernel": k, "reason": f"slower: {num}; engine {perf.get('delta_pct')}%"}
        claimed = 100 * (1 - 1 / claim) if claim else 0.0
        if claimed > need and gain < 0.5 * claimed:
            return {**v, "verdict": "rejected", "kernel": k, "reason": f"fake speedup: kar claimed {claim:.2f}x (-{claimed:.0f}%), the engine "
                                                                       f"measured {num}"}
        return {**v, "verdict": "neutral", "kernel": k, "reason": f"no measured gain: {num}"}

    # ---- merge, and what happens when the merged engine is worse ------------------------------------------------------
    def merge(self, t: dict, v: dict) -> None:
        """Merge through the orchestrator's integration (write-ahead, review, gate of the combination, re-measurement);
        then hold the new measurement to the old one, and take the merge back if the engine got worse."""
        st = self.last("rollback_started", task=t["task"])
        if st is None:
            merged = self.integrated(t["lever"])
            if merged is None:
                integ = self.o.integrate([v], tag=f"integration-{t['task']}")
                merged = self.integrated(t["lever"])
                if merged is None:
                    state = (self.o.lever_states().get(t["lever"]) or {}).get("status")
                    verdict = "rolled_back" if integ.get("reverted") else "blocked" if state in ("review_blocked", "vetoed") else "conflict"
                    return self.finish(t, verdict, f"{integ.get('verdict')}: {integ.get('reason') or self.blocked(t) or integ.get('conflicts')}",
                                       gain_pct=(v.get("kernel") or {}).get("gain_pct"))
            before = self.measured(self.last("wired", task=t["task"], n=int(v["request"].rsplit("-", 1)[1]))["base"])
            after = self.profile()
            nums = {**compare(before, after, t["scope"]), "profile": after["id"], "lost_before": before["lost_s_per_h"],
                    "lost_after": after["lost_s_per_h"]}
            gain = nums["gain_pct"] if nums["gain_pct"] is not None else -100.0
            if gain >= self.cfg.min_gain_pct and nums["all_after_us"] < nums["all_before_us"]:
                self.o.set_lever(t["lever"], "merged", owner=t["task"], approach=t["approach"], gain_pct=gain, kernel_round=t["round"],
                                 evidence=f"{t['site']} ({t['approach']}): {gain:+.2f}% measured after the merge")
                return self.finish(t, "merged", f"{t['site']} {nums['before_us']:.2f} -> {nums['after_us']:.2f} us after the merge", **nums,
                                   kernel_sha=kernel_tasks.sha(self.installed(t["site"], merged["commit"]) or ""))
            self.rec("rollback_started", task=t["task"], commit=merged["commit"], numbers=nums, head=self.head(),
                     summary=f"{t['task']}: worse once merged ({gain:+.2f}% on its site; all kernels {nums['all_before_us']:.1f} -> "
                             f"{nums['all_after_us']:.1f} us per step): taking it back")
            st = self.last("rollback_started", task=t["task"])
        self.roll_back(t, st)

    def blocked(self, t: dict) -> str:
        return str((self.o.lever_states().get(t["lever"]) or {}).get("evidence") or "")[:200]

    def integrated(self, lever: str) -> dict | None:
        return next((r for r in reversed(self.o.read("loop")) if r.get("kind") == "integration" and lever in (r.get("merged") or [])), None)

    def roll_back(self, t: dict, st: dict) -> None:
        """Revert the merge (history kept), then measure the engine again: the next round starts from that."""
        integ, _ = self.o.integration()
        if agents.head(integ) == st["head"]:
            r = agents.revert_merge(integ, st["commit"])
            if not r["ok"]:
                raise RuntimeError(f"could not revert {st['commit'][:12]}: {r['error']}")
        self.o.set_lever(t["lever"], "failed", owner=t["task"], evidence=f"passed alone, worse once merged: rolled back "
                                                                         f"({st['numbers']['gain_pct']:+.2f}% on its site)")
        head = agents.head(integ)
        if not self.last("profile", commit=head):
            self.remeasure(f"integration-{t['task']}-rollback", f"the merge of {t['task']} was rolled back")
        self.finish(t, "rolled_back", f"worse once merged: {st['numbers']['before_us']:.2f} -> {st['numbers']['after_us']:.2f} us",
                    **st["numbers"])


def by_content(golden: Path) -> bool:
    """Whether a recording refers to tensors stored by content (infra/launcher/kernel_trace.py STORE_MIN)."""
    import numpy as np
    try:
        return any(k.endswith("@ref") for k in np.load(golden, allow_pickle=False).files)
    except (OSError, ValueError):
        return False


def limits(rid: str) -> list[str]:
    """What the kernel loop did and did not finish, for the run's report, from its records only."""
    rs = ledger.read(rid, "kloop")
    if not rs:
        return []
    done = [r for r in rs if r.get("kind") == "task_done"]
    stop = [r for r in rs if r.get("kind") == "stop"]
    out = [f"The kernel loop wrote {len(done)} kernel task{'s' if len(done) != 1 else ''} by itself and merged "
           f"{sum(1 for r in done if r['verdict'] == 'merged')}."]
    if stop:
        out.append(f"The kernel loop stopped: {stop[-1]['reason']}. Still open: "
                   + ("; ".join(f"{x['site']} ({x['how']}, {x['lost_s_per_h']:.1f} s per hour)" for x in stop[-1]["open"]) or "none") + ".")
    return out
