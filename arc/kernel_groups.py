"""Which ops to make one kernel of: a search, not a fixed choice (docs/kernel_loop.md).

A region is an engine function that runs several traced ops (a block, a layer, a step); the tracer sees which op runs
inside which. So every round has these choices (`arms`) next to each other:

  kernel      one op on its own
  fusion      a region of several ops as one kernel
  megakernel  a region with most of the kernel time (MEGA_SHARE or more)
  split       a fused region that stopped improving: one of its ops on its own again, with the fused kernel taken out

Each arm is worth the seconds it could save times how often that kind of change has worked in this run so far. The first
guess for `fusion` and `megakernel` is lower than for `kernel`, because they are harder; every measured result moves it.
Arms that overlap (an op and the region around it) are never open in the same round.
"""
from __future__ import annotations

APPROACHES = ("kernel", "fusion", "megakernel", "split", "drafter", "layout", "scheduling", "runtime", "precision", "cache", "settings")
MEGA_SHARE = 0.6
PRIOR = {"kernel": (1, 1), "split": (1, 1), "fusion": (1, 2), "megakernel": (1, 3)}  # (worked, did not): a starting guess
CAUSE = {"tokens_per_step": "drafter", "stall": "scheduling", "schedule": "scheduling", "batching": "scheduling", "fusion": "fusion",
         "megakernel": "megakernel", "host": "runtime", "prefetch": "layout", "balance": "layout", "kernel_stopped": "fusion",
         "comm_skew": "layout", "comm_overlap": "fusion"}
LANE = {"kernels": "kernel", "step": "fusion", "sched": "scheduling", "runtime": "runtime", "specdec": "drafter", "arith": "precision"}


# words -> approach, first match wins. Moving experts between GPUs is a layout change, and one CUDA graph for a whole step is
# a change of the runtime: neither makes one kernel out of several.
WORDS = (("megakernel", "megakernel"), ("hot-expert", "layout"), ("hot expert", "layout"), ("eplb", "layout"),
         ("expert replication", "layout"), ("balance routed experts", "layout"), ("cuda graph", "runtime"), ("fus", "fusion"),
         ("draft", "drafter"), ("kv cache", "cache"), ("kv tier", "cache"), ("prefix", "cache"), ("chunk", "scheduling"),
         ("admission", "scheduling"), ("decode priority", "scheduling"), ("layout", "layout"))
FORMAT = ("fp8", "fp4", "quant", "bf16")  # number formats: only when the lever is not a kernel somebody is making faster


def approach_of(lever: dict) -> str | None:
    """The approach of a lever record that names none (an agent's): from its words, else its lane."""
    if lever.get("approach") in APPROACHES:
        return lever["approach"]
    t, lane = str(lever.get("lever") or "").lower(), str(lever.get("lane"))
    for word, a in WORDS:
        if word in t:
            return a
    if lane == "kernels" or "(kar)" in t or "gemm" in t:
        return "kernel"
    if any(w in t for w in FORMAT):
        return "precision"
    return "cache" if "cache" in t else LANE.get(lane)


def children(sites: list[dict], region: str) -> list[str]:
    return [s["site"] for s in sites if region in (s.get("inside") or [])]


def leaves(sites: list[dict]) -> list[dict]:
    """The sites whose times add up: every op, and a region only when its ops no longer run (it is one kernel now)."""
    return [s for s in sites if s.get("family") != "region" or not children(sites, s["site"])]


def relatives(sites: list[dict], site: str, known: dict | None = None) -> set[str]:
    """A site, what runs inside it and what it runs inside of. known: {site: regions} seen in earlier profiles, so the ops of
    a region that is fused now still count."""
    inside = {**(known or {}), **{s["site"]: list(s.get("inside") or []) for s in sites if s.get("inside")}}
    return {site, *inside.get(site, []), *(k for k, v in inside.items() if site in v)}


def track(dones: list[dict]) -> dict[str, float]:
    """How often each approach has worked in this run: (worked + guess) / (measured + guesses)."""
    out = {}
    for a, (w, f) in PRIOR.items():
        for d in dones:
            if d.get("approach") == a:
                w += d["verdict"] == "merged"
                f += d["verdict"] in ("rejected", "neutral", "rolled_back", "no_candidate")
        out[a] = round(w / (w + f), 4)
    return out


def arms(sites: list[dict], dones: list[dict], split: list[dict]) -> list[dict]:
    """Every open choice with its value, best first. sites: the open gaps of this profile; split: ops of fused regions that
    stopped improving, as an earlier profile measured them ({site, ..., unfuse})."""
    total = sum(s["lost_s_per_h"] for s in leaves(sites)) or 1.0
    odds, out = track(dones), []
    for s in sites:
        a = "kernel"
        if s.get("family") == "region":
            a = "megakernel" if s["lost_s_per_h"] >= MEGA_SHARE * total and len(s.get("members") or []) > 2 else "fusion"
        out.append({**s, "approach": a})
    out += [{**s, "approach": "split"} for s in split]
    for x in out:
        x["odds"], x["value"] = odds[x["approach"]], round(odds[x["approach"]] * x["lost_s_per_h"], 4)
    return sorted(out, key=lambda x: (-x["value"], -x["lost_s_per_h"], x["site"]))


def choose(ranked: list[dict], n: int, known: dict) -> list[dict]:
    """The best n arms that do not overlap: no op together with a region around it, no fused kernel taken out twice."""
    picked, blocked, opened = [], set(), set()
    for x in ranked:
        out = x.get("unfuse")
        if x["site"] not in blocked and (out is None or out not in opened | {p["site"] for p in picked}):
            picked.append(x)
            blocked |= relatives(ranked, x["site"], known) | ({out} if out else set())
            opened |= {out} if out else set()
        if len(picked) == n:
            break
    return picked
