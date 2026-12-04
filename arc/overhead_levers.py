"""Stage v3's levers (docs/v3_overheads.md section 4) as data, and the rule that makes each one applicable as code: a
lever is proposed for an overhead site only when the site's own measurements call for it, and the brief says which.

Pure: plain dicts in, plain data out. A site is what arc/overhead_loop.py's `sites()` returns (kind, lost_ms, step_ms,
regime, evidence); `scaling` is what `overhead_loop.scaling()` measured for it from drill-down shapes of one engine start.
"""
from __future__ import annotations

import re

# id: what the task changes, the lane that changes it, and the site kinds it can apply to
LEVERS: dict[str, dict] = {
    "L1": {"text": "graph the prompt and mixed steps (breakable or piecewise CUDA graphs per chunk shape)",
           "lane": "step", "kinds": ("H3",)},
    "L2": {"text": "persistent or batched graphs: one graph per step shape, device-side loops for drafts, conditional nodes",
           "lane": "step", "kinds": ("H3", "H6")},
    "L3": {"text": "take host work off the step: prepare the next step while the GPU runs (overlap), async metadata, "
                   "pinned buffers", "lane": "runtime", "kinds": ("H1", "H2", "H5")},
    "L4": {"text": "make per-step bookkeeping incremental: work over a request's whole history done once, then new tokens "
                   "only", "lane": "runtime", "kinds": ("H1",)},
    "L5": {"text": "remove host syncs: device-side decisions, one sync per step", "lane": "runtime", "kinds": ("H1",)},
    "L6": {"text": "rewrite the hot host path in the engine's native layer or a model/hardware subclass, keeping the "
                   "template", "lane": "runtime", "kinds": ("H1", "H5")},
    "L7": {"text": "fuse or megakernel the many small kernels (proposed to the v2 kernel loop)", "lane": "step",
           "kinds": ("H6",)},
    "L8": {"text": "even out the ranks' work before each collective: expert placement or replication of hot experts "
                   "(load balancing by measured routing), so no rank arrives late", "lane": "runtime", "kinds": ("H7",)},
    "L9": {"text": "overlap the collective with compute (the shared expert, the next layer's attention, a second "
                   "micro-batch), so its waiting is hidden", "lane": "step", "kinds": ("H7",)},
    "L10": {"text": "a fused or one-shot collective for small messages (NVLink one-shot/two-shot all-reduce, fused into the "
                    "GEMM epilogue), where the transfer is latency-bound", "lane": "step", "kinds": ("H7",)},
}
LATENCY_BOUND_US = 50.0  # a collective whose transfer per call is under this is latency-bound (L10 applies)
HELD = (0.35, 0.65)  # lost time at half the users (or half the tokens) over the full shape: it grows with what is held
THRESHOLD = 0.1  # both half shapes under this share of the full shape's lost time: it switches on past a size
PY_SHARE = 0.2  # the sampler's Python frames in at least this share of the idle samples: the host path runs in Python
MANY_KERNELS = 200  # kernels per step above which gaps between them are a fusion question


def lane(lever: str) -> str:
    return LEVERS[lever]["lane"]


def text(lever: str) -> str:
    return LEVERS[lever]["text"]


def grows_with_held(scaling: dict | None) -> tuple[bool | None, str]:
    """Whether the site's lost time grows with the tokens the batch holds, from its drill-down: half the tokens per user
    at the same users decides it; without that, half the users (tokens held and requests not separated)."""
    s = scaling or {}
    ratios = [(s.get(k) or {}).get("ratio") for k in ("half_tokens", "half_users")]
    if ratios[0] is not None and ratios[1] is not None and max(ratios) < THRESHOLD:
        return False, (f"a threshold, not a proportion: at half the tokens the lost time is {ratios[0]:.2f} of the full "
                       f"shape's and at half the users {ratios[1]:.2f}; the work appears only past a size between the "
                       "half shapes and the full one (a buffer, a pool or a path that switches), so the task finds that "
                       "size first")
    for key, what in (("half_tokens", "half the tokens per user"), ("half_users", "half the users")):
        r = (s.get(key) or {}).get("ratio")
        if r is not None:
            inside = HELD[0] <= r <= HELD[1]
            return inside, (f"at {what} the lost time is {r:.2f} of the full shape's (" +
                            ("grows with what the batch holds" if inside else f"outside {HELD[0]}-{HELD[1]}: it does not "
                             "grow in proportion") + ")" + ("" if key == "half_tokens" else
                                                            "; tokens per user not varied, so tokens held and requests "
                                                            "are not told apart"))
    return None, "no drill-down at half the users or half the tokens yet"


def applicable(site: dict, scaling: dict | None = None) -> list[tuple[str, str]]:
    """[(lever, why)] for one site, in the order a task should try them: the rule's evidence named in each why."""
    kind, ev = site["kind"], site.get("evidence") or {}
    out: list[tuple[str, str]] = []
    if kind == "H1":
        held, why = grows_with_held(scaling)
        if held or why.startswith("a threshold"):  # history-sized work, either growing with it or switched on by it
            out.append(("L4", why))
        syncs = ev.get("syncs_per_step") or 0.0
        if syncs > 1.05:
            out.append(("L5", f"{syncs:.2f} host syncs per step (one is the token read-back)"))
        out.append(("L3", f"{site['lost_ms']} ms per step of host work before the next launch, with the GPU idle"))
        stacks = ev.get("stacks") or []
        py = sum(st.get("share", 0.0) for st in stacks if any(re.search(r"\.py:", f) for f in st.get("frames") or []))
        if py >= PY_SHARE:
            out.append(("L6", f"Python frames in {100 * py:.0f}% of the idle samples (top: {stacks[0]['frames'][0]})"))
    elif kind == "H2":
        out.append(("L3", f"{site['lost_ms']} ms per step launched but not started: a dependency or another GPU"))
    elif kind == "H3":
        regime = site.get("regime", "")
        if regime.startswith(("prefill", "mixed")):
            out.append(("L1", f"prompt or mixed steps run eager: {ev.get('launches_per_step')} launches per step"))
        out.append(("L2", f"no graph launch in the step, {ev.get('launches_per_step')} kernel launches per step"))
    elif kind == "H5":
        out.append(("L3", f"one-off long steps {ev.get('one_off_steps_ms')} ms against a median of {site['step_ms']} ms"))
        out.append(("L6", "a periodic host task in the step path (its stacks name it when the sampler ran)"))
    elif kind == "H7":
        out.append(("L8", f"{site['lost_ms']} ms per step waiting for the slowest rank inside collectives"
                          + (f"; the last rank to arrive rotates ({ev.get('arrived_last')})" if ev.get("arrived_last") else "")))
        out.append(("L9", "the waiting sits inside the collective kernels while compute could run"))
        per_call = ev.get("transfer_us_per_call")
        if per_call is not None and per_call < LATENCY_BOUND_US:
            out.append(("L10", f"{per_call:.0f} us of transfer per call: latency-bound"))
    elif kind == "H6":
        k = ev.get("kernels_per_step") or 0
        if k >= MANY_KERNELS:
            out.append(("L7", f"{site['lost_ms']} ms per step in gaps under the split's threshold, {k:.0f} kernels per step"))
        out.append(("L2", "gaps between the graph's kernels (node launch latency)"))
    return [(lv, why) for lv, why in out if kind in LEVERS[lv]["kinds"]]


def prediction_frame(site: dict, lever: str) -> dict:
    """What the task's own prediction must state before its first GPU run, with the numbers that would be expected if the
    lever removed the whole site: the site's lost ms after, the step after, and what proves it wrong."""
    lost, step = float(site["lost_ms"]), float(site.get("mean_step_ms") or site["step_ms"])
    return {"lost_ms_before": lost, "step_ms_before": step, "if_all_removed_step_ms": round(step - lost, 3),
            "pass_needs": f"lost at this site at most {round(lost / 2, 3)} ms (half removed) and the step below {step} ms",
            "must_state": "lost ms at this site after the change, the step after, the other scenarios unchanged within 1%, "
                          "and what proves it wrong, before any GPU run"}
