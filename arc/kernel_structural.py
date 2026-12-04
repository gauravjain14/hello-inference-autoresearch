"""Structural levers from the same measurements the kernel loop ranks by (docs/kernel_loop.md).

A profile of kernels cannot see a change that cuts the number of steps, or a step that waits for another. So each round
the loop also works out, from measured numbers only, how many seconds per hour of served traffic each structural cause
costs, and proposes the matching levers. `lost_s_per_h` is the most that cause can cost (its bound), never a promise;
where a number is missing, the proposal is to measure it, and it carries no gain.
"""
from __future__ import annotations

HOUR = 3600.0


def _num(x) -> float | None:
    return float(x) if isinstance(x, (int, float)) and not isinstance(x, bool) else None


def _mix(signals: dict) -> dict:
    """Summed step-time milliseconds over every measured concurrency point."""
    out = {"prefill": 0.0, "mixed": 0.0, "mixed_prefill": 0.0, "decode": 0.0}
    for m in (signals.get("step_mix_by_conc") or {}).values():
        for k in out:
            out[k] += float(((m or {}).get("time_ms") or {}).get(k) or 0.0)
    return out


def propose(profile: dict, signals: dict | None, step: dict | None, spec: dict) -> list[dict]:
    """Proposals, largest bound first: {lever, lane, phase, regime, lost_s_per_h, est_gain_pct, evidence, cause, numbers}.
    profile: the loop's profile (sites with us, floor_us and lost_s_per_h per site; regimes with wall_us and weight)."""
    sig, step, out = signals or {}, step or {}, []
    regs = profile.get("regimes") or {}
    sites = profile.get("sites") or []
    decode = {k: r for k, r in regs.items() if k.startswith("decode")}
    decode_share = sum(r.get("weight") or 0 for r in decode.values())
    prefill_share = sum(r.get("weight") or 0 for k, r in regs.items() if k.startswith("prefill"))

    def add(cause: str, lever: str, lane: str, lost_s: float | None, evidence: str, phase: str | None = None,
            regime: str | None = None, **numbers) -> None:
        out.append({"cause": cause, "lever": lever, "lane": lane, "phase": phase, "regime": regime,
                    "lost_s_per_h": None if lost_s is None else round(lost_s, 2),
                    "est_gain_pct": None if lost_s is None else round(min(95.0, 100 * lost_s / HOUR), 2),
                    "evidence": evidence, "numbers": numbers})

    # 1. tokens per step: a step that yields more tokens removes whole steps
    spec_acc = sig.get("spec_acceptance") or {}
    tps = _num((spec_acc or {}).get("tokens_per_step")) if isinstance(spec_acc, dict) else None
    if decode_share:
        if tps is None and not spec_acc:
            lane = "specdec" if (spec.get("lanes") or {}).get("specdec") else "sched"
            add("tokens_per_step", "Measure how many tokens each decode step yields per sequence, and what longer, tree or "
                "prefill-carried verification would yield", lane, None,
                "no tokens-per-step number in the diagnostic pass: the step count cannot be judged from kernels alone",
                decode_share=round(decode_share, 4))
        else:
            t = tps or 1.0
            add("tokens_per_step", "Raise the tokens each decode step yields (longer or tree verification, verify blocks "
                "carried in prefill steps)", "specdec", decode_share * HOUR * (1 - t / (t + 1)),
                f"{t:.2f} tokens per step per sequence; one more per step removes {100 * (1 - t / (t + 1)):.0f}% of decode "
                f"steps ({100 * decode_share:.0f}% of step time)", "weights (GEMM + MoE)", tokens_per_step=t)
    # 2. who stalls whom: decode rows waiting while prompt work runs in their step
    mix = _mix(sig)
    total = mix["prefill"] + mix["mixed"] + mix["decode"]
    if total:
        stall = mix["mixed_prefill"] / total * HOUR
        add("stall", "Stop prompt work from holding decode rows: decode priority, smaller mixed chunks, a separate prefill "
            "path", "sched", stall,
            f"prompt work inside mixed steps takes {100 * mix['mixed_prefill'] / total:.1f}% of step time while decode rows "
            "wait", "prefill", mixed_prefill_ms=round(mix["mixed_prefill"], 1), total_ms=round(total, 1))
        add("schedule", "Cut prompt work itself: prefix reuse, prompt chunk at the compute ridge, skip layers the reference "
            "skips", "sched", mix["prefill"] / total * HOUR,
            f"prefill-only steps take {100 * mix['prefill'] / total:.1f}% of step time", "prefill",
            prefix_hit_rate=sig.get("prefix_hit_rate"), prefill_ms=round(mix["prefill"], 1))
    # 3. batching: what running below the measured top batch costs per token
    walls = {int(r["batch"]): float(r["wall_ms"]) for r in (step.get("regimes") or [])
             if r.get("batch") and r.get("wall_ms")}
    p50 = _num((sig.get("step_mix") or {}).get("decode_batch_p50"))
    if len(walls) >= 2:
        lo, hi = min(walls), max(walls)
        fixed = max(0.0, (walls[lo] * hi - walls[hi] * lo) / (hi - lo))  # wall(b) = fixed + slope x b, two points
        b = max(1.0, p50 or hi)
        per_tok, best = (fixed + (walls[hi] - fixed) / hi * b) / b, walls[hi] / hi
        waste = max(0.0, 1 - best / per_tok) if per_tok else 0.0
        add("batching", "Keep decode batches full: hold and join rows across arrivals (persistent batching)", "sched",
            decode_share * HOUR * waste,
            f"{fixed:.2f} ms of each decode step does not depend on the batch; at the median batch of {b:g} a token costs "
            f"{per_tok:.3f} ms against {best:.3f} ms at {hi}", "host gap", fixed_ms=round(fixed, 4), batch_p50=b, batch_top=hi)
    # 4. fusion, megakernel, prefetch
    small = [s for s in sites if s.get("family") in ("elementwise", "other")]
    if small:
        add("fusion", "Fuse small kernels into their neighbours: " + ", ".join(s["site"] for s in
            sorted(small, key=lambda s: -s["lost_s_per_h"])[:4]), "step", sum(s["lost_s_per_h"] for s in small),
            f"{len(small)} small kernels cost {sum(s['lost_s_per_h'] for s in small):.1f} s per hour; fused into a kernel that "
            "already moves their data they cost close to nothing", "elementwise + norms", sites=[s["site"] for s in small])
    launches = {k: sum(float((s.get("regimes") or {}).get(k, {}).get("calls") or 0) for s in sites) for k in decode}
    launch_us = float((profile.get("probe") or {}).get("launch_us") or 0)
    host = sum(float(r.get("host_gap_us") or 0) / r["wall_us"] * (r.get("weight") or 0) * HOUR
               for r in decode.values() if r.get("wall_us"))
    launch = sum(launches[k] * launch_us / r["wall_us"] * (r.get("weight") or 0) * HOUR
                 for k, r in decode.items() if r.get("wall_us"))
    if decode:
        add("megakernel", "One persistent kernel per layer or per step, with PDL between what stays separate", "step",
            launch + host,
            f"{max(launches.values(), default=0):.0f} launches per decode step ({launch:.1f} s per hour at {launch_us:.2f} us each) "
            f"plus {host:.1f} s per hour of gaps between them", "host gap", launches=launches, launch_us=launch_us,
            host_s_per_h=round(host, 2))
        add("host", "Take the host out of the decode step: device-side scheduling, overlapped submission, a compiled driver",
            "runtime", host, f"the GPU waits {host:.1f} s per hour for the host in decode", "host gap")
    mem = [s for s in sites if s.get("bound") == "memory" and s.get("lost_s_per_h")]
    if mem:
        lost = sum(s["lost_s_per_h"] for s in mem)
        add("prefetch", "Stream weights ahead across layer boundaries (prefetch the next layer while this one computes)",
            "step", lost, f"{len(mem)} memory-bound kernels lose {lost:.1f} s per hour against their bandwidth floor: "
            + ", ".join(s["site"] for s in sorted(mem, key=lambda s: -s["lost_s_per_h"])[:3]), "weights (GEMM + MoE)")
    # 5. balance between experts and ranks
    imb = (sig.get("expert_imbalance") or {}).get("max_over_mean_per_layer") or []
    moe = sum(s["us"] * (regs.get(s.get("top_regime"), {}).get("weight") or 0) / max(1e-9, regs.get(s.get("top_regime"), {})
              .get("wall_us") or 1e9) for s in sites if s.get("family") == "moe") * HOUR
    if imb and moe:
        mean = sum(imb) / len(imb)
        add("balance", "Balance routed experts across ranks for each batch (replicate hot experts)", "sched",
            moe * (1 - 1 / max(1.0, mean)), f"the busiest expert carries {mean:.2f}x the mean load; expert work takes "
            f"{moe:.1f} s per hour", "weights (GEMM + MoE)", max_over_mean=round(mean, 3))
    # 6. collectives (comm sites from every rank's recording, arc/comm_accounting.py): waiting for the slowest rank, and
    # transfer the step waits for
    for s in sorted((s for s in sites if s.get("family") == "comm" and s.get("lost_s_per_h")), key=lambda s: -s["lost_s_per_h"]):
        kind = s.get("kind") or "collective"
        if s.get("part") == "skew":
            add("comm_skew", f"Balance the work before each {kind.replace('_', '-')} across ranks (the context-parallel row "
                "split, expert placement and replication, routing balance), so no rank waits for the slowest",
                "sched", s["lost_s_per_h"], f"{s['site']}: ranks wait {s['us']:.0f} us per step (weighted) for the slowest "
                f"one; balanced, that wait is 0 ({s['lost_s_per_h']:.1f} s per hour)", "collectives", s.get("top_regime"),
                site=s["site"], kernels=s.get("kernels"))
        else:
            add("comm_overlap", f"Hide the {kind.replace('_', '-')} under compute: chunk it and overlap each piece with the "
                "next layer's work, or fuse it into its neighbours (one kernel that computes and sends)", "step",
                s["lost_s_per_h"], f"{s['site']}: {s['us']:.0f} us per step (weighted) of transfer the step waits for, "
                f"against a floor of {s['floor_us']:.0f} us ({s['lost_s_per_h']:.1f} s per hour above it)", "collectives",
                s.get("top_regime"), site=s["site"], kernels=s.get("kernels"), floor_basis=s.get("floor_basis"))
    return sorted(out, key=lambda x: -(x["lost_s_per_h"] if x["lost_s_per_h"] is not None else 1e9))
