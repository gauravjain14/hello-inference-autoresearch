"""The run's deployment layout as the Resin engine job runs it.

A plan's layout names its pools in the planner's terms (arc/planner/api.py `_pools`): per pool, engine copies, GPUs
per engine, tensor parallelism, expert parallelism and attention data parallelism. Resin takes one `Parallelism` per
engine: world size, attention DP, attention TP, EP and CP (expert TP is what EP leaves: world size // EP). Engine
copies run side by side, each on its own GPUs, behind the session router (infra/launcher/router.py).

    topology(layout, preset, gpus) -> {"world_size", "attn_dp", "attn_tp", "ep", "cp", "copies", "source", "chosen",
                                       "label"}
    why_not(pools)                 -> None when the engine job can run that layout exactly, else the reason
    settings(layout)             -> the engine settings the layout carries: {"chunk": prompt tokens per step}, or {}
    unsupported(topo, caps)      -> None when the model's engine code supports every axis the topology uses, else why
    runner_reason(resin_runner(...)) -> None when the engine job has a runner for that model and engine size
    engine_gpus(layout, gpus)      -> GPUs per engine copy, the size the registry's runner is looked up for

The job runs a layout exactly or refuses it with the reason; it never runs a different one. Pure Python: the planner
reads why_not to choose among the layouts the engine can deploy.
"""
from __future__ import annotations

AXES = ("world_size", "attn_dp", "attn_tp", "ep", "cp")
CHUNK = (256, 65536)  # prompt tokens per step the engine job accepts


class NotDeployable(ValueError):
    """The engine job can't run this layout exactly."""


def why_not(pools: list[dict]) -> str | None:
    """Why the engine job can't run a layout with these pools exactly, or None when it can."""
    if not pools:
        return "the layout names no pools"
    roles = sorted(str(p.get("role")) for p in pools)
    if roles != ["serve"]:
        kind = "attention-FFN disaggregation" if "ffn" in roles else "prefill-decode disaggregation"
        return f"{kind} ({' + '.join(roles)} pools): the engine job runs one co-located pool"
    p = pools[0]
    if int(p.get("pp") or 1) > 1:
        return f"pipeline parallelism {p['pp']}: Resin has no pipeline parallelism"
    if p.get("host_kv"):
        return "a host KV tier: not yet proven with Resin's host prefix tier at this layout"
    if p.get("checkpoint"):
        return f"a saved point every {int(p['checkpoint']):,} prompt tokens: the engine job has no setting for it"
    chunk = p.get("chunk")
    if chunk is not None and (isinstance(chunk, bool) or not isinstance(chunk, int) or not CHUNK[0] <= chunk <= CHUNK[1]
                              or chunk % 128):
        return f"a prompt chunk of {chunk}: the engine job takes {CHUNK[0]} to {CHUNK[1]:,} tokens, in steps of 128"
    world, dp, cp = (int(p.get(k) or 1) for k in ("gpus_per_engine", "dp_attention", "cp"))
    if world % (dp * cp):
        return f"{dp} attention copies x {cp} context-parallel GPUs do not divide {world} GPUs"
    return None


def settings(layout: dict | None) -> dict:
    """The engine settings a chosen layout carries. They win over arc_engine.json: the layout was measured with them."""
    pools = (layout or {}).get("pools") or []
    if not (layout or {}).get("chosen") or len(pools) != 1 or not pools[0].get("chunk"):
        return {}
    return {"chunk": int(pools[0]["chunk"])}


def unsupported(topo: dict, caps: dict | None) -> str | None:
    """Why the model's engine code can't run this topology, from what it declares (registry.parallel_capabilities). None
    when it can, or when it declares nothing (then the engine's own start check decides)."""
    if caps is None:
        return None
    bad = [f"{k} {topo[k]}" for k in ("attn_dp", "attn_tp", "cp", "ep") if int(topo.get(k) or 1) > 1 and not caps.get(k)]
    return f"the model's engine code does not support {', '.join(bad)}" if bad else None


def engine_gpus(layout: dict | None, gpus: int) -> int:
    """GPUs per engine copy: the planned layout's, else all of the job's (the registry's runner is looked up for one
    engine's GPUs, so copies of a one-GPU preset count as that preset)."""
    pools = (layout or {}).get("pools") or []
    if (layout or {}).get("chosen") and len(pools) == 1:
        return int(pools[0].get("gpus_per_engine") or gpus)
    return gpus


def runner_reason(rr: dict) -> str | None:
    """Why the engine job has no runner for a registry answer (infra.launcher.registry.resin_runner), or None."""
    if not rr.get("supported"):
        return f"no Resin registry runner: {rr.get('reason')}"
    if str(rr.get("runner") or "").startswith("lane A"):
        return f"{rr.get('reason')}: the stack's port runs on the hand-run harness, not the engine job"
    return None


def _from_pool(p: dict) -> dict:
    world = int(p.get("gpus_per_engine") or p.get("gpus") or 1)
    dpa = int(p.get("dp_attention") or 1)
    return {"world_size": world, "attn_dp": dpa, "attn_tp": 1 if dpa > 1 else int(p.get("tp") or 1),
            "ep": int(p.get("ep") or 1), "cp": int(p.get("cp") or 1)}


def topology(layout: dict | None, preset: dict, gpus: int) -> dict:
    """Resin's topology for the layout saved when the engine phase started, or the registry preset's own when
    the run has no planned layout. Raises NotDeployable when the job can't run it exactly on `gpus` GPUs."""
    layout = layout or {}
    if not layout.get("chosen"):
        topo = {k: int(preset[k]) for k in AXES}
        if topo["world_size"] != gpus:
            raise NotDeployable(f"the preset runs on {topo['world_size']} GPU(s), not the {gpus} leased")
        return {**topo, "copies": 1, "source": "preset", "chosen": None, "label": None}
    pools = list(layout.get("pools") or [])
    reason = why_not(pools)
    if reason:
        raise NotDeployable(f"layout {layout.get('label') or layout['chosen']}: {reason}")
    topo, copies = _from_pool(pools[0]), int(pools[0].get("engines") or 1)
    if topo["world_size"] * copies != gpus:
        raise NotDeployable(f"layout {layout.get('label') or layout['chosen']} spans {topo['world_size'] * copies} "
                            f"GPU(s); the job leased {gpus}")
    return {**topo, "copies": copies, "source": "plan", "chosen": layout["chosen"], "label": layout.get("label")}
