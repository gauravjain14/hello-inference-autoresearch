"""Routed-expert counts per measured regime, in the engine job (stage v2; the placement planner's input,
arc/planner/expert_placement.py): a forward hook on every main-layer MoE gate index-adds the routed expert ids into a
[layers, experts] int64 tensor on the GPU, inside CUDA-graph capture too, so decode replays count. Rows past the step's
valid rows (graph padding) are masked with the dispatch's own device-resident `_valid_rows` scalar: no host sync.
`snapshot(name)` returns what was counted since the last snapshot. The DeepSeek-V4.1 hook of the h200 harness
(infra/h200/arc_observe.py attach_expert_counter), for the product's engine job.

Which rows a rank sees: a decode step's rows are on every rank (one context-parallel replica), so rank 0's counts are
the whole step's; prompt rows split over the ranks (cp_partition rows), so rank 0 counts its own part.
"""
from __future__ import annotations

from typing import Any

COUNTS: Any = None
_LAST: Any = None
INFO: dict = {}
# per layer: [distinct experts summed over visits, visits] (a visit: one gate call with at least one live row), int64
DISTINCT: Any = None
_LAST_DISTINCT: Any = None


def _main_moes(runner: Any) -> list[tuple[int, Any]]:
    try:
        from resin_models_cuda.deepseek_v41.experts import MoE
    except Exception:  # noqa: BLE001 - another model family: nothing to count
        return []
    n_layers = int(getattr(getattr(runner, "args", None), "n_layers", 0) or 0) or 10 ** 6
    found: dict[int, Any] = {}
    for module in runner._model.modules():
        layer = getattr(module, "layer_id", None)
        if layer is None or layer >= n_layers:
            continue
        for sub in module.modules():
            if isinstance(sub, MoE):
                found[int(layer)] = sub
                break
    return sorted(found.items())


def attach(runner: Any) -> dict:
    """Install the counter before graph capture. Returns what was attached; never raises."""
    global COUNTS, INFO, DISTINCT
    try:
        import torch

        moes = _main_moes(runner)
        if not moes:
            INFO = {"attached": False, "why": "no DeepSeek-V4.1 MoE modules in this runner"}
            return INFO
        gate = moes[0][1].gate
        experts = int(gate.weight.shape[0])
        counts = torch.zeros((max(i for i, _ in moes) + 1, experts), dtype=torch.int64, device=gate.weight.device)
        distinct = torch.zeros((counts.shape[0], 2), dtype=torch.int64, device=gate.weight.device)
        broken: list[str] = []

        def make_hook(layer: int, routed: Any):
            def hook(_module, _inputs, output):
                if broken:
                    return None
                try:
                    indices = output[1]
                    rows = indices.shape[0]
                    raw = indices.reshape(-1).long()
                    weight = ((raw >= 0) & (raw < experts)).long()
                    valid = getattr(routed, "_valid_rows", None)
                    if valid is None:
                        valid = getattr(getattr(routed, "dispatch", None), "_valid_rows", None)
                    if isinstance(valid, torch.Tensor) and valid.device == indices.device:
                        live = torch.arange(rows, device=indices.device) < valid
                        k = indices.reshape(rows, -1).shape[1]
                        weight = weight * live[:, None].expand(rows, k).reshape(-1).long()
                    counts[layer].index_add_(0, raw.clamp(0, experts - 1), weight)
                    # distinct experts this visit touched (the roofline's measured count, not uniform routing)
                    seen = torch.zeros(experts, dtype=torch.int64, device=indices.device)
                    seen.index_add_(0, raw.clamp(0, experts - 1), weight)
                    touched = (seen > 0).sum()
                    distinct[layer, 0] += touched
                    distinct[layer, 1] += (touched > 0).long()
                except Exception as error:  # noqa: BLE001 - never break the forward pass; stop counting instead
                    broken.append(f"{type(error).__name__}: {error}")
                return None
            return hook

        for layer, moe in moes:
            moe.gate.register_forward_hook(make_hook(layer, moe.routed))
        COUNTS = counts
        DISTINCT = distinct
        INFO = {"attached": True, "layers": len(moes), "experts": experts, "top_k": int(getattr(gate, "topk", 0) or 0),
                "errors": broken}
        return INFO
    except Exception as ex:  # noqa: BLE001
        INFO = {"attached": False, "why": f"{type(ex).__name__}: {ex}"[:300]}
        return INFO


def snapshot(name: str) -> dict | None:
    """The counts since the previous snapshot, [layers][experts], with a per-layer max/mean summary; None when the
    counter is not attached."""
    global _LAST, _LAST_DISTINCT
    if COUNTS is None:
        return None
    import torch

    if COUNTS.is_cuda:
        torch.cuda.synchronize(COUNTS.device)
    now = COUNTS.detach().to("cpu", copy=True)
    delta = now if _LAST is None else now - _LAST
    _LAST = now
    per_layer = delta.sum(1)
    imb = [float(delta[i].max() / max(float(delta[i].float().mean()), 1e-9)) for i in range(len(delta))
           if int(per_layer[i]) > 0]
    out = {"regime": name, "routes": int(delta.sum()), "counts": delta.tolist(),
           "max_over_mean_by_layer": [round(x, 3) for x in imb],
           "errors": list(INFO.get("errors") or [])}
    if DISTINCT is not None:
        dnow = DISTINCT.detach().to("cpu", copy=True)
        dd = dnow if _LAST_DISTINCT is None else dnow - _LAST_DISTINCT
        _LAST_DISTINCT = dnow
        per = [round(float(dd[i, 0]) / int(dd[i, 1]), 2) if int(dd[i, 1]) else None for i in range(len(dd))]
        live = [x for x in per if x is not None]
        out["distinct_experts_per_visit_by_layer"] = per
        out["distinct_experts_per_visit"] = round(sum(live) / len(live), 2) if live else None
        out["visits_by_layer"] = [int(dd[i, 1]) for i in range(len(dd))]
    return out
