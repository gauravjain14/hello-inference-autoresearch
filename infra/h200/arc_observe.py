"""Rank-side inference-observe hooks for non-scored DeepSeek-V4.1 runs (lane A).

* lane D's Resin step tap (io_taps.resin_tap.ResinTap), one instance per rank ("rank<i>"), attached to the runner
  before CUDA-graph capture and before the Engine / DistributedWorker binds `forward`;
* a DeepSeek expert counter: a forward hook on every main-layer MoE gate (40 layers x 384 experts) that index_adds
  the routed expert ids into a [layers, experts] int64 tensor on the GPU. The hook runs inside graph capture too, so
  decode replays count. Padded graph rows are masked with the dispatch's own `_valid_rows` device scalar. The tap
  reads the tensor every 2 s (moe.tick); `snapshot()` also saves cumulative counts per phase for time accounting.

Enabled by ARC_IO_TAP=1 (and ARC_IO_MOE=1 for the expert counter); scored AgentX points never set these.
"""
from __future__ import annotations

import json
import os
import time
from typing import Any

TAP: Any = None
COUNTS: Any = None
_LAST: Any = None


def enabled() -> bool:
    return os.environ.get("ARC_IO_TAP") == "1"


def _main_moes(runner: Any) -> list[tuple[int, Any]]:
    from resin_models_cuda.deepseek_v41.experts import MoE

    n_layers = int(getattr(getattr(runner, "args", None), "n_layers", 0) or 40)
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


def attach_expert_counter(runner: Any) -> dict:
    import torch

    global COUNTS
    moes = _main_moes(runner)
    if not moes:
        return {"moe": "no MoE modules found"}
    gate = moes[0][1].gate
    experts = int(gate.weight.shape[0])
    device = gate.weight.device
    counts = torch.zeros((max(i for i, _ in moes) + 1, experts), dtype=torch.int64, device=device)

    broken: list[str] = []

    def make_hook(layer: int, routed: Any):
        def hook(_module, _inputs, output):
            if broken:
                return None
            try:
                count(layer, routed, output)
            except Exception as error:  # noqa: BLE001 - never break the forward pass; stop counting instead
                broken.append(f"{type(error).__name__}: {error}")
            return None

        return hook

    def count(layer: int, routed: Any, output: Any) -> None:
        indices = output[1]
        rows = indices.shape[0]
        raw = indices.reshape(-1).long()
        inside = (raw >= 0) & (raw < experts)
        weight = inside.long()
        valid = getattr(routed, "_valid_rows", None)
        if valid is None:
            valid = getattr(getattr(routed, "dispatch", None), "_valid_rows", None)
        # Capture-safe only: no host syncs (repeat_interleave without output_size syncs; a CPU valid count would
        # need a host-to-device copy), so mask padding only with a device-resident valid-row count.
        if isinstance(valid, torch.Tensor) and valid.device == indices.device:
            live = torch.arange(rows, device=indices.device) < valid
            k = indices.reshape(rows, -1).shape[1]
            weight = weight * live[:, None].expand(rows, k).reshape(-1).long()
        counts[layer].index_add_(0, raw.clamp(0, experts - 1), weight)

    for layer, moe in moes:
        moe.gate.register_forward_hook(make_hook(layer, moe.routed))
    COUNTS = counts
    routed = moes[0][1].routed
    masked = hasattr(routed, "_valid_rows") or hasattr(getattr(routed, "dispatch", None), "_valid_rows")
    return {"layers": len(moes), "experts": experts, "top_k": int(gate.topk), "padding_masked": masked,
            "errors": broken}


def attach(runner: Any, rank: int, metrics_url: str | None, config: dict) -> dict:
    """Attach the step tap (and the expert counter); returns what was attached. Never raises."""
    global TAP
    info: dict = {}
    try:
        os.environ["IO_TAP_INSTANCE"] = f"rank{rank}"
        from io_taps.resin_tap import ResinTap

        tap = ResinTap(metrics_url=metrics_url, instance=f"rank{rank}")
        tap.attach(runner, moe=False)  # gpt-oss counting does not apply; ours is below
        if os.environ.get("ARC_IO_MOE") == "1":
            info["moe"] = attach_expert_counter(runner)
            if COUNTS is not None:
                tap.moe_counts = COUNTS
                tap.moe_top_k = info["moe"].get("top_k")
                tap.coverage["moe"] = True
                tap.notes["moe"] = (f"DeepSeek-V4.1 main layers: routed expert ids of this rank's tokens, counted on "
                                    f"the GPU by a gate forward hook ({info['moe']['layers']} layers x "
                                    f"{info['moe']['experts']} experts, top-{info['moe']['top_k']}), graph padding "
                                    f"masked; DSpark draft layers not counted")
        tap.hello(model="deepseek-ai/DeepSeek-V4.1-Flash", runner=runner, config=config)
        TAP = tap  # its thread starts in start(), after CUDA-graph capture (see start())
        info["tap"] = True
    except Exception as error:  # noqa: BLE001 - observability must never fail the run
        info["tap_error"] = f"{type(error).__name__}: {error}"
    return info


class StepLog:
    """Every BatchPlan this rank's runner executes, one JSON line at dispatch: wall time, phase, sequence ids, query
    rows per sequence, and (prefill) context and prefill-end lengths. The sequence ids join to the engine request ids in
    RESIN_REQUEST_LOG. Used to measure how prefill chunks interleave with decode steps."""

    def __init__(self, path: str):
        import threading

        self.handle = open(path, "a", buffering=1 << 20)
        self.handle.write(json.dumps({"header": True, "pid": os.getpid(), "t": time.time()}) + "\n")
        self.lock = threading.Lock()
        self.count = 0

    def record(self, plan) -> None:
        try:
            ptr = plan.token_indptr.tolist()
            rec = {"t": time.time(), "phase": str(plan.phase).split(".")[-1], "ids": plan.sequence_ids.tolist(),
                   "q": [b - a for a, b in zip(ptr, ptr[1:])]}
            if "efill" in rec["phase"] or "EFILL" in rec["phase"]:
                rec["ctx"] = plan.context_lengths.tolist()
                rec["end"] = plan.prefill_lengths.tolist()
            with self.lock:
                self.handle.write(json.dumps(rec, separators=(",", ":")) + "\n")
                self.count += 1
                if self.count % 2000 == 0:
                    self.handle.flush()
        except Exception:  # noqa: BLE001 - never break a step
            pass

    def flush(self) -> None:
        with self.lock:
            self.handle.flush()


STEPS: StepLog | None = None


def attach_step_log(runner: Any, out_dir: str, rank: int) -> str:
    global STEPS
    STEPS = StepLog(f"{out_dir}/steps_rank{rank}.jsonl")
    for name in ("forward", "enqueue"):
        inner = getattr(runner, name, None)
        if not callable(inner):
            continue

        def wrapped(plan, *args, _inner=inner, **kwargs):
            STEPS.record(plan)
            return _inner(plan, *args, **kwargs)

        setattr(runner, name, wrapped)
    return STEPS.handle.name


def start(out_dir: str, rank: int) -> None:
    """Start the observer threads. Call only after CUDA-graph capture: torch captures in "global" error mode, so a
    device copy from another thread (the tap's 2 s expert tick, the 60 s dump) during capture invalidates it."""
    if TAP is not None:
        TAP.start()
    start_periodic_dump(out_dir, rank)


def start_periodic_dump(out_dir: str, rank: int, every_s: float = 60.0) -> None:
    """Serving runs never return to the harness: flush the step log and save cumulative expert counts every minute."""
    import threading

    def loop():
        import numpy as np
        import torch

        stream = None
        while True:
            time.sleep(every_s)
            try:
                if STEPS is not None:
                    STEPS.flush()
                if COUNTS is not None:
                    stream = stream or torch.cuda.Stream(COUNTS.device)
                    with torch.cuda.stream(stream):
                        host = COUNTS.to("cpu", non_blocking=True)
                        event = torch.cuda.Event()
                        event.record()
                    while not event.query():
                        time.sleep(0.01)
                    np.save(f"{out_dir}/expert_counts_rank{rank}_cumulative.npy", host.numpy())
            except Exception:  # noqa: BLE001
                pass

    threading.Thread(target=loop, name="arc-observe-dump", daemon=True).start()


def snapshot(out_dir: str, rank: int, phase: str) -> dict | None:
    """Save the expert counts accumulated since the previous snapshot (per layer x expert) for this rank."""
    global _LAST
    if COUNTS is None:
        return None
    import numpy as np
    import torch

    torch.cuda.synchronize(COUNTS.device)
    now = COUNTS.cpu().numpy()
    delta = now if _LAST is None else now - _LAST
    _LAST = now
    path = f"{out_dir}/expert_counts_rank{rank}_{phase}.npy"
    np.save(path, delta)
    per_layer = delta.sum(1)
    imb = [float(delta[i].max() / max(delta[i].mean(), 1e-9)) for i in range(len(delta)) if per_layer[i] > 0]
    summary = {"phase": phase, "tokens_x_topk": int(delta.sum()), "path": path,
               "max_over_mean_by_layer_max": round(max(imb), 2) if imb else None,
               "max_over_mean_by_layer_mean": round(sum(imb) / len(imb), 2) if imb else None}
    with open(f"{out_dir}/expert_counts_rank{rank}.jsonl", "a") as handle:
        handle.write(json.dumps(summary) + "\n")
    return summary
