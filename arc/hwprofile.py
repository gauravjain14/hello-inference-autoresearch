"""What the hardware delivers, by source: measured by the bring-up probe (infra/hwprobe.py) and stored in the KB, else
the datasheet (labelled as such), else unknown. Floors (arc/accounting.py) read this and cite where each number came
from (docs/hardware_bringup.md).

    prof = resolve("H200", 4, measured("H200", 4, max_age_days=30))
    prof["hbm_tbs"] -> {"value": 4.21, "source": "measured", "ref": "hw/h200/hbm_tbs", "date": "2026-12-02", ...}
    cite(prof["hbm_tbs"]) -> "4.21 TB/s measured (KB hw/h200/hbm_tbs, 2026-12-02)"

One KB finding per quantity, kind `measurement`, scope {hardware, arch}, the number in structured.hw. Its id is stable
per GPU type (per type and count for the collectives), so the newest measurement replaces the older one.
"""
from __future__ import annotations

import datetime as _dt

from arc import kb
from arc.spec import GPUS

# quantity: (unit, what it is, does it depend on the GPU count)
QUANTITIES = {
    "hbm_tbs": ("TB/s", "HBM bandwidth per GPU, the faster of the read and copy measurements below (the older floors use it)", False),
    "hbm_read_tbs": ("TB/s", "HBM read bandwidth per GPU: torch.sum over one float32 buffer, bytes read / time", False),
    "hbm_copy_tbs": ("TB/s", "HBM copy bandwidth per GPU: Tensor.copy_ between two float32 buffers, bytes read + written / time", False),
    "bf16_tflops": ("TFLOP/s", "dense BF16 GEMM per GPU", False),
    "fp8_tflops": ("TFLOP/s", "dense FP8 GEMM per GPU", False),
    "fp4_tflops": ("TFLOP/s", "dense FP4 GEMM per GPU", False),
    "allreduce_gbs": ("GB/s", "all-reduce bus bandwidth per GPU", True),
    "alltoall_gbs": ("GB/s", "all-to-all bus bandwidth per GPU", True),
    "allgather_gbs": ("GB/s", "all-gather bandwidth per GPU (bytes received from the others / time)", True),
    "launch_host_us": ("us", "host time to launch one small GPU operation, without waiting", False),
    "launch_total_us": ("us", "time per small GPU operation run back to back", False),
    "h2d_gbs": ("GB/s", "pinned host memory to GPU copy", False),
    "allreduce_us": ("us", "one all-reduce of the smallest message measured (4 KB), launched one by one from Python", True),
    "allreduce_graph_us": ("us", "one all-reduce of the smallest message measured (4 KB), 20 of them inside one CUDA graph", True),
    "alltoall_us": ("us", "one all-to-all of the smallest message measured (4 KB), launched one by one from Python", True),
    "alltoall_graph_us": ("us", "one all-to-all of the smallest message measured (4 KB), 20 of them inside one CUDA graph", True),
    "d2h_gbs": ("GB/s", "GPU to pinned host memory copy", False),
}
# what a floor needs; the rest are measured when the probe is newer than it
BASE = ("hbm_tbs", "bf16_tflops", "fp8_tflops", "fp4_tflops", "allreduce_gbs", "alltoall_gbs")
DATASHEET = "datasheet peak, not measured"


def finding_id(gpu: str, count: int, q: str) -> str:
    return f"hw/{gpu.lower()}x{count}/{q}" if QUANTITIES[q][2] else f"hw/{gpu.lower()}/{q}"


def from_probe(p: dict) -> dict[str, dict]:
    """{quantity: {"value", "note"}} from one probe result. A dtype the arch lacks is value None with that note; one
    the torch build can't run is absent (a stack gap says nothing about the hardware)."""
    h = p.get("hbm") or {}
    out: dict[str, dict] = {"hbm_tbs": {"value": h.get("tbs"), "note": h.get("method")}}
    if h.get("read_tbs") is not None:
        out["hbm_read_tbs"] = {"value": h["read_tbs"], "note": f"torch.sum over a {h.get('bytes')}-byte float32 buffer, bytes read / time, best of {h.get('reps')}"}
    if h.get("copy_tbs") is not None:
        out["hbm_copy_tbs"] = {"value": h["copy_tbs"], "note": f"Tensor.copy_ of a {h.get('bytes')}-byte float32 buffer, bytes read + bytes written / time, best of {h.get('reps')}"}
    for d, g in (p.get("gemm") or {}).items():
        if g.get("supported"):
            out[f"{d}_tflops"] = {"value": g["tflops"], "note": g.get("method")}
        elif g.get("why") == "arch":
            out[f"{d}_tflops"] = {"value": None, "note": f"not supported: {g.get('detail')}"}
    c = p.get("collectives")
    if c:
        for q, k in (("allreduce_gbs", "allreduce_gbs"), ("alltoall_gbs", "alltoall_gbs")):
            out[q] = {"value": c.get(k), "note": f"{c.get('method')}; at {c.get('at_bytes')} B messages"}
    c = p.get("collectives") or {}
    if c.get("allgather_gbs") is not None:
        out["allgather_gbs"] = {"value": c["allgather_gbs"], "note": f"{c.get('method')}; at {c.get('at_bytes')} B messages", "table": c.get("by_world")}
        for q in ("allreduce_gbs", "alltoall_gbs"):
            if q in out:
                out[q]["table"] = c.get("by_world")
    small = (c.get("by_size") or [None])[0] if c else None
    if small:
        for op in ("allreduce", "alltoall"):
            e = small.get(op) or {}
            if e.get("us") is not None:
                out[f"{op}_us"] = {"value": e["us"], "note": f"{small['bytes']} B per GPU, best of the reps, torch.distributed called from Python", "table": c.get("by_world")}
            if e.get("graph_us") is not None:
                out[f"{op}_graph_us"] = {"value": e["graph_us"], "note": f"{small['bytes']} B per GPU, 20 calls captured in one CUDA graph, time per call", "table": c.get("by_world")}
    la = p.get("launch") or {}
    for q, k in (("launch_host_us", "host_us"), ("launch_total_us", "total_us")):
        if la.get(k) is not None:
            out[q] = {"value": la[k], "note": f"{la.get('calls')} calls of {la.get('operation')}: {la.get('method')}"}
    co = p.get("copies")
    if co:
        for q, k in (("h2d_gbs", "h2d"), ("d2h_gbs", "d2h")):
            best = max(co[k], key=lambda e: e["gbs"])
            out[q] = {"value": best["gbs"], "note": f"{co['method']}; best at {best['bytes']} B", "table": co[k]}
    if p.get("gemm_shapes"):
        for d in ("bf16", "fp8"):
            if f"{d}_tflops" in out and p["gemm_shapes"].get(d, {}).get("rows"):
                out[f"{d}_tflops"]["table"] = p["gemm_shapes"][d]["rows"]
    return {q: v for q, v in out.items() if q in QUANTITIES}


def findings(p: dict, gpu: str, count: int, arch: str | None, evidence: list[dict], measured_by: str,
             date: str | None = None) -> list[kb.Finding]:
    """KB findings for one probe result (one per quantity measured)."""
    dev = p.get("device") or {}
    date = date or str(p.get("t") or "")[:10] or _dt.date.today().isoformat()
    sheet = datasheet(gpu)
    out = []
    for q, m in from_probe(p).items():
        unit, what, per_count = QUANTITIES[q]
        if m["value"] is None:
            claim = f"{gpu} ({dev.get('name')}, CC {dev.get('cc')}): {what}: {m['note']}."
        else:
            ref = sheet[q]["value"]
            vs = f" ({100 * m['value'] / ref:.0f}% of the {ref:g} {unit} datasheet peak)" if ref and m["value"] else ""
            claim = (f"{gpu}" + (f" x{count}" if per_count else "") + f" ({dev.get('name')}, CC {dev.get('cc')}): "
                     f"{what} measured {m['value']:g} {unit}{vs}.")
        scope = {"hardware": gpu, **({"arch": arch} if arch else {})}
        out.append(kb.Finding(
            id=finding_id(gpu, count, q), kind="measurement", scope=scope, claim=claim, evidence=evidence, date=date,
            confidence="medium", measured_by=measured_by, topics=["hardware"],
            structured={"hw": {"quantity": q, "value": m["value"], "unit": unit, "count": count if per_count else 1,
                               "device": dev.get("name"), "cc": dev.get("cc"), "torch": dev.get("torch"),
                               "method": m["note"], "datasheet": sheet[q]["value"], **({"table": m["table"]} if m.get("table") else {})}}))
    return out


def measured(gpu: str, count: int, max_age_days: int, today: _dt.date | None = None,
             recs: list[kb.Finding] | None = None) -> dict[str, dict]:
    """{quantity: {"value", "ref", "date", "note"}} from the KB's measurements of this GPU type (and count, for the
    collectives) no older than max_age_days."""
    today = today or _dt.date.today()
    recs = recs if recs is not None else kb.load()
    by_id = {f.id: f for f in recs if f.kind == "measurement" and (f.structured or {}).get("hw")}
    out = {}
    for q in QUANTITIES:
        f = by_id.get(finding_id(gpu, count, q))
        if f is None:
            continue
        try:
            age = (today - _dt.date.fromisoformat(f.date)).days
        except ValueError:
            continue
        if age <= max_age_days:
            out[q] = {"value": f.structured["hw"].get("value"), "ref": f.id, "date": f.date,
                      "note": f.structured["hw"].get("method")}
    return out


def complete(m: dict, count: int) -> bool:
    """A measured profile covers every quantity the probe measures for this count (no collectives on one GPU)."""
    need = set(BASE[:4]) | (set(BASE[4:]) if count > 1 else set())
    return need <= set(m)


def datasheet(gpu: str) -> dict[str, dict]:
    """The datasheet numbers the stack carries (arc.spec.GPUS, from the planner catalog and Modal's list), labelled.
    The scale-up link's per-direction bandwidth stands in for both collectives' bus bandwidth, also past one domain:
    a hierarchical all-reduce sends only a 1/domain share over the scale-out NIC, so the scale-up figure keeps the
    floor a lower bound. The probe measures the real one."""
    from arc.planner import hardware
    g = GPUS.get(gpu) or {}
    try:
        fp4 = hardware.get(gpu).tflops.get("fp4")
    except KeyError:
        fp4 = None
    vals = {"hbm_tbs": g.get("hbm_tbs"), "bf16_tflops": g.get("bf16_tflops"), "fp8_tflops": g.get("fp8_tflops"),
            "fp4_tflops": fp4, "hbm_read_tbs": g.get("hbm_tbs"), "hbm_copy_tbs": g.get("hbm_tbs"), "allreduce_gbs": g.get("link_gbs"), "alltoall_gbs": g.get("link_gbs"), "allgather_gbs": g.get("link_gbs"),
            "launch_host_us": None, "launch_total_us": None, "h2d_gbs": None, "d2h_gbs": None,
            "allreduce_us": None, "allreduce_graph_us": None, "alltoall_us": None, "alltoall_graph_us": None}
    return {q: {"value": v, "source": "datasheet" if v else "unknown", "ref": DATASHEET if v else None}
            for q, v in vals.items()}


def resolve(gpu: str, count: int, meas: dict | None) -> dict[str, dict]:
    """Every quantity by source: measured (KB or this run's probe), else datasheet, else unknown (value None)."""
    out = datasheet(gpu)
    for q, m in (meas or {}).items():
        if q in out:
            out[q] = {"value": m.get("value"), "source": "measured", "ref": m.get("ref"), "date": m.get("date"),
                      "note": m.get("note")}
    return out


def cite(e: dict, q: str) -> str:
    """One number with its source, as a floor's basis shows it."""
    unit = QUANTITIES[q][0]
    if e.get("value") is None:
        return (f"{q}: {e.get('note') or 'not supported'} (measured)" if e.get("source") == "measured"
                else f"{q} unknown")
    if e.get("source") == "measured":
        return f"{e['value']:g} {unit} measured (KB {e.get('ref')}, {e.get('date')})"
    return f"{e['value']:g} {unit} {DATASHEET}"
