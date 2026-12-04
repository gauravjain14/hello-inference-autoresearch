"""Measured per-shape kernel configs for Humming MoE GEMMs (opt-in setting ARC_MOE_TUNING_TABLE; default off).

Humming runs each expert GEMM with a tuning list ``[[lower, upper, config], ...]`` that its heuristics compute once
per layer shape (humming.tune.get_heuristics_config). At call time the entry whose range ``lower < m <= upper``
holds the call's ``valid_shape_m`` runs, and the M block of that entry also sets the route padding. The heuristics
are a model of the GPU, not a measurement of it; public H200 reports put their choice well off the best config for
some shapes.

A tuning table holds configs measured on one GPU model with one humming-kernels version (kar/moe_tuning_sweep.py
measures them and records each winner as a KB finding). It is a JSON file:

    {"schema": 1, "device": "NVIDIA H200", "humming": "0.1.19",
     "entries": [{"gemm": "w13", "layer": "<LayerConfig.to_str()>", "batch_invariant": true,
                  "lower": 48, "upper": 96, "config": {...}, "us": 101.2, "heuristic_us": 131.0,
                  "finding": "<KB finding id>"}]}

With the setting on, a layer's heuristic list is replaced over each measured range of a matching entry (same
device, humming version, layer string and batch-invariant mode) by the measured config, and stays as it was
elsewhere. With the setting unset the heuristic list is used unchanged, so the engine runs exactly as before.

Numerics. A config fixes the order of each output's K reduction only through the fields in ``reduction_class``;
configs that agree on them are expected to give identical outputs (M/N tiling and pipeline depth do not change a
single output's accumulation), and the sweep and tests/test_moe_tuning_gpu.py check that bit for bit on the GPU.
Configs that differ in them (stream-K, F16 accumulation, the K slice, or the MMA instruction) may round
differently: the sweep only admits such a config with ``--allow-numerics-change``, and a table entry records which
class it is in.

No humming, resin or CUDA import here: the module is plain Python so its contracts are tested on any machine.
"""

from __future__ import annotations

import functools
import json
import os
import warnings
from dataclasses import dataclass, field
from pathlib import Path

SCHEMA = 1
SETTING = "ARC_MOE_TUNING_TABLE"
TABLES = Path(__file__).resolve().parent / "tuning"  # measured tables shipped with the package, named by the setting
UNBOUNDED = 1 << 30  # Humming closes every tuning list with this upper bound


@dataclass(frozen=True)
class Entry:
    """One measured winner: ``config`` runs for valid_shape_m in (lower, upper] of the GEMM named by ``layer``."""

    gemm: str  # a label for people ("w13", "w2"); matching uses `layer`
    layer: str  # humming LayerConfig.to_str() of the GEMM the config was measured on
    batch_invariant: bool  # measured with Humming's batch-invariant kernels (vLLM's VLLM_BATCH_INVARIANT=1)
    lower: int
    upper: int
    config: dict
    us: float  # measured median of the winner
    heuristic_us: float  # measured median of the heuristic config at the same shape
    finding: str = ""  # the KB finding that records this measurement


@dataclass(frozen=True)
class Table:
    device: str
    humming: str
    entries: tuple[Entry, ...]
    path: str = ""
    sha256: str = ""

    def matching(self, *, layer: str, batch_invariant: bool, device: str, humming: str) -> list[Entry]:
        """The entries that apply to one GEMM on this process's GPU and humming version."""
        if device != self.device or humming != self.humming:
            return []
        return [e for e in self.entries if e.layer == layer and e.batch_invariant == bool(batch_invariant)]


@dataclass
class Applied:
    """What a layer's tuning came from, for kernel_paths and run records."""

    table: str = ""  # path of the table in effect, "" when the setting is off
    sha256: str = ""
    entries: list = field(default_factory=list)  # (gemm, lower, upper, finding) of every entry spliced in


def reduction_class(config: dict) -> tuple:
    """The config fields that decide how one output's K reduction is ordered and rounded. Two configs with the same
    class are expected to produce identical outputs; the GPU tests check it."""
    block_k = config.get("block_shape", (0, 0, 0))[2]
    warp_k = config.get("warp_shape", (0, 0, 0))[2]
    return (
        config.get("mma_type"),
        block_k,
        warp_k,
        bool(config.get("use_stream_k", False)),
        bool(config.get("use_f16_accum", False)),
    )


def splice(tuning: list, measured: list) -> list:
    """Humming's tuning list with each measured ``(lower, upper, config)`` range replacing what the list held there.

    Ranges are ``lower < m <= upper`` like Humming's. The result is sorted, has no gaps or overlaps where the input
    had none, and never changes the list outside the measured ranges. The input list is not modified (Humming caches
    it)."""
    for lower, upper, _ in measured:
        if not 0 <= lower < upper <= UNBOUNDED:
            raise ValueError(f"measured range ({lower}, {upper}] is empty or outside (0, {UNBOUNDED}]")
    ordered = sorted(measured, key=lambda r: r[0])
    for (_, upper, _), (lower, _, _) in zip(ordered, ordered[1:]):
        if lower < upper:
            raise ValueError("measured ranges overlap")
    out = []
    for lower, upper, config in tuning:
        pieces = [(lower, upper)]
        for m_lower, m_upper, _ in ordered:
            kept = []
            for a, b in pieces:
                if m_upper <= a or m_lower >= b:
                    kept.append((a, b))
                    continue
                if a < m_lower:
                    kept.append((a, m_lower))
                if m_upper < b:
                    kept.append((m_upper, b))
            pieces = kept
        out += [[a, b, config] for a, b in pieces]
    out += [[lower, upper, config] for lower, upper, config in ordered]
    return sorted(out, key=lambda e: e[0])


def load(path: str | os.PathLike) -> Table:
    """Read and validate a tuning table. A malformed table raises: the setting was asked for explicitly."""
    import hashlib

    raw = Path(path).read_bytes()
    data = json.loads(raw)
    if data.get("schema") != SCHEMA:
        raise ValueError(f"{path}: tuning table schema {data.get('schema')!r}, expected {SCHEMA}")
    for name in ("device", "humming"):
        if not isinstance(data.get(name), str) or not data[name]:
            raise ValueError(f"{path}: tuning table needs a non-empty {name!r}")
    entries = []
    for i, e in enumerate(data.get("entries", [])):
        try:
            entry = Entry(gemm=str(e["gemm"]), layer=str(e["layer"]), batch_invariant=bool(e["batch_invariant"]),
                          lower=int(e["lower"]), upper=int(e["upper"]), config=dict(e["config"]),
                          us=float(e["us"]), heuristic_us=float(e["heuristic_us"]), finding=str(e.get("finding", "")))
        except (KeyError, TypeError, ValueError) as err:
            raise ValueError(f"{path}: entry {i} is malformed ({err!r})") from err
        if "block_shape" not in entry.config:
            raise ValueError(f"{path}: entry {i} config has no block_shape")
        entries.append(entry)
    table = Table(device=data["device"], humming=data["humming"], entries=tuple(entries), path=str(path),
                  sha256=hashlib.sha256(raw).hexdigest())
    for layer in {(e.layer, e.batch_invariant) for e in entries}:
        group = [(e.lower, e.upper, e.config) for e in entries if (e.layer, e.batch_invariant) == layer]
        splice([[0, UNBOUNDED, {}]], group)  # raises on overlapping or out-of-range entries
    return table


@functools.lru_cache(maxsize=8)
def _load_once(path: str) -> Table:
    return load(path)


def table_from_setting() -> Table | None:
    """The table ARC_MOE_TUNING_TABLE names, or None when the setting is unset or empty (the default). Read once per
    path in a process: every MoE layer asks."""
    path = os.environ.get(SETTING, "").strip()
    if path and not os.path.isabs(path):  # a bare name: a table shipped with the package (resin_models_cuda/tuning/)
        path = str(TABLES / path)
    return _load_once(path) if path else None


def measured_tuning(tuning: list, *, gemm: str, layer: str, batch_invariant: bool, device: str, humming: str,
                    table: Table | None, applied: Applied) -> list:
    """The tuning list one GEMM runs with: Humming's heuristic list, with the table's matching entries spliced in.
    Records what was used in ``applied``. Returns ``tuning`` itself when there is no table."""
    if table is None:
        return tuning
    applied.table, applied.sha256 = table.path, table.sha256
    entries = table.matching(layer=layer, batch_invariant=batch_invariant, device=device, humming=humming)
    if not entries:
        return tuning
    applied.entries += [(gemm, e.lower, e.upper, e.finding) for e in entries]
    return splice(tuning, [(e.lower, e.upper, e.config) for e in entries])


def warn_if_unused(table: Table | None, applied: Applied, *, device: str, humming: str) -> None:
    """A table that is set but applies to nothing is almost always the wrong file: say so (Python shows a repeated
    warning once per call site)."""
    if table is not None and not applied.entries:
        warnings.warn(
            f"{SETTING}={table.path} has no entry for this GEMM on {device!r} with humming {humming} "
            f"(table: {table.device!r}, humming {table.humming}); Humming's heuristic tuning is used",
            RuntimeWarning,
            stacklevel=3,
        )
