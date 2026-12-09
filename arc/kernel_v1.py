"""The kernel loop's first ranking from stage v1's records (docs/v2_deepseek.md): the profile phase's scenarios (D*.json),
each GPU kernel's time per step from the phase's own rank-0 recording, and the v0.5 limit each kernel's group was held to.

    res = kernel_v1.engine_result(folder, cache)     # what arc/kernel_loop.py build_profile reads, from v1's files

The profile phase writes one record per scenario: {scenario: {id, kind, batch, prompt_tokens}, windows: [{step_ms,
recorded: {ranks: [{rank, file, sha256, steps, ms_per_step}]}}], limits: [{rows: [{limit_row, groups, measured_ms,
limit_ms, basis}]}]}. A recording is {names, kernels: [[start_ns, duration_ns, name_index, stream]], host_calls}. The
recordings stay on the results volume; the first use copies rank 0's into the run (`cache`) and checks its sha256.

A kernel is put in its group by the profile phase's own patterns (the record's `groups` file), and gets as its floor its
share of its group's v0.5 limit row, by time: the bound of a row is only known for the row, so until the tracer gives each
op its shapes, a kernel is held to the same fraction of the bound as the time it takes. That orders the gaps exactly as v1
ranked them. The tracer's floors (bytes over the probed rate) replace these as soon as an op is traced.
"""
from __future__ import annotations

import gzip
import hashlib
import json
import re
import statistics
import subprocess
from pathlib import Path

from arc import env as arc_env

VOLUME = "arc-results"  # where the profile phase's recordings are (infra/launcher/resin_app.py RESULTS)
MODAL = arc_env.modal_bin()


class V1Error(ValueError):
    pass


def scenarios(folder: Path) -> list[dict]:
    """The decode (D*.json) and prompt-reading (P*.json) scenarios of a profile phase folder, in their id order."""
    out = []
    for f in sorted(Path(folder).glob("[DP]*.json")):
        d = json.loads(f.read_text())
        sc = d.get("scenario") or {}
        if sc.get("kind") not in ("decode", "prefill") or not d.get("windows"):
            continue
        out.append({**d, "path": str(f)})
    if not out:
        raise V1Error(f"{folder}: no decode or prefill scenario records (D*.json, P*.json)")
    return out


def regime_of(sc: dict, w: dict) -> dict:
    """A window as the loop's step regime: decode by its users and context; a prompt-reading step by its chunk and the
    depth it reads at (step_index chunks already read)."""
    if sc["kind"] == "decode":
        return {"batch": int(sc["batch"]), "context_tokens": int(sc["prompt_tokens"])}
    chunk = int(sc.get("chunk") or 0)
    depth = chunk * int(w.get("step_index") or 0)
    return {"prefill": True, "tokens": chunk, "depth": depth,
            "name": f"prefill {chunk} tok" + (f" @{depth // 1000}k" if depth >= 1000 else "")}


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def recording(rank: dict, cache: Path, fetch=None) -> dict:
    """Rank 0's own recording, from the run's copy or the results volume, checked against the record's sha256."""
    remote = str(rank["file"])
    local = Path(cache) / remote.lstrip("/").replace("/", "__")
    if not local.is_file():
        local.parent.mkdir(parents=True, exist_ok=True)
        (fetch or _fetch)(remote, local)
    if rank.get("sha256") and _sha(local) != rank["sha256"]:
        raise V1Error(f"{local.name}: sha256 {_sha(local)[:12]} is not the record's {rank['sha256'][:12]}")
    opener = gzip.open if local.suffix == ".gz" else open
    with opener(local, "rt") as fh:
        return json.load(fh)


def _fetch(remote: str, local: Path) -> None:
    """One file from the results volume (no GPU): `modal volume get`."""
    path = remote.split("/results/", 1)[-1] if remote.startswith("/results/") else remote.lstrip("/")
    tmp = local.parent / f".{local.name}.part"
    tmp.mkdir(parents=True, exist_ok=True)
    p = subprocess.run([MODAL, "volume", "get", VOLUME, path, str(tmp)], capture_output=True, text=True, timeout=600)
    got = tmp / Path(path).name
    if p.returncode != 0 or not got.is_file():
        raise V1Error(f"could not read {path} from the {VOLUME} volume: {(p.stderr or p.stdout)[-300:]}")
    got.rename(local)
    tmp.rmdir()


def kernel_rows(rec: dict, steps: float) -> list[dict]:
    """Each GPU kernel's time and calls per step, as the engine job's kernel table has them (every kernel, no 'other')."""
    if steps <= 0:
        raise V1Error("a recording with no steps")
    by: dict[str, list[float]] = {}
    for _, dur, i, *_ in rec["kernels"]:
        if dur < 0:
            continue
        s = by.setdefault(rec["names"][i], [0.0, 0])
        s[0] += dur / 1e3
        s[1] += 1
    return sorted(({"name": n[:200], "us_per_step": round(v[0] / steps, 3), "calls": round(v[1] / steps, 3)}
                   for n, v in by.items()), key=lambda r: -r["us_per_step"])


def group_of(name: str, groups: list[dict]) -> str | None:
    for g in groups:
        if re.search(g["pattern"], name):
            return g["name"]
    return None


FAMILIES = ((r"dense multipl|other matmul", "gemm"), (r"moe experts", "moe"), (r"attention|indexer|long-history", "attention"),
            (r"messages between gpus", "collective"), (r"sampling", "sampling"))  # a v1 group's kernel family


def family(group: str | None, limit_row: str | None) -> str | None:
    """The kernel loop's family of a kernel in a v1 group; a group with no bound of its own (v0.5 counts its work as zero:
    hyper-connections, routing, glue) is work to fuse away, not a kernel to speed up: `elementwise`."""
    for rx, fam in FAMILIES:
        if group and re.search(rx, group, re.I):
            return fam
    return "elementwise" if limit_row == "none" else None


def bound_shares(rows: list[dict], limits: list[dict], groups: list[dict]) -> dict[str, dict]:
    """{kernel: {group, limit_row, floor_us, basis}}: each kernel's share of its group's v0.5 limit row, by time."""
    by_row = {}
    for lim in limits:
        for row in lim.get("rows") or []:
            for g in row.get("groups") or []:
                by_row[g] = row
    named = [(r, group_of(r["name"], groups)) for r in rows]
    row_us: dict[str, float] = {}
    for r, g in named:
        lr = by_row.get(g)
        if lr:
            row_us[lr["limit_row"]] = row_us.get(lr["limit_row"], 0.0) + r["us_per_step"]
    out = {}
    for r, g in named:
        lr = by_row.get(g)
        if not lr or lr.get("limit_ms") is None or not row_us.get(lr["limit_row"]):
            kind = next((x.get("limit") for x in groups if x["name"] == g), None)  # the group's kind of work
            out[r["name"]] = {"group": g, "limit_row": None, "floor_us": 0.0, "basis": "no v0.5 limit for its group in "
                              "this scenario", "family": family(g, kind)}
            continue
        share = r["us_per_step"] / row_us[lr["limit_row"]]
        out[r["name"]] = {"group": g, "limit_row": lr["limit_row"], "floor_us": round(1e3 * lr["limit_ms"] * share, 4),
                          "basis": f"{100 * share:.1f}% (its share of the row's time) of v0.5's {lr['limit_row']} limit "
                                   f"{lr['limit_ms']} ms ({str(lr.get('basis'))[:160]})", "family": family(g, lr["limit_row"])}
    return out


def engine_result(folder: str | Path, cache: str | Path, groups_file: str | Path | None = None, fetch=None) -> dict:
    """The v1 records as an engine measurement for build_profile: one decode regime per scenario, with every kernel's
    time per step from rank 0's recording, and `v1` (per regime: each kernel's group and v0.5 floor share, the record)."""
    folder = Path(folder)
    gf = Path(groups_file) if groups_file else _groups_file(folder)
    groups = json.loads(gf.read_text())["groups"] if gf else []
    regimes, prefills, v1 = [], [], {}
    for d in scenarios(folder):
        sc = d["scenario"]
        for w in d["windows"] if sc["kind"] == "prefill" else d["windows"][:1]:
            rank = next((r for r in (w.get("recorded") or {}).get("ranks") or [] if r.get("rank") == 0), None)
            if rank is None:
                raise V1Error(f"{d['path']}: no rank-0 recording")
            rec = recording(rank, Path(cache), fetch)
            rows = kernel_rows(rec, float(rank.get("steps") or w.get("steps") or 0))
            wall = statistics.median(w["step_ms"])
            busy = float(rank.get("busy_ms") or sum(r["us_per_step"] for r in rows) / 1e3)
            reg = regime_of(sc, w)
            r = {**reg, "wall_ms": round(wall, 4), "gpu_busy_ms": round(busy, 4), "host_gap_ms": round(max(0.0, wall - busy), 4),
                 "kernels": rows, "steps_timed": len(w["step_ms"]), "scenario": sc["id"]}
            (prefills if reg.get("prefill") else regimes).append(r)
            name = reg["name"] if reg.get("prefill") else _regime(r)
            lims = [x for x in d.get("limits") or [] if x.get("k") in (None, w.get("k"))] or d.get("limits") or []
            v1[name] = {"scenario": sc["id"], "record": d["path"], "recording": rank["file"], "sha256": rank.get("sha256"),
                        "bounds": bound_shares(rows, lims, groups),
                        "limits": [{k: x.get(k) for k in ("limit_row", "measured_ms", "limit_ms", "lost_ms", "basis")}
                                   for lim in lims for x in lim.get("rows") or []]}
    return {"step": {"regimes": regimes, "prefill": {}, "prefills": prefills,
                     "method": "stage v1's profile phase records (rank 0's recording, CUPTI kernels inside graph replays)"},
            "v1": v1, "v1_folder": str(folder), "groups_file": str(gf) if gf else None}


def _regime(r: dict) -> str:
    from arc.kernel_loop import regime_name
    return regime_name(r)


def _groups_file(folder: Path) -> Path | None:
    """The group patterns the records were made with: the profile phase's arc/profile_groups.json of the tree that holds
    the records (a group file next to the records wins)."""
    for d in [folder, *folder.parents]:
        for f in (d / "profile_groups.json", d / "arc" / "profile_groups.json"):
            if f.is_file():
                return f
    return None
