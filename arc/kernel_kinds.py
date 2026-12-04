"""Each kernel's kind of work from what it measurably does, not from its name (the lead, 2026-12-03: names are labels
only). Pure code: no GPU, no model name.

Inputs, all measured by the profile job:
  kernels.json   ncu, by kernel name, summed over the window's launches: duration_ns, dram_read_bytes, dram_write_bytes,
                 tensor_inst_gmma / tensor_inst_hmma (tensor-pipe instructions; one pass), optional tensor_ops_* and
                 ffma_inst (three passes), nvlink_*_bytes, launches, grid, block
  sites          optional (the job's graphs-off window): per kernel name, the engine function(s) that launch it
  names_ms       optional: the recorder's ms per step by kernel name (graphed windows), joined by name

The kinds:
  communication   bytes over NVLink
  tensor          tensor-pipe instructions: matrix multiplies and attention
  operand prep    no tensor work, launched from a site that also launches tensor work (the lead's rule: a kernel that
                  only prepares another kernel's operands belongs to that kernel's site)
  streaming       no tensor work, at least STREAM_BYTES of DRAM traffic per launch: reads or writes weights, cache,
                  activations
  glue            the rest: small launches with little traffic

Each kernel's own memory floor is its measured DRAM bytes at the GPU's measured read bandwidth: the least time its own
traffic needs. Its efficiency is that floor over its measured time. (The compute side needs FLOPs, which only the
three-pass set gives; without them the floor is the memory side only, and the record says so.)"""
from __future__ import annotations

STREAM_BYTES = 1 << 20  # 1 MiB per launch: below it a kernel's traffic is a launch's worth of activations, not weights or cache


def kind_of(k: dict, site_kinds: dict[str, str] | None = None, sites: list[str] | None = None) -> str:
    if (k.get("nvlink_rx_bytes") or 0) + (k.get("nvlink_tx_bytes") or 0) > 0:
        return "communication"
    if (k.get("tensor_inst_gmma") or 0) + (k.get("tensor_inst_hmma") or 0) + (k.get("tensor_ops_bf16") or 0) \
            + (k.get("tensor_ops_fp8") or 0) > 0:
        return "tensor"
    if site_kinds and sites and any(site_kinds.get(s) == "tensor" for s in sites):
        return "operand prep"
    launches = max(1, int(k.get("launches") or 1))
    traffic = (k.get("dram_read_bytes") or 0) + (k.get("dram_write_bytes") or 0)
    return "streaming" if traffic / launches >= STREAM_BYTES else "glue"


def classify(kernels: list[dict], hbm_bytes_per_s: float, sites: dict[str, list[str]] | None = None,
             names_ms: dict[str, float] | None = None, steps: float | None = None) -> dict:
    """Every measured kernel with its kind, its own memory floor and efficiency; the recorder's per-step time by kind
    (names_ms joined by name; names ncu did not see stay 'not measured by ncu'). `steps`: the ncu window's steps, to
    put ncu's sums per step."""
    sites = sites or {}
    first = {k["name"]: kind_of(k) for k in kernels}
    site_kinds: dict[str, str] = {}
    for name, ss in sites.items():
        if first.get(name) == "tensor":
            for s in ss:
                site_kinds[s] = "tensor"
    rows = []
    for k in kernels:
        kind = kind_of(k, site_kinds, sites.get(k["name"]))
        dur = float(k.get("duration_ns") or 0)
        traffic = float(k.get("dram_read_bytes") or 0) + float(k.get("dram_write_bytes") or 0)
        floor_ns = traffic / hbm_bytes_per_s * 1e9 if hbm_bytes_per_s else None
        per = (lambda v: v / steps) if steps else (lambda v: v)  # noqa: E731
        rows.append({"name": k["name"], "kind": kind, "launches": k.get("launches"),
                     "ms_per_step": round(per(dur) / 1e6, 4), "dram_bytes_per_step": round(per(traffic)),
                     "memory_floor_ms_per_step": None if floor_ns is None else round(per(floor_ns) / 1e6, 4),
                     "efficiency": None if not (floor_ns and dur) else round(floor_ns / dur, 3),
                     "achieved_tbs": None if not dur else round(traffic / dur / 1e3, 3),
                     "tensor_inst": (k.get("tensor_inst_gmma") or 0) + (k.get("tensor_inst_hmma") or 0),
                     "sites": sites.get(k["name"]), "grid": k.get("grid"), "block": k.get("block")})
    by_kind: dict[str, dict] = {}
    for r in rows:
        b = by_kind.setdefault(r["kind"], {"ms_per_step": 0.0, "memory_floor_ms_per_step": 0.0, "kernels": 0})
        b["ms_per_step"] += r["ms_per_step"]
        b["memory_floor_ms_per_step"] += r["memory_floor_ms_per_step"] or 0.0
        b["kernels"] += 1
    joined = None
    if names_ms is not None:
        kinds = {r["name"]: r["kind"] for r in rows}
        joined = {}
        for name, ms in names_ms.items():
            key = kinds.get(name, "not measured by ncu")
            joined[key] = round(joined.get(key, 0.0) + ms, 4)
    return {"kernels": sorted(rows, key=lambda r: -r["ms_per_step"]),
            "by_kind": {k: {kk: (round(vv, 4) if isinstance(vv, float) else vv) for kk, vv in v.items()} for k, v in by_kind.items()},
            "recorder_ms_by_kind": joined, "stream_bytes_per_launch": STREAM_BYTES,
            "floor": "memory side only: measured DRAM bytes at the measured read bandwidth (FLOPs need the three-pass set)"}


def classify_record(kernels_file: str, record_file: str, hbm_tbs: float, sites_file: str | None = None) -> dict:
    """A saved ncu kernels.json beside a saved scenario record (any model: DeepSeek's, Inkling's), joined by kernel name.
    The record's per-name times are its windows' `names_ms_per_step` (a record made before they existed is resplit first:
    `python -m arc.profile_phase resplit <folder> <raw recordings>`)."""
    import json
    from pathlib import Path

    k = json.loads(Path(kernels_file).read_text())
    rec = json.loads(Path(record_file).read_text())
    names = None
    for w in rec.get("windows") or []:
        for r in ((w or {}).get("recorded") or {}).get("ranks") or []:
            if r.get("names_ms_per_step") and str(r.get("rank")) in ("0", "None"):
                names = {n: (v.get("ms") if isinstance(v, dict) else v) or 0.0 for n, v in r["names_ms_per_step"].items()}
                break
        if names:
            break
    sites = None
    src = json.loads(Path(sites_file).read_text()) if sites_file else rec
    for r in ((src.get("sites") or {}).get("ranks") or []) if isinstance(src.get("sites"), dict) else (src.get("sites") or []):
        sites = sites or {}
        for kk in r.get("kernels") or []:
            sites.setdefault(kk["name"], sorted({s["site"] for s in kk.get("sites") or []}))
    steps = next((float(x) for x in k.get("window_steps") or [] if x), None)
    out = classify(k.get("kernels") or [], hbm_tbs * 1e12, sites=sites, names_ms=names, steps=steps)
    return {"kernels_file": kernels_file, "record_file": record_file, "hbm_read_tbs": hbm_tbs,
            "names_from_record": names is not None, **out}


if __name__ == "__main__":  # python -m arc.kernel_kinds <kernels.json> <record.json> <HBM read TB/s> [sites record]
    import json
    import sys
    if len(sys.argv) not in (4, 5):
        raise SystemExit("usage: python -m arc.kernel_kinds <kernels.json> <record.json> <HBM read TB/s> [record with sites]")
    d = classify_record(sys.argv[1], sys.argv[2], float(sys.argv[3]), sys.argv[4] if len(sys.argv) == 5 else None)
    print(json.dumps({k: v for k, v in d.items() if k != "kernels"}, indent=1))


_INT_SUFFIX = __import__("re").compile(r"\b(\d+)(?:u|ul|ull|l|ll)\b")


def canonical(name: str) -> str:
    """One spelling for a kernel name from any tool, its join key. The recorder (kineto) and ncu's demangler differ in:
    template integers (0u / 0) and booleans (false / 0); spaces and a leading 'void '; namespaces (kineto
    `at::native::reduce_kernel`, `(anonymous namespace)::`; ncu `at::reduce_kernel`, `<unnamed>::`, and sometimes none);
    lambdas (`{lambda()#2}` / `[lambda()(instance2)]`); and the parameter list (kineto spells the types, ncu `(int,T2,T3)`).
    So the key drops every namespace qualifier and the trailing parameter list (Inkling v1 run 3: 2.3-16% of each
    window's kernel time stayed unmeasured on these spellings and on unmeasured tiles; spellings alone kept every prompt
    step's ranking invalid)."""
    import re
    s = name.strip()
    s = s[5:] if s.startswith("void ") else s
    s = _INT_SUFFIX.sub(r"\1", s).replace("true", "1").replace("false", "0")
    s = "".join(s.split())
    s = re.sub(r"\{lambda\(([^(){}]*)\)#(\d+)\}", r"[lambda(\1)(instance\2)]", s)
    s = s.replace("(anonymousnamespace)::", "").replace("<unnamed>::", "")
    s = re.sub(r"\b[A-Za-z_]\w*::", "", s)  # every qualifier (both tools keep or drop different ones)
    if s.endswith(")"):  # the trailing parameter list, matched from its closing parenthesis
        depth = 0
        for i in range(len(s) - 1, -1, -1):
            depth += {")": 1, "(": -1}.get(s[i], 0)
            if depth == 0:
                if i > 0 and (s[i - 1] == ">" or s[i - 1].isalnum() or s[i - 1] == "_"):
                    s = s[:i]
                break
    return s


def function_of(name: str) -> str:
    """The kernel's function: its canonical name up to its template arguments or parameters."""
    c = canonical(name)
    cut = min([i for i in (c.find("<"), c.find("(")) if i >= 0] or [len(c)])
    return c[:cut]


def kinds_by_name(measured: dict[str, str]) -> "callable":
    """A lookup: a recorded kernel name -> (kind, how), from ncu's measured kinds. Exact (canonical) name first; else the
    kind every measured instantiation of the same function shares (a 32-user step runs other tiles than ncu's 1-user window);
    else None."""
    exact = {canonical(n): k for n, k in measured.items()}
    fam: dict[str, set] = {}
    for n, k in measured.items():
        fam.setdefault(function_of(n), set()).add(k)

    def look(name: str):
        k = exact.get(canonical(name))
        if k:
            return k, "measured"
        ks = fam.get(function_of(name))
        if ks and len(ks) == 1:
            return next(iter(ks)), "same function, another instantiation"
        return None, None
    return look
