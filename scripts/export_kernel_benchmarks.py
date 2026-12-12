#!/usr/bin/env python3
"""Build app/src/data/kernelBenchmarks.json for the public Benchmarks page.

Reads the 16 saved full-mode H200 results (8 tasks x {Neon, GPT-6.3 Astra}) and the
task definitions of the H200 suite. Latencies, checks and reference timings are copied
from the result files unchanged. Speed of light (floor_ms) is recomputed at full
precision from each task's opmodel.py with the evaluator's H200 constants, so both
solutions share one floor per shape (Astra's saved QSA result used an older model
that left out FP32 work; every other task's floors already match).

Usage:
  python3 -I scripts/export_kernel_benchmarks.py \
      [--suite  ~/Work/Compilers/inference-and-kernels-bench/h200] \
      [--neon-runs ~/Work/Compilers/benchmarks/_runs/20261211-2008]
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
from pathlib import Path

HOME = Path.home()
APP_DATA = Path(__file__).resolve().parent.parent / "app" / "src" / "data" / "kernelBenchmarks.json"

# Evaluator constants (benchmarks/eval_h200.py).
H200 = {"hbm_tbs": 4.36, "bf16_tflops": 777.7, "fp8_tflops": 1417.0, "fp32_tflops": 67.0}


def kfmt(n: int) -> str:
    """64 -> '64', 16384 -> '16K', 102400 -> '100K', 34813 -> '34,813'."""
    if n >= 1024 and n % 1024 == 0:
        return f"{n // 1024}K"
    return f"{n:,}"


def label_qsa(a):
    return f"{a['n_queries']:,} new tokens · {kfmt(a['context'])} cached"


def label_prefill_moe(a):
    return f"{a['tokens']:,} tokens · {a['routing']} routing"


def label_decode_moe(name, a):
    parts = name.split("_")
    batch = int(parts[1][1:])
    if parts[0] == "verify":
        k = int(parts[2][1:])
        return f"Verify · batch {batch} · {k} draft tokens"
    return f"Decode · batch {batch}"


def label_gdn(a):
    return f"Decode · batch {a['rows']}"


def label_mla_prefill(a):
    s = f"{a['q']:,}-token chunk · {kfmt(a['ctx'])} context"
    return s + (" · C2 layer" if a.get("ratio", 1) == 2 else "")


def label_indexer(a):
    mode = {"source": "C1 candidate source", "ced": "CED candidate consumer"}.get(a.get("mode"), "dense C2 layer")
    return f"{a['next_n']:,} tokens · {kfmt(a['ctx'])} context · {mode}"


def label_mla_decode(a):
    kind = "Verify" if a["q"] > 1 else "Decode"
    s = f"{kind} · batch {a['batch']} · {kfmt(a['ctx'])} context"
    return s + (" · C2 layer" if a.get("ratio", 1) == 2 else "")


def label_mxfp4(name, a):
    layout = "EP4" if name.startswith("decode") else "ETP4"
    return f"{a['tokens']:,} tokens · {layout}"


TASKS = [
    dict(id="qwen4/prefill_qsa_attention", model="qwen4", phase="prefill", n=1,
         title="Sparse attention",
         blurb="Block-sparse attention for prompt processing: each new token attends to its top 512 blocks of earlier tokens.",
         label=lambda name, a: label_qsa(a)),
    dict(id="qwen4/prefill_fp8_moe", model="qwen4", phase="prefill", n=2,
         title="FP8 mixture of experts",
         blurb="The expert layer for prompt processing: 256 FP8 experts, 8 chosen per token, plus a shared expert.",
         label=lambda name, a: label_prefill_moe(a)),
    dict(id="qwen4/decode_fp8_moe", model="qwen4", phase="decode", n=3,
         title="FP8 mixture of experts",
         blurb="The same expert layer while generating: only 1 to 64 rows per step, so it is bound by memory bandwidth.",
         label=lambda name, a: label_decode_moe(name, a)),
    dict(id="qwen4/decode_gdn_recurrent", model="qwen4", phase="decode", n=4,
         title="Gated DeltaNet layer",
         blurb="The linear-attention layer while generating: updates a 32×128×128 FP32 state per sequence each step.",
         label=lambda name, a: label_gdn(a)),
    dict(id="deepseek/prefill_sparse_mla", model="deepseek", phase="prefill", n=1,
         title="Sparse MLA attention",
         blurb="Multi-head latent attention for prompt processing, read straight from FP8 and FP4 compressed KV pages.",
         label=lambda name, a: label_mla_prefill(a)),
    dict(id="deepseek/prefill_fp4_indexer", model="deepseek", phase="prefill", n=2,
         title="FP4 lightning indexer",
         blurb="Scores every earlier token in FP4 and keeps the top-k for sparse attention, at 64K to 128K context.",
         label=lambda name, a: label_indexer(a)),
    dict(id="deepseek/decode_sparse_mla", model="deepseek", phase="decode", n=3,
         title="Sparse MLA attention",
         blurb="Latent attention while generating and verifying draft tokens, at 32K to 100K context.",
         label=lambda name, a: label_mla_decode(a)),
    dict(id="deepseek/decode_mxfp4_moe", model="deepseek", phase="decode", n=4,
         title="MXFP4 mixture of experts",
         blurb="The routed expert layer while generating: MXFP4 weights and MXFP8 activations, 384 experts split across 4 GPUs by expert (EP4) or within each expert (ETP4).",
         label=lambda name, a: label_mxfp4(name, a)),
]

MODELS = {
    "qwen4": {"name": "Qwen4 35B-A3B", "detail": "FP8 · 1× H200"},
    "deepseek": {"name": "DeepSeek V4.1 Flash", "detail": "one GPU's share of a 4× H200 deployment"},
}


def load_module(path: Path, name: str):
    """Import a task file the way the evaluator does: its own folder (and the model folder) on sys.path.
    Some opmodels import their task's inputs.py, which needs torch (CPU is enough)."""
    import sys
    dirs = [str(path.parent), str(path.parent.parent)]
    for m in ("inputs", "reference", "v41fmt"):
        sys.modules.pop(m, None)
    sys.path[:0] = dirs
    try:
        spec = importlib.util.spec_from_file_location(name, str(path))
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
    finally:
        del sys.path[: len(dirs)]
    return mod


def floor_ms(opmodel, args) -> float:
    mb = opmodel.min_bytes(**args)
    fl = opmodel.flops(**args)
    mem_s = float(mb.get("read", 0) + mb.get("write", 0)) / (H200["hbm_tbs"] * 1e12)
    comp_s = (
        float(fl.get("tc_bf16", 0)) / (H200["bf16_tflops"] * 1e12)
        + float(fl.get("tc_fp8", 0)) / (H200["fp8_tflops"] * 1e12)
        + float(fl.get("fp32", 0)) / (H200["fp32_tflops"] * 1e12)
    )
    return max(mem_s, comp_s) * 1e3


def wgeo(pairs):
    """Weighted geometric mean of (value, weight) pairs."""
    w = sum(wt for _, wt in pairs)
    return math.exp(sum(wt * math.log(v) for v, wt in pairs) / w)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", type=Path, default=HOME / "Work/Compilers/inference-and-kernels-bench/h200")
    ap.add_argument("--neon-runs", type=Path, default=HOME / "Work/Compilers/benchmarks/_runs/20261211-2008")
    ap.add_argument("--out", type=Path, default=APP_DATA)
    a = ap.parse_args()

    kernels = []
    for t in TASKS:
        fam, slug = t["id"].split("/")
        task_dir = a.suite / "benchmarks" / t["id"]
        shapes = load_module(task_dir / "shapes.py", f"shapes_{fam}_{slug}").SCORED
        opmodel = load_module(task_dir / "opmodel.py", f"opmodel_{fam}_{slug}")
        neon_rel = f"benchmarks/_runs/20261211-2008/{fam}/{t['n']:02d}_{fam}__{slug}/results/final_full.json"
        astra_rel = f"inference-and-kernels-bench/h200/solutions/gpt-6p3-astra/{t['id']}/full.json"
        neon = json.loads((a.neon_runs / fam / f"{t['n']:02d}_{fam}__{slug}" / "results" / "final_full.json").read_text())
        astra = json.loads((a.suite / "solutions" / "gpt-6p3-astra" / t["id"] / "full.json").read_text())

        for r, who in ((neon, "neon"), (astra, "astra")):
            assert r["ok"] and r["mode"] == "full" and r["task"] == t["id"], (who, t["id"])
            assert all(c["ok"] for c in r["checks"]), (who, t["id"])
        assert [c["name"] for c in neon["checks"]] == [c["name"] for c in astra["checks"]]
        assert [s["name"] for s in shapes] == [b["name"] for b in neon["benchmarks"]] == [b["name"] for b in astra["benchmarks"]]

        rows = []
        for spec, bn, ba in zip(shapes, neon["benchmarks"], astra["benchmarks"]):
            assert spec["weight"] == bn["weight"] == ba["weight"]
            fl = floor_ms(opmodel, spec["args"])
            # Neon's evaluator is the current one: its rounded floor must match ours.
            assert abs(round(fl, 4) - bn["floor_ms"]) < 1e-4, (t["id"], spec["name"], fl, bn["floor_ms"])
            rows.append({
                "name": spec["name"],
                "label": t["label"](spec["name"], spec["args"]),
                "weight": spec["weight"],
                "floor_ms": fl,
                "neon": {
                    "ms": bn["candidate_ms"], "min_ms": bn.get("candidate_min_ms"), "ref_ms": bn["baseline_ms"],
                    "sol": 100 * fl / bn["candidate_ms"],
                    "hbm_tbs": bn.get("achieved_hbm_tbs"), "tflops": bn.get("achieved_tc_tflops"),
                },
                "astra": {
                    "ms": ba["candidate_ms"], "min_ms": ba.get("candidate_min_ms"), "ref_ms": ba["baseline_ms"],
                    "sol": 100 * fl / ba["candidate_ms"],
                    "saved_sol": ba["sol_pct"], "saved_floor_ms": ba["floor_ms"],
                    "hbm_tbs": ba.get("achieved_hbm_tbs"), "tflops": ba.get("achieved_tc_tflops"),
                },
                # > 1 means Neon is faster on this shape.
                "ratio": ba["candidate_ms"] / bn["candidate_ms"],
            })

        floors_differ = any(abs(r["astra"]["saved_floor_ms"] - round(r["floor_ms"], 4)) > 1e-4 for r in rows)
        kernels.append({
            "id": t["id"],
            "model": t["model"],
            "phase": t["phase"],
            "title": t["title"],
            "blurb": t["blurb"],
            "checks": len(neon["checks"]),
            "ratio": wgeo([(r["ratio"], r["weight"]) for r in rows]),
            "sol": {
                "neon": wgeo([(r["neon"]["sol"], r["weight"]) for r in rows]),
                "astra": wgeo([(r["astra"]["sol"], r["weight"]) for r in rows]),
            },
            "ref_speedup": {"neon": neon["geomean_speedup"], "astra": astra["geomean_speedup"]},
            "wins": {
                "neon": sum(r["ratio"] > 1 for r in rows),
                "astra": sum(r["ratio"] < 1 for r in rows),
            },
            "astra_floor_recomputed": floors_differ,
            "sources": {"neon": neon_rel, "astra": astra_rel, "neon_measured_at": neon.get("timestamp")},
            "shapes": rows,
        })

    out = {
        "hardware": "NVIDIA H200",
        "h200_model": H200,
        "contenders": {"neon": "Neon", "astra": "GPT-6.3 Astra"},
        "models": MODELS,
        "kernels": kernels,
    }
    a.out.write_text(json.dumps(out, indent=1) + "\n")
    n_shapes = sum(len(k["shapes"]) for k in kernels)
    print(f"wrote {a.out} ({len(kernels)} kernels, {n_shapes} shapes)")
    for k in kernels:
        print(f"  {k['id']:30s} ratio {k['ratio']:.4f}  sol neon {k['sol']['neon']:.1f}% astra {k['sol']['astra']:.1f}%"
              f"  wins {k['wins']['neon']}-{k['wins']['astra']}  recomputed={k['astra_floor_recomputed']}")
    gm = math.exp(sum(math.log(k["ratio"]) for k in kernels) / len(kernels))
    print(f"  geomean over kernels: {gm:.4f}")


if __name__ == "__main__":
    main()
