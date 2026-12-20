#!/usr/bin/env python3
"""Build app/src/data/kernelBenchmarks.json for the public Benchmarks page.

Every number on the page comes from saved full-mode result files listed in BENCHMARKS
below (one file per agent per task). Latencies, checks, reference timings and scores are
copied unchanged. Speed of light (floor_ms) is recomputed at full precision from each
task's opmodel.py with the evaluator's H200 constants, so all agents share one floor per
input shape. The script asserts that the recomputed floor matches the floor the current
evaluator saved, and records where an older saved floor differs.

To add a benchmark: add an entry to BENCHMARKS (and a shape label function), rerun.
To add an agent: add it to AGENTS and give each entry a result path for it.

Usage:
  python3 -I scripts/export_kernel_benchmarks.py [--root ~/Work/Compilers]
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import sys
from pathlib import Path

HOME = Path.home()
APP_DATA = Path(__file__).resolve().parent.parent / "app" / "src" / "data" / "kernelBenchmarks.json"
SUITE = "inference-and-kernels-bench/h200"

# Evaluator constants (h200/benchmarks/eval_h200.py).
H200 = {
    "hbm_tbs": 4.36, "bf16_tflops": 777.7, "fp8_tflops": 1417.0, "fp32_tflops": 67.0,
    "nvlink_tbs": 0.45, "nvlink_lat_us": 10.0,
}

AGENTS = [
    {"id": "neon", "name": "Neon"},
    {"id": "astra", "name": "GPT-6.3 Astra"},
    {"id": "ds41f", "name": "DeepSeek V4.1 Flash"},
]

# Shape labels -------------------------------------------------------------------------

def kfmt(n: int) -> str:
    """64 -> '64', 16384 -> '16K', 102400 -> '100K', 34813 -> '34,813'."""
    if n >= 1024 and n % 1024 == 0:
        return f"{n // 1024}K"
    return f"{n:,}"


def label_qsa(name, a):
    return f"{a['n_queries']:,} new tokens · {kfmt(a['context'])} cached"


def label_prefill_moe(name, a):
    return f"{a['tokens']:,} tokens · {a['routing']} routing"


def label_decode_moe(name, a):
    parts = name.split("_")
    batch = int(parts[1][1:])
    if parts[0] == "verify":
        return f"Verify · batch {batch} · {int(parts[2][1:])} draft tokens"
    return f"Decode · batch {batch}"


def label_gdn(name, a):
    return f"Decode · batch {a['rows']}"


def label_mla_prefill(name, a):
    s = f"{a['q']:,}-token chunk · {kfmt(a['ctx'])} context"
    return s + (" · C2 layer" if a.get("ratio", 1) == 2 else "")


def label_indexer(name, a):
    mode = {"source": "C1 candidate source", "ced": "CED candidate consumer"}.get(a.get("mode"), "dense C2 layer")
    return f"{a['next_n']:,} tokens · {kfmt(a['ctx'])} context · {mode}"


def label_mla_decode(name, a):
    kind = "Verify" if a["q"] > 1 else "Decode"
    s = f"{kind} · batch {a['batch']} · {kfmt(a['ctx'])} context"
    return s + (" · C2 layer" if a.get("ratio", 1) == 2 else "")


def label_mxfp4(name, a):
    layout = "EP4" if name.startswith("decode") else "ETP4"
    return f"{a['tokens']:,} tokens · {layout}"


def label_layer(name, a):
    rows, nn, ctx = a["rows"], a["next_n"], a["ctx"]
    if nn == rows and rows > 64:  # one sequence, a prompt chunk
        idx = "CED index" if a["ced"] else "dense index"
        return f"Prefill · {rows:,}-token chunk · {kfmt(ctx)} context · {idx}"
    batch = rows // nn
    if nn > 1:
        return f"Verify · batch {batch} · {nn} tokens each · {kfmt(ctx)} context"
    return f"Decode · batch {batch} · {kfmt(ctx)} context"


# The benchmarks -----------------------------------------------------------------------

NEON_DEC12 = "benchmarks/_runs/20261211-2008"
ASTRA = f"{SUITE}/solutions/gpt-6p3-astra"
DS41F = f"{SUITE}/solutions/deepseek-v4.1-flash-1214"
OLD_EVAL = ("GPT-6.3 Astra's run used an earlier copy of the evaluator, which does not wait for the GPU to go idle "
            "before each timed run. That can hide part of the launch time and make short kernels look faster; "
            "the size of the effect was not measured.")
# solutions/gpt-6p3-astra/README.md: QSA came from Astra's standalone Qwen4 evaluator.
STANDALONE_EVAL = ("GPT-6.3 Astra's run used its own standalone evaluator, with the same inputs, shapes, reference code "
                   "and operation counts as the suite.")
DS41F_NOTE = ("DeepSeek V4.1 Flash 1214 ran through DeepSeek Harness (@deepseek-ai/dsh) on an isolated Modal H200 "
              "using the exact same evaluator timing harness (eval_h200.py) as Neon.")


def single(fam, n, slug, notes=(OLD_EVAL, DS41F_NOTE), neon_file="final_full.json", **kw):
    return dict(
        id=f"{fam}/{slug}",
        results={
            "neon": f"{NEON_DEC12}/{fam}/{n:02d}_{fam}__{slug}/results/{neon_file}",
            "astra": f"{ASTRA}/{fam}/{slug}/full.json",
            "ds41f": f"{DS41F}/{fam}/{slug}/full.json",
        },
        notes=list(notes),
        **kw,
    )


BENCHMARKS = [
    single("qwen4", 1, "prefill_qsa_attention", model="qwen4", phase="Prefill", gpus="1× H200",
           title="Sparse attention", notes=(STANDALONE_EVAL, DS41F_NOTE),
           blurb="Block-sparse attention for prompt processing: each new token attends to its top 512 blocks of earlier tokens.",
           label=label_qsa),
    single("qwen4", 2, "prefill_fp8_moe", model="qwen4", phase="Prefill", gpus="1× H200",
           title="FP8 mixture of experts",
           blurb="The expert layer for prompt processing: 256 FP8 experts, 8 chosen per token, plus a shared expert.",
           label=label_prefill_moe),
    single("qwen4", 3, "decode_fp8_moe", model="qwen4", phase="Decode", gpus="1× H200",
           title="FP8 mixture of experts",
           blurb="The same expert layer while generating: only 1 to 64 rows per step, so it is bound by memory bandwidth.",
           label=label_decode_moe),
    single("qwen4", 4, "decode_gdn_recurrent", model="qwen4", phase="Decode", gpus="1× H200",
           title="Gated DeltaNet layer",
           blurb="The linear-attention layer while generating: updates a 32×128×128 FP32 state per sequence each step.",
           label=label_gdn),
    single("deepseek", 1, "prefill_sparse_mla", model="deepseek", phase="Prefill", gpus="1 of 4× H200",
           title="Sparse MLA attention",
           blurb="Multi-head latent attention for prompt processing, read straight from FP8 and FP4 compressed KV pages.",
           label=label_mla_prefill),
    single("deepseek", 2, "prefill_fp4_indexer", model="deepseek", phase="Prefill", gpus="1 of 4× H200",
           title="FP4 lightning indexer",
           blurb="Scores every earlier token in FP4 and keeps the top-k for sparse attention, at 64K to 128K context.",
           label=label_indexer),
    single("deepseek", 3, "decode_sparse_mla", model="deepseek", phase="Decode", gpus="1 of 4× H200",
           title="Sparse MLA attention",
           blurb="Latent attention while generating and verifying draft tokens, at 32K to 100K context.",
           label=label_mla_decode),
    single("deepseek", 4, "decode_mxfp4_moe", model="deepseek", phase="Decode", gpus="1 of 4× H200",
           title="MXFP4 mixture of experts", neon_file="latest.json",
           notes=(OLD_EVAL, DS41F_NOTE,
                  "Neon's result is its last full run (Dec 12, 08:06 UTC), of the code published as its solution. "
                  "An earlier full run of a different version (07:59 UTC) scored 680.5×."),
           blurb="The routed expert layer while generating: MXFP4 weights and MXFP8 activations, 384 experts split across 4 GPUs by expert (EP4) or within each expert (ETP4).",
           label=label_mxfp4),
    dict(
        id="deepseektp4/full_decoder_layer", model="deepseek", phase="Prefill and decode", gpus="4× H200",
        title="Full decoder layer",
        blurb="A complete DeepSeek V4.1 Flash layer running on four GPUs: indexer and sparse attention split by heads (TP4), "
              "384 MXFP4 experts split by expert (EP4), a sharded shared expert, and the all-reduces between them.",
        label=label_layer,
        results={
            "neon": "benchmarks/_runs/20261213-1140/deepseektp4/01_deepseektp4__full_decoder_layer/results/final_full.json",
            "astra": f"{ASTRA}/deepseektp4/full_decoder_layer/full.json",
        },
        # GPT-6.3 Astra's reported run is the middle of three; the others are in repeats.json.
        repeats={"astra": f"{ASTRA}/deepseektp4/full_decoder_layer/repeats.json"},
        # A later re-run of GPT-6.3 Astra's exact code (same kernel.py / layer_ops.cu hashes) with the same evaluator.
        rerun={"astra": ".gemini/antigravity-cli/brain/5cfb48ea-4b5d-4d69-b1e6-53562befc84b/scratch/verify_astra_full_decoder/latest.json"},
        notes=[
            "Both runs used the same timing code, unchanged since December 12.",
            "The speed-of-light model assumes each GPU holds the average number of routed experts. Real routing is uneven "
            "and the slowest GPU sets each run's time, so at small batch sizes the floor is optimistic.",
        ],
    ),
]

MODELS = {
    "qwen4": {"name": "Qwen4 35B-A3B", "detail": "FP8"},
    "deepseek": {"name": "DeepSeek V4.1 Flash", "detail": "MXFP4 experts · FP8 attention"},
}


# Helpers ------------------------------------------------------------------------------

def load_module(path: Path, name: str):
    """Import a task file the way the evaluator does: its own folder (and the model folder) on sys.path.
    Some opmodels import their task's inputs.py, which needs torch (CPU is enough)."""
    dirs = [str(path.parent), str(path.parent.parent)]
    for m in ("inputs", "reference", "v41fmt", "k2fmt"):
        sys.modules.pop(m, None)
    sys.path[:0] = dirs
    try:
        spec = importlib.util.spec_from_file_location(name, str(path))
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
    finally:
        del sys.path[: len(dirs)]
    return mod


def floor(opmodel, args) -> tuple[float, str]:
    """Speed-of-light time in ms and the limit that sets it, exactly as eval_h200.py computes it."""
    mb = opmodel.min_bytes(**args)
    fl = opmodel.flops(**args)
    mem_s = float(mb.get("read", 0) + mb.get("write", 0)) / (H200["hbm_tbs"] * 1e12)
    comp_s = (
        float(fl.get("tc_bf16", 0)) / (H200["bf16_tflops"] * 1e12)
        + float(fl.get("tc_fp8", 0)) / (H200["fp8_tflops"] * 1e12)
        + float(fl.get("fp32", 0)) / (H200["fp32_tflops"] * 1e12)
    )
    cb, co = float(mb.get("comm_bytes", 0)), int(mb.get("comm_ops", 0))
    comm_s = (cb / (H200["nvlink_tbs"] * 1e12) + co * H200["nvlink_lat_us"] * 1e-6) if (cb > 0 or co > 0) else 0.0
    t = max(mem_s, comp_s, comm_s)
    bound = "memory" if t == mem_s else "compute" if t == comp_s else "interconnect"
    return t * 1e3, bound


def wgeo(pairs):
    """Weighted geometric mean of (value, weight) pairs."""
    w = sum(wt for _, wt in pairs)
    return math.exp(sum(wt * math.log(v) for v, wt in pairs) / w)


def lead(ms: dict[str, float]):
    """(fastest agent, how many times faster than the runner-up) for {agent: latency}; None on a tie."""
    order = sorted(ms, key=ms.get)
    best, nxt = ms[order[0]], ms[order[1]]
    return (None, 1.0) if best == nxt else (order[0], nxt / best)


def date_of(ts: str | None) -> str | None:
    return ts[:10] if ts else None


# Main ---------------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=HOME / "Work/Compilers")
    ap.add_argument("--home", type=Path, default=HOME, help="base for the re-run paths")
    ap.add_argument("--out", type=Path, default=APP_DATA)
    a = ap.parse_args()
    ids = [g["id"] for g in AGENTS]

    out_benchmarks = []
    for t in BENCHMARKS:
        fam, slug = t["id"].split("/")
        task_dir = a.root / SUITE / "benchmarks" / t["id"]
        shapes = load_module(task_dir / "shapes.py", f"shapes_{fam}_{slug}").SCORED
        opmodel = load_module(task_dir / "opmodel.py", f"opmodel_{fam}_{slug}")
        present = [g for g in ids if g in t["results"]]
        res = {g: json.loads((a.root / t["results"][g]).read_text()) for g in present}

        for g, r in res.items():
            assert r["ok"] and r["mode"] == "full" and r["task"] == t["id"], (g, t["id"])
            assert all(c["ok"] for c in r["checks"]), (g, t["id"])
            assert [c["name"] for c in r["checks"]] == [c["name"] for c in res[present[0]]["checks"]], (g, t["id"])
            assert [s["name"] for s in shapes] == [b["name"] for b in r["benchmarks"]], (g, t["id"])

        rows = []
        for i, spec in enumerate(shapes):
            fl, bound = floor(opmodel, spec["args"])
            per = {}
            for g in present:
                b = res[g]["benchmarks"][i]
                assert b["weight"] == spec["weight"], (g, t["id"], spec["name"])
                per[g] = {
                    "ms": b["candidate_ms"], "min_ms": b.get("candidate_min_ms"), "ref_ms": b["baseline_ms"],
                    "sol": 100 * fl / b["candidate_ms"],
                    "saved_floor_ms": b["floor_ms"], "saved_sol": b["sol_pct"],
                    "hbm_tbs": b.get("achieved_hbm_tbs"), "tflops": b.get("achieved_tc_tflops"),
                }
            # Neon ran the current evaluator: its rounded floor must equal ours.
            if "neon" in per:
                assert abs(round(fl, 4) - per["neon"]["saved_floor_ms"]) < 1e-4, (t["id"], spec["name"], fl)
            who, by = lead({g: per[g]["ms"] for g in present})
            rows.append({
                "name": spec["name"], "label": t["label"](spec["name"], spec["args"]), "weight": spec["weight"],
                "floor_ms": fl, "bound": bound, "results": per, "fastest": who, "by": by,
            })

        def agent_summary(g):
            r = res[g]
            return {
                "sol": wgeo([(x["results"][g]["sol"], x["weight"]) for x in rows]),
                "ms_geo": wgeo([(x["results"][g]["ms"], x["weight"]) for x in rows]),
                "score": r["geomean_speedup"],
                "wins": sum(x["fastest"] == g for x in rows),
                "checks_passed": sum(c["ok"] for c in r["checks"]),
                "measured": date_of(r.get("timestamp")),
                "source": t["results"][g],
                "floor_recomputed": any(abs(x["results"][g]["saved_floor_ms"] - round(x["floor_ms"], 4)) > 1e-4 for x in rows),
            }

        agents = {g: agent_summary(g) for g in present}
        who, by = lead({g: agents[g]["ms_geo"] for g in present})

        extra = {}
        for g, rel in t.get("repeats", {}).items():
            if g not in res:
                continue
            reps = json.loads((a.root / rel).read_text())
            scores = sorted([res[g]["geomean_speedup"]] + [r["geomean_speedup"] for r in reps])
            extra.setdefault(g, {})["repeats"] = {"runs": len(scores), "min": scores[0], "max": scores[-1], "source": rel}
        for g, rel in t.get("rerun", {}).items():
            if g not in res:
                continue
            rr = json.loads((a.home / rel).read_text())
            assert rr["ok"] and rr["mode"] == "full" and rr["task"] == t["id"] and all(c["ok"] for c in rr["checks"])
            diffs = [abs(b["candidate_ms"] / x["results"][g]["ms"] - 1) for b, x in zip(rr["benchmarks"], rows)]
            extra.setdefault(g, {})["rerun"] = {
                "date": date_of(rr["timestamp"]), "score": rr["geomean_speedup"],
                "max_latency_diff_pct": 100 * max(diffs),
                "ms_geo": wgeo([(b["candidate_ms"], x["weight"]) for b, x in zip(rr["benchmarks"], rows)]),
                "ms": [b["candidate_ms"] for b in rr["benchmarks"]],
            }
        for g, e in extra.items():
            agents[g].update(e)

        out_benchmarks.append({
            "id": t["id"], "model": t["model"], "phase": t["phase"], "gpus": t["gpus"],
            "title": t["title"], "blurb": t["blurb"], "checks": len(res[present[0]]["checks"]),
            "agents": agents, "fastest": who, "by": by, "notes": t.get("notes", []),
            "shapes": rows,
        })

    out = {
        "hardware": "NVIDIA H200",
        "rates": H200,
        "agents": AGENTS,
        "models": MODELS,
        "benchmarks": out_benchmarks,
    }
    a.out.write_text(json.dumps(out, indent=1) + "\n")
    n_shapes = sum(len(k["shapes"]) for k in out_benchmarks)
    print(f"wrote {a.out} ({len(out_benchmarks)} benchmarks, {n_shapes} shapes)")
    for k in out_benchmarks:
        s = "  ".join(f"{g} sol {k['agents'][g]['sol']:5.1f}% score {k['agents'][g]['score']:8.3f} wins {k['agents'][g]['wins']}"
                      for g in ids if g in k["agents"])
        print(f"  {k['id']:32s} fastest {k['fastest']} by {k['by']:.4f}  {s}")
    for g in ids:
        mine = [k for k in out_benchmarks if g in k["agents"]]
        geo_sol = math.exp(sum(math.log(k["agents"][g]["sol"]) for k in mine) / len(mine))
        geo_score = math.exp(sum(math.log(k["agents"][g]["score"]) for k in mine) / len(mine))
        print(f"  {g} ({len(mine)}/{len(out_benchmarks)}): geomean sol {geo_sol:.2f}%  geomean score {geo_score:.2f}  "
              f"benchmarks won {sum(k['fastest'] == g for k in mine)}  "
              f"shapes won {sum(x['fastest'] == g for k in mine for x in k['shapes'])}")


if __name__ == "__main__":
    main()
