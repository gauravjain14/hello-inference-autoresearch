#!/usr/bin/env python3
"""Build app/src/data/kernelBenchmarks.json for the Benchmarks page.

What is on the page and where it comes from:
  latency, checks                   copied from each agent's saved full-mode result file (RESULTS below)
  baseline                          the task's reference.py. Every agent's run timed it again and the times differ, so each
                                    input size uses the median of the three: speedups then differ only by the agents' latency
  equations, shapes, dataflow       kernel_bench/ops.py; kernel_bench/check_ops.py compares them with reference.py
  what each agent fixed or left     kernel_bench/evidence/*.json: read from the code; every claim cites a line, and
                                    the export fails if that line no longer says what was cited
  time spent, evaluations           the saved run logs
  run-to-run variation              the same code timed twice (REPEATS below)

Links to code are pinned to the bench repo's HEAD commit and only written for files that exist there unchanged.

Usage:
  /home/gaurav/anaconda3/bin/python -I scripts/export_kernel_benchmarks.py [--root ~/Work/Compilers]
"""
from __future__ import annotations

import argparse
import csv
import importlib.util
import html
import json
import math
import re
import statistics
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

from latex2mathml.converter import convert as tex2mathml

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "kernel_bench"))
import ops as kops  # noqa: E402

HOME = Path.home()
APP_DATA = HERE.parent / "app" / "src" / "data" / "kernelBenchmarks.json"
EVIDENCE = HERE / "kernel_bench" / "evidence"
BENCH_REPO = "inference-and-kernels-bench"
SUITE = f"{BENCH_REPO}/h200"
REPO_URL = "https://github.com/gauravjain14/inference-and-kernels-bench"

# A lead smaller than this is shown as a tie. main() asserts that it exceeds the largest difference seen when the
# same code was timed twice with the same evaluator.
TIE = 1.05

AGENTS = [
    {"id": "neon", "name": "Neon", "short": "Neon"},
    {"id": "astra", "name": "GPT-6.3 Astra", "short": "Astra"},
    {"id": "ds41f", "name": "DeepSeek V4.1 Flash", "short": "DeepSeek"},
]
IDS = [a["id"] for a in AGENTS]
FOLDER = {"neon": "neon", "astra": "gpt-6p3-astra", "ds41f": "deepseek-v4.1-flash-1214"}
MODELS = {"qwen4": "Qwen4 35B-A3B", "deepseek": "DeepSeek V4.1 Flash"}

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
    if nn == rows and rows > 64:
        idx = "CED index" if a["ced"] else "dense index"
        return f"Prefill · {rows:,}-token chunk · {kfmt(ctx)} context · {idx}"
    batch = rows // nn
    if nn > 1:
        return f"Verify · batch {batch} · {nn} tokens each · {kfmt(ctx)} context"
    return f"Decode · batch {batch} · {kfmt(ctx)} context"

# The benchmarks -----------------------------------------------------------------------

NEON_DEC12 = "benchmarks/_runs/20261211-2008"
NEON_DEC13 = "benchmarks/_runs/20261213-1140"
DS41F_RUN = "benchmarks/_runs/20261217-1519-ds41f-dsh"
ASTRA_RUN = "benchmarks/astra6p3/astra_runs"
RERUN = "kernel-bench-rerun/20261212T2040Z"      # same code, current evaluator, Dec 12
LAYER_NEON = f"{NEON_DEC13}/deepseektp4/01_deepseektp4__full_decoder_layer"

FP16_NOTE = "Multiplies in FP16. The task asks for BF16. It passes every accuracy check."
SCALE_NOTE = ("Quantises activations with one scale per row. The task asks for one per 32 values. It passes every accuracy "
              "check. It also converts the expert weights to FP8 during warm-up, outside the timed calls.")


def bench(fam, n, slug, title, phase, gpus, label, neon_file="final_full.json", budgets=(3600, 3600), notes=None):
    task, d = f"{fam}/{slug}", f"{fam}/{n:02d}_{fam}__{slug}"
    neon = LAYER_NEON if fam == "deepseektp4" else f"{NEON_DEC12}/{d}"
    return dict(
        id=task, title=title, phase=phase, gpus=gpus, label=label, notes=notes or {},
        model="qwen4" if fam == "qwen4" else "deepseek",
        results={"neon": f"{neon}/results/{neon_file}",
                 "astra": f"{SUITE}/solutions/{FOLDER['astra']}/{task}/full.json",
                 "ds41f": f"{SUITE}/solutions/{FOLDER['ds41f']}/{task}/full.json"},
        runs={"neon": neon, "ds41f": f"{DS41F_RUN}/{d}"},
        budgets=dict(zip(("neon", "ds41f"), budgets)),
    )


BENCHMARKS = [
    bench("qwen4", 1, "prefill_qsa_attention", "Block-sparse attention", "Prefill", "1 GPU", label_qsa),
    bench("qwen4", 2, "prefill_fp8_moe", "FP8 mixture of experts", "Prefill", "1 GPU", label_prefill_moe),
    bench("qwen4", 3, "decode_fp8_moe", "FP8 mixture of experts", "Decode", "1 GPU", label_decode_moe),
    bench("qwen4", 4, "decode_gdn_recurrent", "Gated DeltaNet", "Decode", "1 GPU", label_gdn),
    bench("deepseek", 1, "prefill_sparse_mla", "Sparse MLA attention", "Prefill", "1 GPU", label_mla_prefill),
    bench("deepseek", 2, "prefill_fp4_indexer", "FP4 indexer", "Prefill", "1 GPU", label_indexer),
    bench("deepseek", 3, "decode_sparse_mla", "Sparse MLA attention", "Decode", "1 GPU", label_mla_decode,
          notes={"ds41f": FP16_NOTE}),
    # latest.json is the run of the published code; final_full.json timed an earlier version of it.
    bench("deepseek", 4, "decode_mxfp4_moe", "MXFP4 mixture of experts", "Decode", "1 GPU", label_mxfp4,
          neon_file="latest.json"),
    bench("deepseektp4", 1, "full_decoder_layer", "Full decoder layer", "Prefill + decode", "4 GPUs", label_layer,
          budgets=(16200, 10800), notes={"ds41f": SCALE_NOTE}),
]


# Helpers ------------------------------------------------------------------------------

def load_module(path: Path, name: str):
    for m in ("inputs", "reference", "v41fmt", "k2fmt", "routing"):
        sys.modules.pop(m, None)
    sys.path[:0] = [str(path.parent), str(path.parent.parent)]
    try:
        spec = importlib.util.spec_from_file_location(name, str(path))
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
    finally:
        del sys.path[:2]
    return mod


def load(path: Path):
    return json.loads(path.read_text())


def mathml(tex: str, display="block") -> str:
    """TeX to MathML, which browsers draw without a library. Words such as RoPE become one upright identifier."""
    out = tex2mathml(tex, display=display)
    word = r'(?:<mi mathvariant="normal">[^<]</mi>|<mn mathvariant="normal">[^<]*</mn>){2,}'
    out = re.sub(word, lambda m: "<mi>" + re.sub("<[^>]*>", "", m[0]) + "</mi>", out)
    root = ET.fromstring(re.sub("^<math[^>]*>", "<math>", out))
    for el in root.iter():
        if el.tag == "mo" and el.text == "\u2016":
            el.set("stretchy", "false")
        # Limits of a sum or max go above and below it, except inside a fraction, where the browser moves them back.
        if el.tag in ("msub", "msubsup") and "".join(el[0].itertext()) in ("\u2211", "max"):
            el.tag = {"msub": "munder", "msubsup": "munderover"}[el.tag]
    if display == "block":
        root.set("displaystyle", "true")
    return ET.tostring(root, encoding="unicode")


def prose(text: str) -> str:
    """Plain text with $TeX$ in it, as HTML."""
    return "".join(mathml(x, "inline") if i % 2 else html.escape(x) for i, x in enumerate(text.split("$")))


def operation(k: dict) -> dict:
    """One entry of ops.KERNELS with its TeX converted, after checking that the graph and the steps agree."""
    ids = [o["id"] for o in k["ops"]]
    nodes = {n["id"]: n for n in k["graph"]["nodes"]}
    drawn = [n.split(":")[0] for n, v in nodes.items() if v["kind"] == "op"]
    assert set(drawn) == set(ids) and all(e["a"] in nodes and e["b"] in nodes for e in k["graph"]["edges"]), ids
    return {
        "ops": [{"id": o["id"], "name": o["name"], "results": [
            {"eq": mathml(r["tex"]), "shape": r["shape"], "fmt": r["fmt"]} for r in o["results"]]} for o in k["ops"]],
        "where": [prose(x) for x in k["where"]],
        "graph": k["graph"],
    }


def wgeo(pairs):
    return math.exp(sum(w * math.log(v) for v, w in pairs) / sum(w for _, w in pairs))


def leaders(ms: dict[str, float]):
    """Agents within TIE of the fastest, fastest first, and the fastest one's margin over the runner-up."""
    order = sorted(ms, key=ms.get)
    return [g for g in order if ms[g] <= ms[order[0]] * TIE], ms[order[1]] / ms[order[0]]


class Repo:
    """The bench repo at HEAD: what a pinned GitHub link would show."""

    def __init__(self, path: Path):
        self.path = path
        self.commit = self._git("rev-parse", "HEAD").decode().strip()

    def _git(self, *a):
        return subprocess.run(["git", "-C", str(self.path), *a], check=True, capture_output=True).stdout

    def text(self, rel: str) -> str | None:
        try:
            return self._git("show", f"{self.commit}:{rel}").decode()
        except subprocess.CalledProcessError:
            return None

    def url(self, rel: str, line: int | None = None, tree=False) -> str:
        return f"{REPO_URL}/{'tree' if tree else 'blob'}/{self.commit}/{rel}" + (f"#L{line}" if line else "")


def cite(repo: Repo, base: Path, rel: str, c: dict, around=0) -> dict:
    """Check one citation against the file, and link to it if the committed file is the same."""
    text = (base / c["file"]).read_text(errors="ignore")
    lines, s = text.splitlines(), c["snippet"].strip()
    near = [i for i in range(max(0, c["line"] - 3), min(len(lines), c["line"] + 2)) if s in lines[i]]
    assert near, f"{base / c['file']}:{c['line']} no longer contains {s!r}"
    n = min(near, key=lambda i: abs(i + 1 - c["line"])) + 1
    out = {"file": c["file"], "line": n}
    if repo.text(f"{rel}/{c['file']}") == text:
        out["url"] = repo.url(f"{rel}/{c['file']}", n)
        if around:                                        # unpublished code is named but never quoted
            first = max(1, n - around)
            block = [x.replace("\t", "    ").rstrip() for x in lines[first - 1:n + around]]
            pad = min((len(x) - len(x.lstrip()) for x in block if x), default=0)
            out["code"], out["first"] = [x[pad:] for x in block], first
    return out


def solution(root: Path, task: str, g: str) -> tuple[Path, str]:
    rel = f"h200/solutions/{FOLDER[g]}/{task}"
    d = root / BENCH_REPO / rel
    return (d, rel) if d.is_dir() else (root / LAYER_NEON / "results/best_checkpoint", rel)


def evidence(root: Path, repo: Repo, task: str) -> dict:
    e = load(EVIDENCE / f"{task.replace('/', '__')}.json")
    ids = [o["id"] for o in kops.KERNELS[task]["ops"]]
    rows = []
    for b in e["bottlenecks"]:
        assert b["op"] in ids and set(b["agents"]) == set(IDS), (task, b["id"])
        ref = b["reference"]
        agents = {}
        for g in IDS:
            a = b["agents"][g]
            assert a["status"] in ("fixed", "partly", "open", "unclear"), (task, b["id"], g)
            base, rel = solution(root, task, g)
            agents[g] = {"status": a["status"], "how": a["how"], "detail": a["detail"],
                         "code": [cite(repo, base, rel, c, 2 if i == 0 else 0) for i, c in enumerate(a["evidence"])]}
        rows.append({"id": b["id"], "op": b["op"], "name": b["name"], "why": b["why"], "agents": agents,
                     "reference": {"note": ref["note"], **cite(repo, root / SUITE / "benchmarks" / task,
                                                               f"h200/benchmarks/{task}", ref)}})
    rows.sort(key=lambda r: ids.index(r["op"]))
    return {"bottlenecks": rows, "launches": e["launches"]}


def run_log(root: Path, t: dict, g: str) -> dict:
    """Wall-clock minutes, limit and number of evaluations, from the saved logs. None where nothing was recorded."""
    out = {"minutes": None, "limit": None, "evals": None}
    if g == "astra":
        d = root / ASTRA_RUN / t["id"]
        # done.json is the first pass; the final kernel is in the newest selected-*.json.
        sel = sorted(d.glob("selected-*.json"))
        if sel:
            with (root / ASTRA_RUN / "summary.csv").open() as fh:
                row = next(r for r in csv.DictReader(fh) if r["task"] == t["id"])
            with (root / ASTRA_RUN / "trials.csv").open() as fh:
                evals = sum(r["task"] == t["id"] and r["mode"] in ("quick", "full") for r in csv.DictReader(fh))
            s = load(sel[-1])
            assert s["sha256"] == row["sha256"], t["id"]
            out.update(minutes=s["elapsed"] / 60, limit=60, evals=evals)
        elif (d / "attempts").is_dir():
            out["evals"] = sum(x.is_dir() for x in (d / "attempts").iterdir())
        return out
    rdir = root / t["runs"][g]
    out["limit"] = t["budgets"][g] / 60
    for line in (rdir.parent / "summary.jsonl").read_text().splitlines() if (rdir.parent / "summary.jsonl").exists() else []:
        d = json.loads(line) if line.strip() else {}
        if d.get("task") == t["id"] and d.get("elapsed_s") is not None:
            out["minutes"] = d["elapsed_s"] / 60
    if out["minutes"] is None and (rdir.parent / "status.json").exists():
        for d in load(rdir.parent / "status.json").get("completed", []):
            if isinstance(d, dict) and d.get("task") == t["id"]:
                out["minutes"] = d["elapsed_s"] / 60
    hist = rdir / "results/history.jsonl"
    out["evals"] = sum(bool(x.strip()) for x in hist.read_text().splitlines()) if hist.exists() else None
    return out


def ratios(a: dict, b: dict) -> list[float]:
    """Latency of result `a` over result `b`, shape by shape."""
    assert a["ok"] and a["mode"] == "full" and [x["name"] for x in a["benchmarks"]] == [x["name"] for x in b["benchmarks"]]
    return [x["candidate_ms"] / y["candidate_ms"] for x, y in zip(a["benchmarks"], b["benchmarks"])]


def evaluator_note(root: Path, task: str, res: dict) -> str | None:
    """Astra's single-GPU results came from older timing code. Say so, and by how much it matters where re-timed."""
    if task.startswith("deepseektp4"):
        return None
    again = root / RERUN / FOLDER["astra"] / task / "latest.json"
    base = "Timed with an older evaluator that does not wait for the GPU to go idle, which can hide launch time. "
    if task.endswith("qsa_attention"):
        base = "Timed with its own evaluator. "
    if not again.exists():
        return base + "Not re-timed yet."
    r = ratios(load(again), res)
    mean, worst = wgeo([(x, b["weight"]) for x, b in zip(r, res["benchmarks"])]) - 1, max(r) - 1
    return base + f"Re-timed with the current one: {100 * mean:+.1f}% on average, {100 * worst:+.1f}% at most."


def variation(root: Path, results: dict) -> float:
    """Largest latency difference, in %, between two runs of the same code with the same evaluator."""
    seen = []
    for t in BENCHMARKS:
        p = root / RERUN / "neon" / t["id"] / "latest.json"
        if p.exists():
            for f in (root / RERUN / "neon" / t["id"] / "best_checkpoint").glob("*.py"):
                assert f.read_bytes() == (solution(root, t["id"], "neon")[0] / f.name).read_bytes(), f
            seen += ratios(load(p), results[t["id"]]["neon"])
    layer = "deepseektp4/full_decoder_layer"
    for r in load(solution(root, layer, "astra")[0] / "repeats.json"):
        seen += ratios({"ok": True, "mode": "full", **r}, results[layer]["astra"])
    return 100 * max(max(x, 1 / x) - 1 for x in seen)


# Main ---------------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=HOME / "Work/Compilers")
    ap.add_argument("--out", type=Path, default=APP_DATA)
    a = ap.parse_args()
    repo = Repo(a.root / BENCH_REPO)
    results = {t["id"]: {g: load(a.root / t["results"][g]) for g in IDS} for t in BENCHMARKS}
    noise = variation(a.root, results)
    assert noise < 100 * (TIE - 1), f"same code varies by {noise:.1f}%, more than the tie threshold"

    with (a.root / ASTRA_RUN / "shapes.csv").open() as fh:
        graph = {(r["task"], r["name"]): float(r["graph_replay_ms"]) for r in csv.DictReader(fh) if r["graph_replay_ms"]}

    out, spread = [], 0.0
    for t in BENCHMARKS:
        task, res, task_dir = t["id"], results[t["id"]], a.root / SUITE / "benchmarks" / t["id"]
        key = task.replace("/", "_")
        shapes = load_module(task_dir / "shapes.py", f"shapes_{key}").SCORED
        for g, r in res.items():
            assert r["ok"] and r["mode"] == "full" and r["task"] == task and all(c["ok"] for c in r["checks"]), (g, task)
            assert [c["name"] for c in r["checks"]] == [c["name"] for c in res["neon"]["checks"]], (g, task)
            assert [(s["name"], s["weight"]) for s in shapes] == [(b["name"], b["weight"]) for b in r["benchmarks"]], (g, task)
        ev = evidence(a.root, repo, task)

        rows = []
        for i, sh in enumerate(shapes):
            timed = [res[g]["benchmarks"][i]["baseline_ms"] for g in IDS]
            base = statistics.median(timed)
            spread = max(spread, max(timed) / min(timed) - 1)
            per = {}
            for g in IDS:
                b = res[g]["benchmarks"][i]
                ms = b["candidate_ms"]
                per[g] = {
                    "ms": ms, "speedup": base / ms, "own_base_ms": b["baseline_ms"],
                    "launches": ev["launches"][g]["per_shape"][sh["name"]],
                }
            if (task, sh["name"]) in graph:
                per["astra"]["graph_ms"] = graph[task, sh["name"]]
            assert min(p["speedup"] for p in per.values()) > 1, f"{task} {sh['name']}: bars start at the baseline"
            lead, by = leaders({g: per[g]["ms"] for g in IDS})
            rows.append({"name": sh["name"], "label": t["label"](sh["name"], sh["args"]), "weight": sh["weight"],
                         "base_ms": base, "lead": lead, "by": by, "results": per})

        agents = {}
        for g in IDS:
            d, rel = solution(a.root, task, g)
            pub = repo.text(f"{rel}/full.json")
            same = pub is not None and json.loads(pub)["benchmarks"] == res[g]["benchmarks"]
            files = [f for f in d.iterdir() if f.suffix in (".py", ".cu", ".cuh")]
            notes = [n for n in (evaluator_note(a.root, task, res[g]) if g == "astra" else None, t["notes"].get(g)) if n]
            gate = lambda k: max((c[k] for c in res[g]["checks"] if c.get(k) is not None), default=None)
            agents[g] = {
                "ms": wgeo([(x["results"][g]["ms"], x["weight"]) for x in rows]),
                "speedup": wgeo([(x["results"][g]["speedup"], x["weight"]) for x in rows]),
                "own_speedup": res[g]["geomean_speedup"],      # against the baseline its own run timed
                "checks": len(res[g]["checks"]), "mean_err": gate("mean_err_ratio"),
                "loc": sum(len(f.read_text(errors="ignore").splitlines()) for f in files),
                "graph_replay": ev["launches"][g]["graph_replay"], "launch_note": ev["launches"][g]["note"],
                "run": run_log(a.root, t, g), "notes": notes,
                "code_url": repo.url(rel, tree=True) if pub is not None else None,
                "result_url": repo.url(f"{rel}/full.json") if same else None,
            }
        lead, by = leaders({g: agents[g]["ms"] for g in IDS})
        k = kops.KERNELS[task]
        docs = [f for f in ("PROMPT.md", "reference.py", "shapes.py", "task.toml") if (task_dir / f).is_file()]
        out.append({
            "id": task, "model": t["model"], "phase": t["phase"], "gpus": t["gpus"], "title": t["title"],
            "does": k["does"], "reference": k["reference"], **operation(k), "bottlenecks": ev["bottlenecks"],
            # Same weighted geometric mean as the agents' "ms", so base_ms / ms is exactly the speedup.
            "base_ms": wgeo([(x["base_ms"], x["weight"]) for x in rows]),
            "agents": agents, "lead": lead, "by": by, "shapes": rows,
            "docs": [{"name": f, "url": repo.url(f"h200/benchmarks/{task}/{f}")} for f in docs],
        })

    data = {"repo": REPO_URL, "tie_pct": round(100 * (TIE - 1)), "noise_pct": round(noise, 1),
            "base_spread_pct": round(100 * spread),
            "agents": AGENTS, "models": MODELS, "benchmarks": out}
    a.out.write_text(json.dumps(data, indent=1, ensure_ascii=False) + "\n")

    print(f"wrote {a.out}: {len(out)} kernels, {sum(len(b['shapes']) for b in out)} input sizes, "
          f"{sum(len(b['bottlenecks']) for b in out)} bottlenecks; same code varies by up to {noise:.1f}%, "
          f"baseline timings by up to {100 * spread:.0f}%")
    for b in out:
        s = "  ".join(f"{g} {b['agents'][g]['speedup']:7.2f}x (own {b['agents'][g]['own_speedup']:7.2f}x)" for g in IDS)
        print(f"  {b['id']:32s} {'+'.join(b['lead']):11s} by {b['by']:.3f}  {s}")


if __name__ == "__main__":
    main()
