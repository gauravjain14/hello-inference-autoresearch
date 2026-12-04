"""Fit the cost model's efficiency factors to measured deployments, and report every point's prediction error.

Observations:
  - InferenceX's published DeepSeek-V4.1-Flash AgentX runs (data/infx/dsv41flash_benchmarks.json): each row records its
    hardware, engine, parallel layout (TP/EP/DP-attention, PD workers) and the workload it actually served
  - our own measured points (vLLM and Resin on Modal H200), read from their aiperf artifacts

Each observation is predicted with the row's own workload shape (input/output tokens, think time, prefix hit rate),
so the fit is about hardware and software efficiency, not about the traffic. Points whose prefix cache had collapsed
(hit < 0.9) are predicted and reported but not fitted: they test whether the model *predicts* the collapse.

    /home/gaurav/anaconda3/bin/python -m arc.planner.calibrate            # fit, write calibration.json, print the report
"""
from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

from arc.planner import cost, hardware, model
from arc.planner.config import Config, Side, from_infx_row
from arc.planner.workload import AGENTX, Shape

from arc.ledger import ROOT  # data/ and runs/ live in the shared checkout (ARC_HOME), not in each worktree

INFX = ROOT / "data/infx/dsv41flash_benchmarks.json"
OUT = Path(__file__).parent / "calibration.json"
FRAMEWORKS = ("sglang", "dynamo-vllm", "dynamo-sglang", "tilert", "atom", "resin")  # vllm is the reference (x1)
SKIP_HW = {"vr200"}  # not in the catalog yet


@dataclass
class Obs:
    source: str  # "infx:<id>" or "ours:<what>"
    model: str
    hw: str
    framework: str
    cfg: Config
    conc: int
    shape: Shape
    intvty_p90: float
    ttft_p90: float
    tpot_ms: float | None  # mean time per output token, measured
    tput_per_gpu: float
    kv_usage: float | None = None  # fraction of the KV pool in use (InferenceX server metric)
    healthy: bool = True  # prefix cache intact (fitted); False: collapsed (reported only)
    note: str = ""


def _shape(m: dict, conc: int) -> Shape:
    think = conc / m["mean_qps"] - m["mean_e2el"] if m.get("mean_qps") else AGENTX.at(conc).think_s
    if think <= 0:  # an overloaded run: the period is all latency; use the workload's think time
        think = AGENTX.at(conc).think_s
    return Shape(isl=m["mean_input_tokens"], osl=m["mean_output_tokens_actual"], think_s=think,
                 prefix_hit=m.get("theoretical_cache_hit_rate") or 0.975)


def infx_observations(path: Path = INFX) -> list[Obs]:
    out = []
    for r in json.loads(path.read_text()):
        if r["hardware"] in SKIP_HW or r["spec_method"] != "mtp" or not r["metrics"].get("p90_intvty"):
            continue
        m = r["metrics"]
        hw = hardware.INFX[r["hardware"]]
        hit = None if r.get("disagg") else m.get("server_gpu_cache_hit_rate")  # PD: the metric is per side
        cfg = from_infx_row(r, hw)
        # the recipes don't record where Engram lives: an engine keeps it in host memory exactly when HBM can't hold it
        tables_on_host = not cost.tables_fit_in_hbm(_model("DeepSeek-V4.1-Flash"), hardware.get(hw), cfg.decode,
                                                    cost.Coeffs(), r["framework"])
        out.append(Obs(source=f"infx:{r['id']}", model="DeepSeek-V4.1-Flash", hw=hw, framework=r["framework"],
                       cfg=cfg.with_(host_tables=tables_on_host), conc=r["conc"],
                       shape=_shape(m, r["conc"]), intvty_p90=m["p90_intvty"], ttft_p90=m["p90_ttft"],
                       tpot_ms=(m.get("mean_tpot") or 0) * 1e3 or None,
                       tput_per_gpu=m["tput_per_gpu"], kv_usage=m.get("gpu_kv_cache_usage_pct"),
                       healthy=(hit is None or hit >= 0.9)))
    return out


def _aiperf(d: Path, n_gpus: int) -> tuple[dict, Shape]:
    from arc import agentx_metrics
    agg = json.loads((d / "profile_export_aiperf.json").read_text())
    pt = agentx_metrics.point(d, n_gpus)
    qps, e2e = agg["request_throughput"]["avg"], agg["request_latency"]["avg"] / 1e3
    pt["tpot_ms"] = agg["inter_token_latency"]["avg"]
    return pt, (qps, e2e, agg["input_sequence_length"]["avg"], agg["output_sequence_length"]["avg"])


def our_observations() -> list[Obs]:
    """Our measured points: lane A's vLLM calibration (4x H200) and the launcher proof run (gpt-oss-20b, 1x H200)."""
    out = []
    specs = [
        ("ours:lane-A vLLM TP4 c16", "DeepSeek-V4.1-Flash", "vllm", 4, 16,
         ROOT / "data/calib/20261201-204847-agentx-c16/aiperf_artifacts", Side(tp=4)),
        ("ours:proof vLLM c4", "gpt-oss-20b", "vllm", 1, 4,
         ROOT / "runs/gpt-oss-20b-h200x1-1202-001304/artifacts/agentx/c4/aiperf_artifacts", Side(tp=1)),
        ("ours:proof Resin c4", "gpt-oss-20b", "resin", 1, 4,
         ROOT / "runs/gpt-oss-20b-h200x1-1202-001304/artifacts/resin/c4/aiperf_artifacts", Side(tp=1)),
    ]
    for src, mdl, fw, n, conc, d, side in specs:
        if not (d / "profile_export_aiperf.json").exists():
            continue
        pt, (qps, e2e, isl, osl) = _aiperf(d, n)
        think = max(1.0, conc / qps - e2e)
        out.append(Obs(source=src, model=mdl, hw="H200", framework=fw,
                       cfg=Config(gpu="H200", decode=side, host_tables=mdl.startswith("DeepSeek")), conc=conc,
                       shape=Shape(isl=isl, osl=osl, think_s=think, prefix_hit=0.975),
                       intvty_p90=pt["p90_intvty"], ttft_p90=pt["p90_ttft"], tpot_ms=pt["tpot_ms"],
                       tput_per_gpu=pt["tput_per_gpu"]))
    return out


# ---- fitting ---------------------------------------------------------------------------------------------------
ARCHS = ("hopper", "blackwell", "cdna3", "cdna4")
NO_FP4 = ("hopper", "cdna3")  # architectures without FP4 tensor cores: FP4 weights are dequantized in software
RESERVE_FW = ("sglang",)  # engines whose recipes reserve a different share of HBM (SGLang: mem-fraction 0.7)
PARAMS = ([f"bw:{a}" for a in ARCHS] + [f"emul:{a}" for a in NO_FP4] + [f"prefill:{a}" for a in ARCHS] +
          ["flops_eff_decode", "step_overhead_ms", "coll_latency_us", "ttft_fixed_s", "mem_reserve_frac", "ep_imbalance",
           "fallback_attn_x", "tpot_p90_x", "tpot_p90_busy"]
          + [f"fw:{f}" for f in FRAMEWORKS] + [f"reserve:{f}" for f in RESERVE_FW] + [f"pfw:{f}" for f in FRAMEWORKS])
# native streaming efficiency is bounded to 0.5-1.0 (well-written kernels reach 0.8-0.92 of peak), so a slow path is
# attributed to dequantization (emul) or the engine, not to the memory system
X0 = [0.8] * 4 + [3.0] * len(NO_FP4) + [0.3] * 4 + [0.35, 1.0, 12.0, 0.25, 0.08, 1.25, 1.0, 1.1, 1.0] + [1.0] * len(FRAMEWORKS) + \
    [1.0] * len(RESERVE_FW) + [1.0] * len(FRAMEWORKS)
LO = [0.5] * 4 + [1.0] * len(NO_FP4) + [0.01] * 4 + [0.05, 0.05, 2.0, 0.01, 0.0, 1.0, 0.05, 1.0, 0.0] + [0.05] * len(FRAMEWORKS) + \
    [0.3] * len(RESERVE_FW) + [0.1] * len(FRAMEWORKS)
HI = [1.0] * 4 + [15.0] * len(NO_FP4) + [1.0] * 4 + [1.0, 20.0, 100.0, 3.0, 0.5, 3.0, 20.0, 2.5, 10.0] + [10.0] * len(FRAMEWORKS) + \
    [5.0] * len(RESERVE_FW) + [20.0] * len(FRAMEWORKS)


def coeffs_from(x) -> cost.Coeffs:
    p = dict(zip(PARAMS, x))
    return cost.Coeffs(bw_eff={a: p[f"bw:{a}"] for a in ARCHS}, emulated_x={a: p[f"emul:{a}"] for a in NO_FP4},
                       prefill_eff={a: p[f"prefill:{a}"] for a in ARCHS},
                       flops_eff_decode=p["flops_eff_decode"], step_overhead_ms=p["step_overhead_ms"],
                       coll_latency_us=p["coll_latency_us"], ttft_fixed_s=p["ttft_fixed_s"],
                       mem_reserve_frac=p["mem_reserve_frac"], ep_imbalance=p["ep_imbalance"],
                       fallback_attn_x=p["fallback_attn_x"], tpot_p90_x=p["tpot_p90_x"], tpot_p90_busy=p["tpot_p90_busy"],
                       framework_x={f: p[f"fw:{f}"] for f in FRAMEWORKS},
                       mem_reserve_x={f: p[f"reserve:{f}"] for f in RESERVE_FW},
                       prefill_fw_x={f: p[f"pfw:{f}"] for f in FRAMEWORKS})


_MODELS: dict = {}


def _model(name: str):
    if name not in _MODELS:
        _MODELS[name] = model.from_fixture(name)
    return _MODELS[name]


def predict(o: Obs, c: cost.Coeffs) -> cost.Point:
    return cost.operating_point(_model(o.model), hardware.get(o.hw), o.cfg, AGENTX, o.conc, c, o.framework, o.shape)


def residuals(x, obs: list[Obs]) -> np.ndarray:
    c = coeffs_from(x)
    r = []
    for o in obs:
        p = predict(o, c)
        r.append(math.log(max(p.tpot_ms, 1e-6) / o.tpot_ms) if o.tpot_ms else 0.0)  # the step physics
        r.append(0.5 * math.log(max(p.intvty_p90, 1e-6) / o.intvty_p90))  # the p90 tail
        r.append(0.5 * math.log(max(p.ttft_p90_s, 1e-6) / max(o.ttft_p90, 1e-3)))
        if o.kv_usage and o.kv_usage > 0.03 and not o.cfg.disaggregated:  # the engine's real KV pool, from its usage
            ctx = int(o.shape.isl + o.shape.osl / 2)
            mem = cost.memory(_model(o.model), hardware.get(o.hw), o.cfg.decode, o.cfg, ctx, c, o.framework)
            implied = o.conc / o.kv_usage
            r.append(0.5 * math.log(max(mem.kv_seqs_at_ctx, 0.5) / implied))
        else:
            r.append(0.0)
    return np.asarray(r)


def _starts() -> list[list[float]]:
    """The default start, and one informed by the data: SGLang's c1 TTFT on H200 is ~2.5x vLLM's (slower prefill)."""
    informed = list(X0)
    informed[PARAMS.index("pfw:sglang")] = 3.0
    informed[PARAMS.index("emul:hopper")] = 4.5
    informed[PARAMS.index("emul:cdna3")] = 5.0
    return [list(X0), informed]


def fit(obs: list[Obs]) -> tuple[cost.Coeffs, dict]:
    """Robust least squares from a couple of starting points; the lowest cost wins (the objective has flat regions
    where queues saturate, so a single start can stall)."""
    train = [o for o in obs if o.healthy]
    best = None
    for x0 in _starts():
        res = least_squares(residuals, x0, bounds=(LO, HI), args=(train,), loss="soft_l1", f_scale=0.3,
                            max_nfev=600, x_scale="jac", diff_step=1e-3)
        if best is None or res.cost < best.cost:
            best = res
    return coeffs_from(best.x), {"params": dict(zip(PARAMS, map(float, best.x))), "cost": float(best.cost),
                                 "points": len(train), "status": best.message}


def report(obs: list[Obs], c: cost.Coeffs) -> list[dict]:
    rows = []
    for o in obs:
        p = predict(o, c)
        err = lambda pred, meas: round(100 * (pred / meas - 1), 1) if meas else None  # noqa: E731
        rows.append({"source": o.source, "model": o.model, "hw": o.hw, "framework": o.framework,
                     "config": o.cfg.label(), "conc": o.conc, "healthy": o.healthy, "gpus": o.cfg.gpus,
                     "decode_tp": o.cfg.decode.tp, "host_kv": o.cfg.host_kv, "disaggregated": o.cfg.disaggregated,
                     "tpot_ms": [round(o.tpot_ms, 3) if o.tpot_ms else None, round(p.tpot_ms, 3),
                                 err(p.tpot_ms, o.tpot_ms) if o.tpot_ms else None],
                     "intvty": [round(o.intvty_p90, 1), round(p.intvty_p90, 1), err(p.intvty_p90, o.intvty_p90)],
                     "ttft": [round(o.ttft_p90, 3), round(p.ttft_p90_s, 3), err(p.ttft_p90_s, o.ttft_p90)],
                     "tput_per_gpu": [round(o.tput_per_gpu), round(p.tput_per_gpu), err(p.tput_per_gpu, o.tput_per_gpu)],
                     "binding": p.step.binding, "note": p.note})
    return rows


def summary(rows: list[dict]) -> dict:
    """Median absolute error per hardware and metric (healthy points), and the points off by more than 50%."""
    out: dict = {}
    for hw in sorted({r["hw"] for r in rows}):
        sel = [r for r in rows if r["hw"] == hw and r["healthy"]]
        if not sel:
            continue
        out[hw] = {k: round(float(np.median([abs(r[k][2]) for r in sel if r[k][2] is not None])), 1)
                   for k in ("tpot_ms", "intvty", "ttft", "tput_per_gpu") if any(r[k][2] is not None for r in sel)}
        out[hw]["points"] = len(sel)
    bad = [r for r in rows if r["healthy"] and r["intvty"][2] is not None and abs(r["intvty"][2]) > 50]
    out["worst_intvty"] = sorted(bad, key=lambda r: -abs(r["intvty"][2]))[:12]
    return out


def main() -> None:
    obs = infx_observations() + our_observations()
    c, info = fit(obs)
    rows = report(obs, c)
    OUT.write_text(json.dumps({"coeffs": asdict(c), "fit": info, "summary": summary(rows), "points": rows}, indent=1,
                              default=str))
    s = summary(rows)
    print(json.dumps(info["params"], indent=1))
    for hw, v in s.items():
        if hw != "worst_intvty":
            print(f"{hw:12s} points {v['points']:3d}  median |error|: tpot {v.get('tpot_ms', 0):5.1f}%  "
                  f"p90 intvty {v['intvty']:5.1f}%  p90 ttft {v['ttft']:5.1f}%  tput/GPU {v['tput_per_gpu']:5.1f}%")
    print("worst interactivity predictions:")
    for r in s["worst_intvty"]:
        print(f"  {r['hw']:12s} {r['framework']:13s} {r['config'][:60]:60s} c{r['conc']:<5d} meas {r['intvty'][0]:7.1f} "
              f"pred {r['intvty'][1]:7.1f} ({r['intvty'][2]:+.0f}%)")
    print("collapsed points (not fitted):")
    for r in rows:
        if not r["healthy"]:
            print(f"  {r['hw']:12s} {r['framework']:13s} c{r['conc']:<5d} meas tput {r['tput_per_gpu'][0]} pred "
                  f"{r['tput_per_gpu'][1]}; ttft meas {r['ttft'][0]} pred {r['ttft'][1]} | {r['note']}")


def load() -> cost.Coeffs:
    """The fitted coefficients (calibration.json), or the defaults if no fit has been written."""
    if not OUT.exists():
        return cost.Coeffs()
    return cost.Coeffs(**json.loads(OUT.read_text())["coeffs"])


if __name__ == "__main__":
    main()


def saved() -> dict | None:
    """The last fit as written by main(): coefficients, per-point table and per-hardware summary."""
    return json.loads(OUT.read_text()) if OUT.exists() else None


def fit_summary() -> dict:
    """What a plan reports about the model's accuracy: median errors per hardware and the worst misses."""
    if not OUT.exists():
        return {"fitted": False}
    d = json.loads(OUT.read_text())
    return {"fitted": True, "points": d["fit"]["points"], "per_hardware": {k: v for k, v in d["summary"].items()
                                                                           if k != "worst_intvty"},
            "worst": [{k: r[k] for k in ("hw", "framework", "config", "conc", "intvty", "tput_per_gpu")}
                      for r in d["summary"]["worst_intvty"][:5]],
            "source": "arc/planner/calibration.json (python -m arc.planner.calibrate)"}
