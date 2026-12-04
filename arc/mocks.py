"""Dry-run stand-ins for the Modal jobs (infra/launcher/job.py): same result shapes, no GPU, no Modal, no spend.

Every number a mock returns is SAMPLE data (records carry "mock": true and points "status": "sample").

The mock engine is a small model of a real one, so the dry run exercises the whole autoresearch loop: each phase of
a decode step costs its roofline floor plus a gap, and a lever is a file `arc_levers/<slug>.json` committed in a lane
worktree ({"phase", "gap_cut", "kl_add", "acc_delta"}). The mock `resin` job reads the levers present in the source
tree it is given, so confirmed levers merged into the integration branch shrink the measured gaps until the stopping
rule holds (or the simulated budget runs out). Simulated GPU time is priced at list price and reported as such.

The mock engine also responds to its settings (arc_engine.json keys and engine env, SETTING_EFFECT), so the config
search (arc/config_search.py) has a planted best to find; every default leaves the measurement exactly as before.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import time
from pathlib import Path

from arc import accounting
from arc.spec import GPUS, RunSpec

# simulated wall minutes per job (priced at list price, never real spend)
SIM_MIN = {"hwprobe": 5, "reference": 12, "agentx": 25, "resin": 30, "kar": 20}
# seconds of real sleep per simulated job, so the board can be watched filling in (ARC_MOCK_SPEED: tests that only read
# the record set 0)
SPEED = float(os.environ.get("ARC_MOCK_SPEED", "0.15"))

GPT_OSS_20B = {  # fixture used when Hugging Face is unreachable (CI): openai/gpt-oss-20b config.json subset
    "model_type": "gpt_oss", "num_hidden_layers": 24, "num_attention_heads": 64, "num_key_value_heads": 8,
    "head_dim": 64, "hidden_size": 2880, "max_position_embeddings": 131072, "sliding_window": 128,
    "layer_types": ["sliding_attention", "full_attention"] * 12, "num_local_experts": 32, "num_experts_per_tok": 4,
}
GPT_OSS_20B_META = {"sha": "6cee5e81ee83917806bbde320786a8fb61efebee", "gated": False, "safetensors_files": 3,
                    "weights_bytes": 13_761_300_000}

# Baseline inefficiency of a fresh template engine per phase: measured = floor * mult + add (ms)
BASE = {"weights (GEMM + MoE)": (2.4, 0.05), "attention": (3.0, 0.04), "collectives": (1.6, 0.02),
        "elementwise + norms": (0.0, 0.30), "sampling": (0.0, 0.07), "other kernels": (0.0, 0.05),
        "host gap": (0.0, 1.10)}
# How the served load responds to the engine's settings: per value, (step-time factor, TTFT factor, KL added, and the
# benchmark score's change when there is one). A value not listed (every default among them) is (1, 1, 0). The planted
# best: max_batch 128 (speed only) with chunk 4096 (a numerics setting that keeps the score); draft tokens are faster
# still but lose 2 points, more than the gate allows.
SETTING_EFFECT = {
    "max_batch": {32: (1.06, 1.0, 0.0), 128: (0.92, 1.0, 0.0), 256: (0.97, 1.05, 0.0)},
    "gmu": {0.85: (1.02, 1.0, 0.0), 0.94: (0.995, 1.0, 0.0)},
    "enable_overlap": {False: (1.10, 1.0, 0.0)},
    "chunk": {2048: (0.98, 1.30, 0.0), 4096: (0.95, 1.02, 2e-7), 16384: (1.02, 0.97, 0.0)},
    "prefix_cache": {False: (1.04, 1.40, 0.0)},
    "draft_tokens": {1: (0.90, 1.0, 5e-5, -0.02), 2: (0.84, 1.0, 5e-5, -0.02), 3: (0.80, 1.0, 5e-5, -0.02),
                     4: (0.82, 1.0, 5e-5, -0.02)},
    "ARC_ROUTER_MODE": {"fp32": (1.03, 1.0, 0.0)},
}
NOISE_PCT = 1.0  # half-width of a config-search point's deterministic noise, percent (a scored run has none)
KERNEL_NAMES = {"weights (GEMM + MoE)": ["fused_moe_mxfp4_kernel", "sm90_xmma_gemm_bf16bf16_tn"],
                "attention": ["flash_fwd_splitkv_kernel", "merge_state_kernel"],
                "collectives": ["nccl_all_reduce_one_shot"],
                "elementwise + norms": ["rms_norm_kernel", "rotary_embedding_kernel", "silu_and_mul_kernel"],
                "sampling": ["top_k_top_p_sampling_kernel"], "other kernels": ["memcpy_misc_kernel"]}


def config_fixture(model: str) -> tuple[dict, dict] | None:
    """(config, meta) for feasibility when Hugging Face is unreachable: the planner's bundled config fixtures
    (arc/planner/fixtures, the checkpoint's whole config.json), else gpt-oss-20b's inline subset for another gpt-oss."""
    p = Path(__file__).resolve().parent / "planner" / "fixtures" / f"{model.split('/')[-1]}.json"
    if not p.exists():
        return (GPT_OSS_20B, GPT_OSS_20B_META) if model.startswith("openai/gpt-oss") else None
    f = json.loads(p.read_text())
    return f["config"], {"sha": f.get("revision"), "gated": False, "safetensors_files": None,
                         "weights_bytes": f["weights_bytes"]}


def checkpoint_config(model: str, revision: str | None = None) -> tuple[dict, dict]:
    """(config, meta) of the checkpoint from Hugging Face, else its bundled fixture (offline dry runs)."""
    from arc import feasibility
    try:
        return feasibility._fetch(model, revision)
    except Exception:  # noqa: BLE001
        fx = config_fixture(model)
        if not fx:
            raise
        return fx


def port_runner(model: str, revision: str, cfg: dict, gpu: str, count: int) -> tuple[str, str]:
    """What the mock port lane registers: (preset name, the ModelSpec it appends to engine/resin/deploy/models.py).
    A real port also writes the runner's model code under engine/resin/models/cuda/resin_models_cuda/<family>/."""
    t = cfg.get("text_config") or cfg
    name = re.sub(r"[^a-z0-9]+", "-", model.split("/")[-1].lower()).strip("-")
    family = str(cfg.get("model_type") or t.get("model_type"))
    ctx = min(int(t.get("max_position_embeddings") or 131_072), 131_072)
    entry = (f"\n\n# Port lane (mock): {model} on {count}x {gpu}\n"
             f"MODEL_SPECS[{name!r}] = ModelSpec(\n    name={name!r},\n    family={family!r},\n"
             f"    checkpoint=Checkpoint(repo_id={model!r}, revision={revision!r}, directory=\"main\"),\n"
             f"    gpu={gpu!r},\n    world_size={count},\n    attn_tp={count},\n    context_length={ctx},\n)\n")
    return name, entry


def port_notes(model: str, cfg: dict, hw: str) -> str:
    """The port brief's step 1 (arc/briefs/port.md): the model's ops and the stand-in for each."""
    t = cfg.get("text_config") or cfg
    heads, kvh = t.get("num_attention_heads"), t.get("num_key_value_heads") or t.get("num_attention_heads")
    ops = [("token embedding", f"vocab {t.get('vocab_size')}, hidden {t.get('hidden_size')}"),
           ("RMSNorm", f"eps {t.get('rms_norm_eps')}"),
           ("rotary position embedding", f"theta {t.get('rope_theta')}, scaling {t.get('rope_scaling')}"),
           ("attention", f"{heads} query heads, {kvh} KV heads (GQA), {t.get('num_hidden_layers')} layers"),
           ("MLP", f"{t.get('hidden_act')} gated, intermediate {t.get('intermediate_size')}"),
           ("LM head", "tied to the embedding" if t.get("tie_word_embeddings") else "separate weight")]
    rows = "\n".join(f"| {op} | {what} | mock: no kernel written |" for op, what in ops)
    return (f"# Port of {model} to Resin on {hw} (mock lane)\n\nModel type {cfg.get('model_type')}, architectures "
            f"{cfg.get('architectures')}.\n\n| op | shape | stand-in |\n|---|---|---|\n{rows}\n")


def replay(spec: RunSpec) -> dict | None:
    """The measured scenario a dry run replays (ARC_REPLAY: a fixture such as arc/tests/fixtures/replay_*.json), when
    it is this run's model, hardware and workload; its measured values replace the simulated ones."""
    path = os.environ.get("ARC_REPLAY")
    if not path:
        return None
    r = json.loads(Path(path).read_text())
    sc = r["scenario"]
    if (sc["model"], sc["gpu"], sc["count"], sc["workload"]) != (spec.model, spec.hardware.gpu, spec.hardware.count,
                                                                 spec.workload.kind):
        return None
    return r


def _replay_points(measured: list[dict], simulated: list[dict], baseline: list[dict] | None = None) -> list[dict]:
    """Measured points where the replay has them. A candidate (baseline given) moves from the measured point by the
    ratio its simulated point moved from the simulated baseline, so its gains stay the mock's."""
    meas = {p["conc"]: p for p in measured}
    base = {p["conc"]: p for p in baseline or []}
    out = []
    for s in simulated:
        m = meas.get(s["conc"])
        if not m:
            out.append(s)
            continue
        p = {**s, **m, "status": "replayed"}
        b = base.get(s["conc"])
        if b:
            for k in ("tput_per_gpu", "p90_intvty"):
                p[k] = round(m[k] * s[k] / b[k], 2) if b.get(k) else m[k]
            p["p90_ttft"] = round(m["p90_ttft"] * s["p90_ttft"] / b["p90_ttft"], 3) if b.get("p90_ttft") else m["p90_ttft"]
        out.append(p)
    return out


def _h(s: str) -> float:
    return int(hashlib.sha256(s.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF


def _sleep() -> None:
    time.sleep(SPEED)


def _levers(src: str | None) -> list[dict]:
    if not src:
        return []
    out = []
    for p in sorted((Path(src) / "arc_levers").glob("*.json")):
        try:
            out.append(json.loads(p.read_text()))
        except (OSError, json.JSONDecodeError):
            continue
    return out


def _cfg(spec: RunSpec) -> dict:
    try:
        from arc import feasibility
        cfg, _ = feasibility._fetch(spec.model, spec.revision)
        return feasibility._text(cfg) or GPT_OSS_20B
    except Exception:  # noqa: BLE001 (offline: the bundled fixture)
        return GPT_OSS_20B


def hwprobe(spec: RunSpec, art: Path) -> dict:
    """The mock bring-up probe: the datasheet's numbers in the probe's shape, marked as a sample. A dry run records it
    and never cites it as a measurement."""
    from arc import hwprofile
    _sleep()
    sheet = {q: v["value"] for q, v in hwprofile.datasheet(spec.hardware.gpu).items()}
    gemm = {d: ({"supported": True, "tflops": sheet[f"{d}_tflops"], "method": "mock"} if sheet[f"{d}_tflops"] else
                {"supported": False, "why": "arch", "detail": "mock: no datasheet number"}) for d in ("bf16", "fp8", "fp4")}
    n = spec.hardware.count
    p = {"schema": "hwprobe/1", "t": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "count": n, "mock": True,
         "device": {"name": f"{spec.hardware.gpu} (mock)", "cc": GPUS[spec.hardware.gpu]["cc"]},
         "hbm": {"tbs": sheet["hbm_tbs"], "method": "mock"}, "gemm": gemm,
         "collectives": ({"allreduce_gbs": sheet["allreduce_gbs"], "alltoall_gbs": sheet["alltoall_gbs"],
                          "at_bytes": 0, "method": "mock"} if n > 1 else None)}
    art.mkdir(parents=True, exist_ok=True)
    (art / "hwprobe.json").write_text(json.dumps(p, indent=1))
    from arc import ledger
    return {"probe": p, "artifact": str((art / "hwprobe.json").relative_to(ledger.ROOT)), "app_id": None,
            "minutes": 0, "sim_minutes": SIM_MIN["hwprobe"], "mock": True}


def fetch(spec: RunSpec, feas: dict) -> dict:
    _sleep()
    return {"repo": spec.model, "revision": feas.get("revision") or "mock", "path": f"/cache/hf/{spec.model}",
            "gb": feas.get("weights_gb"), "files": 3, "cached": True, "minutes": 0, "app_id": None, "mock": True}


def evals(spec: RunSpec) -> list[dict]:
    """Mock results for spec.fidelity.evals, the same rows right for the reference and every candidate (a dry run's
    changes are harmless), scored the way the jobs score them (infra/launcher/evals.score)."""
    from arc.gpu_lease import ROOT
    from infra.launcher import evals as ev
    out = []
    for es in spec.fidelity.evals:
        rows = es.rows(ROOT)
        right = [_h(f"{spec.model}:{es.name}:{i}") < 0.85 for i in range(len(rows))]
        texts = [_mock_answer(r) if ok else "I don't know." for r, ok in zip(rows, right)]
        out.append(ev.score(es.name, rows, texts))
    return out


def _mock_answer(row: dict) -> str:
    """A right answer for the row's grader (a regex has none to derive: both sides miss it alike)."""
    e = row["expected"]
    if row.get("grader") == "tool_call":
        return json.dumps({"name": e["name"], "arguments": e.get("arguments") or {}})
    return "" if row.get("grader") == "regex" else str(e[0] if isinstance(e, list) else e)


def reference(spec: RunSpec, rid: str, art: Path) -> dict:
    _sleep()
    art.mkdir(parents=True, exist_ok=True)
    f = art / "oracle.json"
    f.write_text(json.dumps([{"id": f"p{i}", "prompt_ids": [1, 2, 3], "greedy_ids": [4, 5], "mock": True}
                             for i in range(12)]))
    acc = round(0.78 + 0.04 * _h(spec.model), 4)
    band = {c: {"n": n, "kl_k3_mean": k3, "kl_topk_mean": k3 * 0.6, "top1_agree": t1, "mean_abs_dlogprob": k3 * 900}
            for c, n, k3, t1 in (("control", 120, 2e-6, 0.999), ("prompt", 900, 3e-6, 0.995), ("long_prompt", 3000, 3e-6, 0.995),
                                 ("continuation", 3000, 2e-6, 0.997))}
    return {"engine": f"{spec.reference} (mock)", "image": "mock", "gpus": [f"{spec.hardware.gpu} (mock)"],
            "ready_s": 0, "prompts": 12, "oracle_file": str(f.relative_to(art.parents[3])),
            "accuracy": {"eval": spec.fidelity.accuracy_eval, "n": spec.fidelity.gsm8k_n(), "acc": acc,
                         "stderr": round(math.sqrt(acc * (1 - acc) / spec.fidelity.gsm8k_n()), 4)},
            "ab_band": {"overall": {"kl_k3_mean": 2.5e-6, "top1_agree": 0.996}, "by_class": band, "rows": 12,
                        "method": "mock"}, "evals": evals(spec),
            "app_id": None, "minutes": SIM_MIN["reference"], "sim_minutes": SIM_MIN["reference"], "mock": True}


def _point(engine: str, conc: int, itl_ms: float, ttft_s: float, count: int, mode: str, dur: int) -> dict:
    intvty = 1000.0 / itl_ms
    duty = 0.30  # AgentX-like: most of each session is think time
    return {"engine": engine, "conc": conc, "p90_intvty": round(intvty * 0.92, 1),
            "tput_per_gpu": round(conc * intvty * duty / count * 40, 1), "p90_ttft": round(ttft_s, 3),
            "requests": conc * 40, "errors": 0, "context_overflow": 0, "duration_s": dur, "mode": mode,
            "valid": True, "status": "sample"}


def agentx(spec: RunSpec, conc: list[int]) -> dict:
    _sleep()
    n = spec.hardware.count
    pts = []
    for c in conc:
        itl = 4.2 * (1 + 0.06 * c)  # a reference engine's decode step grows with batch
        pts.append(_point(spec.reference, c, itl, 0.35 + 0.02 * c, n, spec.workload.mode, spec.workload.duration))
    rp = replay(spec)
    if rp:
        pts = _replay_points(rp["reference"]["points"], pts)
    return {"points": pts, "gpus": [f"{spec.hardware.gpu} (mock)"] * n, "artifacts_dir": None, "app_id": None,
            "minutes": SIM_MIN["agentx"], "sim_minutes": SIM_MIN["agentx"] * max(1, len(conc)), "mock": True}


def _phase_times(feas: dict, cfg: dict, spec: RunSpec, batch: int, ctx: int, levers: list[dict]) -> dict:
    fl = accounting.floors(feas, cfg, spec.hardware.gpu, spec.hardware.count, batch, ctx)
    out = {}
    for ph, (mult, add) in BASE.items():
        f = fl[ph]
        if ph == "collectives" and spec.hardware.count == 1:
            out[ph] = 0.0
            continue
        base = f * mult + add * (1 + 0.15 * math.log2(max(1, batch)))
        gap = max(0.0, base - f)
        for lv in levers:
            if lv.get("phase") == ph:
                gap *= max(0.0, 1 - float(lv.get("gap_cut", 0)))
        out[ph] = f + gap
    return out


def settings_of(src: str | None, config: dict | None = None, env: dict | None = None) -> dict:
    """The engine settings a job runs with: the source tree's arc_engine.json, then the job's own overrides."""
    cfg = {}
    if src and (Path(src) / "arc_engine.json").is_file():
        try:
            cfg = json.loads((Path(src) / "arc_engine.json").read_text())
        except (OSError, json.JSONDecodeError):
            cfg = {}
    return {**{k: v for k, v in cfg.items() if k != "env"}, **(config or {}), **(cfg.get("env") or {}), **(env or {})}


def setting_effect(settings: dict) -> tuple[float, float, float, float]:
    """(step-time factor, TTFT factor, KL added, score change) of a set of engine settings (SETTING_EFFECT)."""
    step, ttft, kl, acc = 1.0, 1.0, 0.0, 0.0
    for name, table in SETTING_EFFECT.items():
        v = settings.get(name)  # True == 1 in a dict lookup: a value matches only a key of its own kind
        f = next((e for k, e in table.items() if k == v and isinstance(k, bool) == isinstance(v, bool)), (1, 1, 0))
        step, ttft, kl, acc = step * f[0], ttft * f[1], kl + f[2], acc + (f[3] if len(f) > 3 else 0.0)
    return step, ttft, kl, acc


def resin(spec: RunSpec, feas: dict, src: str | None, conc: list[int], ref_acc: float | None,
          diagnostic: bool = False, replayed: bool = True, engine_config: dict | None = None,
          engine_env: dict | None = None, search: dict | None = None, duration_s: int | None = None) -> dict:
    """The mock engine job. replayed=False: the simulated values even under a replay (a candidate's baseline). Like the
    real job (infra/launcher/job.py job_resin), it needs a runner for the model in the registry of the checkout it
    measures: a port lane's gate fails until the port registers one.
    search ({"rep", "restart_s"}): a config-search point: noisy, and priced as one engine start plus duration_s at
    every concurrency point."""
    _sleep()
    from infra.launcher.registry import RESIN, resin_runner
    rr = resin_runner(spec.model, spec.hardware.gpu, spec.hardware.count,
                      resin=Path(src) / "engine" / "resin" if src else RESIN)
    if not rr.get("supported"):
        return {"error": f"no Resin registry runner for this job: {rr.get('reason')}", "registry": rr,
                "sim_minutes": SIM_MIN["resin"], "mock": True}
    lv = _levers(src)
    sets = settings_of(src, engine_config, engine_env)
    step_f, ttft_f, kl_f, acc_f = setting_effect(sets)
    cfg = _cfg(spec)
    regimes = []
    batches = sorted({1, max(spec.workload.conc)})
    ctx = 32_768
    for b in batches:
        pt = _phase_times(feas, cfg, spec, b, ctx, lv)
        kernels = []
        for ph, names in KERNEL_NAMES.items():
            for i, nm in enumerate(names):
                share = (0.7 if i == 0 else 0.3 / max(1, len(names) - 1)) if len(names) > 1 else 1.0
                kernels.append({"name": nm, "us_per_step": round(pt[ph] * share * 1e3, 2), "calls": 24})
        busy = sum(v for k, v in pt.items() if k != "host gap")
        regimes.append({"batch": b, "context_tokens": ctx, "wall_ms": round(busy + pt["host gap"], 4),
                        "gpu_busy_ms": round(busy, 4), "host_gap_ms": round(pt["host gap"], 4), "kernels": kernels})
    pre_gap = 208.0
    for x in lv:
        if x.get("phase") == "prefill":
            pre_gap *= max(0.0, 1 - float(x.get("gap_cut", 0)))
    prefill_ms = 12.2 + pre_gap
    kl = 4.0e-6 + sum(float(x.get("kl_add", 0)) for x in lv) + kl_f
    acc = (ref_acc or 0.8) + sum(float(x.get("acc_delta", 0)) for x in lv) - 0.002 + acc_f
    c1 = regimes[0]["wall_ms"]
    pts = []
    for c in conc:
        reg = min(regimes, key=lambda r: abs(r["batch"] - c))
        pts.append(_point("resin", c, reg["wall_ms"] * (1 + 0.01 * c), prefill_ms / 1000 * 1.8, spec.hardware.count,
                          spec.workload.mode, spec.workload.duration))
    sim = SIM_MIN["resin"] + (SIM_MIN["agentx"] * len(conc) if conc else 0) + (5 if diagnostic else 0)
    diag = _diagnose(spec, lv, prefill_ms, regimes) if diagnostic else {}
    rp = replay(spec) if replayed else None
    if rp:  # the replayed engine's measured points; a candidate moves from them by its simulated gain
        base = None if not lv else resin(spec, feas, None, conc, ref_acc, replayed=False)["points"]
        pts = _replay_points(rp["engine"]["points"], pts, base)
        if diag.get("signals") and not lv:
            diag["signals"]["step_mix_by_conc"] = rp["engine"]["step_mix_by_conc"]
    noise = 1.0
    if search:  # a config-search point: deterministic noise per configuration and repeat
        noise = 1 + NOISE_PCT / 100 * (2 * _h(f"{sorted(sets.items())}|{duration_s}|{search.get('rep', 0)}") - 1)
        sim = float(search.get("restart_s", 300)) / 60 + (duration_s or spec.workload.duration) * max(1, len(conc)) / 60
    if step_f != 1.0 or ttft_f != 1.0 or noise != 1.0:
        pts = [{**p, "p90_intvty": round(p["p90_intvty"] / step_f * noise, 2),
                "tput_per_gpu": round(p["tput_per_gpu"] / step_f * noise, 2),
                "p90_ttft": round(p["p90_ttft"] * ttft_f, 3)} for p in pts]
    return {**diag, "runner": f"resin {rr.get('family')} (mock)", "ready_s": 70, "load_s": 18, "capture_s": 45,
            "gpus": [f"{spec.hardware.gpu} (mock)"] * spec.hardware.count,
            "engine_config": {"levers": [x.get("slug") for x in lv], "settings": sets},
            "fidelity": {"mean_abs_dlogprob": round(0.01 + kl * 900, 4), "top1_agree": round(0.995 - kl * 300, 4),
                         "kl_k3_mean": kl, "kl_k3_p99": kl * 8, "kl_k3_max": kl * 40, "tokens": 2400,
                         "method": "mock", "pass": kl < spec.fidelity.threshold,
                         "practical": {"short": {"rows": 18, "tokens": 6165, "kl_topk_mean": 0.0128 + kl * 100,
                                                 "top1_agree": round(0.965 - kl * 300, 4)}, "long": None,
                                       "excluded": []},
                         "by_class": {c: {"n": n, "kl_k3_mean": kl * f, "kl_topk_mean": kl * f * 0.6,
                                          "top1_agree": round(1 - kl * 300 * f, 4), "mean_abs_dlogprob": kl * 900}
                                      for c, n, f in (("control", 120, 0.8), ("prompt", 900, 1.0), ("long_prompt", 3000, 1.0),
                                                      ("continuation", 3000, 0.7))}},
            "accuracy": {"eval": spec.fidelity.accuracy_eval, "n": spec.fidelity.gsm8k_n(), "acc": round(acc, 4),
                         "stderr": 0.028}, "evals": evals(spec),
            "points": pts, "step": {"regimes": regimes, "prefill": {"tokens": 2048, "wall_ms": prefill_ms,
                                                                    "gpu_busy_ms": prefill_ms * 0.9},
                                     "c1_itl_p50_ms": c1, "c1_tok_s": round(1000 / c1, 1)},
            "app_id": None, "minutes": sim, "sim_minutes": sim, "mock": True}


def _step_mix_by_conc(spec: RunSpec, mixed_frac: float, prefill_ms: float, regimes: list[dict]) -> dict:
    """Synthetic tap steps per concurrency point (18% prefill-only, `mixed_frac` mixed, the rest decode-only, at the
    mock engine's own step times), summarized by the real tap's code (infra/launcher/diag.py)."""
    from infra.launcher.diag import step_mix_of
    out = {}
    for c in spec.workload.conc:
        dec = min(regimes, key=lambda r: abs(r["batch"] - c))["wall_ms"]
        n_pre, n_mix = 18, round(100 * mixed_frac)
        steps = ([{"ctx_tokens": 2048, "gen_reqs": 0, "elapsed_ms": prefill_ms}] * n_pre
                 + [{"ctx_tokens": 2048, "gen_reqs": c, "elapsed_ms": prefill_ms + dec}] * n_mix
                 + [{"ctx_tokens": 0, "gen_reqs": c, "elapsed_ms": dec}] * max(0, 100 - n_pre - n_mix))
        out[str(c)] = step_mix_of(steps)
    return out


def _diagnose(spec: RunSpec, lv: list[dict], prefill_ms: float, regimes: list[dict]) -> dict:
    """inference-observe's view of a diagnostic pass (tap + expert counting on): signals and advisor notes."""
    fixed = {x.get("phase") for x in lv if float(x.get("gap_cut", 0)) > 0.3}
    thrash = "prefill" not in fixed and max(spec.workload.conc) >= 8
    imb = [round(1.2 + 1.6 * _h(f"layer{i}"), 2) for i in range(24)]
    if "weights (GEMM + MoE)" in fixed:
        imb = [round(1 + (v - 1) * 0.3, 2) for v in imb]
    sig = {"kv": {"live_max": 0.97 if thrash else 0.71, "cached_max": 0.6, "free_min": 0.01 if thrash else 0.22,
                  "thrash_onset": 212.0 if thrash else None},
           "prefix_hit_rate": 0.58 if thrash else 0.91,
           "step_mix": {"prefill_steps_frac": 0.18, "mixed_steps_frac": 0.41 if "prefill" not in fixed else 0.12,
                        "decode_batch_p50": max(spec.workload.conc)},
           "ttft": {"p50": 0.42, "p90": 1.9 if thrash else 0.8, "p99": 6.1 if thrash else 1.4,
                    "tail_cause": "queue (KV full: prefix evictions)" if thrash else "prefill"},
           "expert_imbalance": {"max_over_mean_per_layer": imb, "worst_layer": imb.index(max(imb))},
           "spec_acceptance": None}
    sig["step_mix_by_conc"] = _step_mix_by_conc(spec, sig["step_mix"]["mixed_steps_frac"], prefill_ms, regimes)
    if os.environ.get("ARC_MOCK_TAP") == "off":  # simulate a diagnostic pass whose step tap recorded nothing
        sig.pop("step_mix")
        sig.pop("step_mix_by_conc")
    notes = []
    if thrash:
        notes.append({"detector": "prefix_cache", "title": "Prefix hits fall while live KV is full",
                      "evidence": "prefix hit rate 0.58 (0.91 at low load); KV free 1% from t=212 s",
                      "change": "anti-thrash admission + host KV tier for agentic sessions",
                      "predicted": "p90 TTFT 1.9 s -> ~0.8 s"})
    if (sig.get("step_mix") or {}).get("mixed_steps_frac", 0) > 0.3:
        notes.append({"detector": "prefill_interference", "title": "Decode steps stall behind prefill chunks",
                      "evidence": f"{sig['step_mix']['mixed_steps_frac']:.0%} of steps mix prefill and decode",
                      "change": "smaller prefill chunks at the compute ridge; decode priority",
                      "predicted": "p90 ITL -15-25%"})
    if max(imb) > 2.0:
        notes.append({"detector": "expert_imbalance", "title": f"Layer {sig['expert_imbalance']['worst_layer']} "
                      f"experts {max(imb):.1f}x the mean load", "evidence": "per-layer max/mean expert tokens",
                      "change": "hot-expert replication / EPLB", "predicted": "MoE step time -10% at high batch"})
    return {"signals": sig, "advisor_notes": notes}


def kar(task: str) -> dict:
    _sleep()
    ref = 120 + 200 * _h(task)
    floor = ref * (0.22 + 0.1 * _h(task + "f"))
    best = floor * (1.15 + 0.4 * _h(task + "b"))
    return {"task": task, "ref_us": round(ref, 1), "floor_us": round(floor, 1), "best_us": round(best, 1),
            "speedup": round(ref / best, 2), "gate": {"parity": "pass", "perf": "pass"}, "status": "candidate",
            "sim_minutes": SIM_MIN["kar"], "mock": True}


def lever_outcome(lever: str) -> dict:
    """The mock lane's change for a lever: deterministic by name (most help; some lose score; some are neutral)."""
    r = _h(lever)
    if r < 0.15:
        return {"gap_cut": 0.55, "kl_add": 3.5e-5, "acc_delta": -0.02, "expect": "fails the score rule"}
    if r < 0.30:
        return {"gap_cut": 0.01, "kl_add": 0.0, "acc_delta": 0.0, "expect": "neutral"}
    out = {"gap_cut": 0.80 + 0.15 * _h(lever + "c"), "kl_add": 0.0, "acc_delta": 0.0, "expect": "helps"}
    if r < 0.45:  # the first attempt special-cases the benchmark: the independent review blocks it, the lane fixes it
        out["special_case"] = True
    return out


def winner_catalog(rows: list[dict], round_no: int, closed: set[str]) -> list[dict]:
    """The mock winner pass: levers for the open gaps, named the way a reviewer who has not seen our plan would. A
    replay's first pass proposes the levers the replayed run had on the table, all at the same estimate."""
    path = os.environ.get("ARC_REPLAY")
    if path and round_no == 0:
        items = json.loads(Path(path).read_text())["levers"]["items"]
        return [{**x, "regime": None, "est_gain_pct": 30.0, "evidence": "on the table in the replayed run"}
                for x in items if x["lever"] not in closed]
    ideas = {
        "weights (GEMM + MoE)": ["MXFP4 grouped-GEMM MoE at >=85% HBM bandwidth (kar)",
                                 "Fused gate+top-k+dispatch+grouped GEMM+combine MoE pipeline (kar)",
                                 "Persistent decode megakernel with cross-layer weight prefetch"],
        "attention": ["Split-KV decode attention tuned for the sliding-window + full layer mix (kar)",
                      "FP8 KV cache for full-attention layers (KL-gated)"],
        "elementwise + norms": ["Fuse RMSNorm + quant into the GEMM prologue",
                                "Fuse RoPE + KV store; SiLU*mul into the MoE epilogue"],
        "sampling": ["Fused sampling + logprob + top-k kernel"],
        "other kernels": ["Remove redundant dequant/quant pairs and copies (arithmetic)"],
        "host gap": ["Full-step CUDA graph incl. sampling; PDL between dependent kernels",
                     "Rust step driver: zero-sync overlap scheduling (runtime rewrite)"],
        "collectives": ["One-shot NVLS all-reduce fused with residual + RMSNorm"],
        "prefill": ["Chunked-prefill sizing at the compute ridge; prefill/decode interference control",
                    "Prefix-aware admission and a host KV tier for long agentic contexts"],
    }
    lane_hint = {"(kar)": "kernels", "megakernel": "step", "Fuse": "step", "fused": "step", "Fused": "step",
                 "runtime": "runtime", "graph": "step", "arithmetic": "arith", "FP8 KV": "arith",
                 "all-reduce": "step", "prefill": "sched", "Prefix": "sched", "Split-KV": "kernels"}
    out = []
    for r in accounting.open_gaps(rows):
        for idea in ideas.get(r["phase"], []):
            if idea in closed or any(o["lever"] == idea for o in out):
                continue
            lane = next((v for k, v in lane_hint.items() if k in idea), accounting.LANE_OF.get(r["phase"], "step"))
            out.append({"lever": idea, "lane": lane, "phase": r["phase"], "regime": r["regime"],
                        "est_gain_pct": round(min(60.0, 40 + 40 * _h(idea)) * (0.7 ** round_no), 1),
                        "evidence": f"time accounting: {r['phase']} gap {r['gap_ms']:.3f} ms in {r['regime']} (mock)"})
    if not out:  # every idea for the open gaps is used up: a second-order idea per open phase
        for r in accounting.open_gaps(rows)[:3]:
            idea = f"{r['phase']}: second-pass rewrite (round {round_no})"
            if idea not in closed:
                out.append({"lever": idea, "lane": accounting.LANE_OF.get(r["phase"], "step"), "phase": r["phase"],
                            "regime": r["regime"], "est_gain_pct": 20.0, "evidence": "plateau: fresh pass (mock)"})
    return out


def sim_usd(spec: RunSpec, minutes: float) -> float:
    return round(minutes / 60 * GPUS[spec.hardware.gpu]["usd_per_h"] * spec.hardware.count, 2)
