"""MoE expert microbench on one H200: Inkling-2-Mini's and DeepSeek-V4.1-Flash's routed-expert GEMMs at their prefill
shapes, the kernels around them, Humming tile variants, and the tensor-core ceiling per wgmma shape (docs/moe_experts.md).

Runs inside the engine image (infra/launcher/resin_app.py image: humming-kernels 0.1.19, Triton, resin_models_cuda).
Every timing is the median of CUDA-event windows after warm-up; every variant's output is compared bit for bit with
the configuration the engine runs now, and the expert chain with an FP32 reference.

    python kar/bench/moe_experts_bench.py OUT.json   (in the container; kar/bench/moe_experts_job.py launches it)
"""
from __future__ import annotations

import json
import os
import statistics
import sys
import time
import traceback
from types import SimpleNamespace

import torch

REPS, WARM = 20, 3
INKLING = dict(hidden=2304, intermediate=1152, experts=128, top_k=8, gate_cap=4.0, up_cap=25.0)
# DeepSeek-V4.1-Flash on one EP4 rank (docs/lane_km_moe_hopper.md: 96 of 384 experts per GPU, top 6): w13 [4608, 5120],
# w2 [5120, 2304], MXFP4 weights, FP8 activations with one FP32 scale per 128.
DEEPSEEK = dict(hidden=5120, intermediate=2304, local_experts=96, top_k=6)


def timed(fn, reps=REPS, warm=WARM) -> dict:
    for _ in range(warm):
        fn()
    torch.cuda.synchronize()
    out = []
    for _ in range(reps):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        fn()
        b.record()
        b.synchronize()
        out.append(a.elapsed_time(b) * 1e3)
    return {"us_median": round(statistics.median(out), 2), "us_min": round(min(out), 2), "reps": reps}


def guard(name, results, fn):
    t = time.time()
    try:
        results[name] = fn()
    except Exception as e:  # noqa: BLE001 - one part failing must not cost the others
        results[name] = {"error": f"{type(e).__name__}: {e}"[:2000], "trace": traceback.format_exc()[-3000:]}
    results.setdefault("_seconds", {})[name] = round(time.time() - t, 1)
    print(f"[bench] {name}: {json.dumps(results[name])[:400]}", flush=True)


def routes(tokens, experts, top_k, seed):
    g = torch.Generator(device="cuda").manual_seed(seed)
    ids = torch.rand(tokens, experts, device="cuda", generator=g).argsort(-1)[:, :top_k].to(torch.int32).contiguous()
    weights = torch.rand(tokens, top_k, device="cuda", generator=g)
    return ids, weights


# ---- Inkling ---------------------------------------------------------------------------------------------------------
def inkling_module(mode="nvfp4"):
    from resin_models_cuda.inkling2.experts import Inkling2Experts

    config = SimpleNamespace(hidden_size=INKLING["hidden"], intermediate_size=INKLING["intermediate"],
                             num_routed_experts=INKLING["experts"], mlp_gate_softcap=INKLING["gate_cap"],
                             mlp_up_softcap=INKLING["up_cap"])
    module = Inkling2Experts(config, precision={"w13": mode, "w2": mode}, expert_backend="humming",
                             batch_invariant=False).cuda()
    torch.manual_seed(7)
    for name in ("w13", "w2"):
        weight, scale = getattr(module, name + "_weight"), getattr(module, name + "_weight_scale")
        if mode == "nvfp4":
            weight.random_(0, 256)
            scale.copy_(torch.empty(scale.shape, device="cuda").uniform_(0.0625, 1))
            getattr(module, name + "_weight_amax").uniform_(0.5, 1)
            getattr(module, name + "_weight_outer_scale_denominator").fill_(16)
        else:
            weight.copy_(torch.randn(weight.shape, device="cuda").to(weight.dtype))
            scale.random_(121, 126)
    module.reference_weights = {n: getattr(module, n + "_weight").clone() for n in ("w13", "w2")}
    module.reference_scales = {n: getattr(module, n + "_weight_scale").clone() for n in ("w13", "w2")}
    module.reference_global = {n: (getattr(module, n + "_weight_amax") / getattr(
        module, n + "_weight_outer_scale_denominator")).clone() for n in ("w13", "w2")} if mode == "nvfp4" else None
    module.prepare()
    return module


def inkling_chain(tokens: int, mode="nvfp4") -> dict:
    """Each kernel of the expert chain at `tokens` x top 8 over 128 experts, the paired activation against the current
    one (bits), and the whole chain's output with the paired activation against without it (bits)."""
    from resin_models_cuda import humming_moe
    from resin_models_cuda.inkling2 import expert_humming as eh

    module = inkling_module(mode)
    H, I, K = INKLING["hidden"], INKLING["intermediate"], INKLING["top_k"]
    g = torch.Generator(device="cuda").manual_seed(tokens)
    hidden = torch.randn(tokens, H, device="cuda", generator=g).bfloat16()
    ids, weights = routes(tokens, INKLING["experts"], K, tokens)
    n = tokens * K
    w13, w2 = module.humming["w13"], module.humming["w2"]
    valid = humming_moe.valid_shape_m(n, module.expert_count, module.num_experts)
    flat = ids.contiguous()

    def align(gemm):
        return humming_moe.moe_align_block_size(flat, gemm.block_size(valid), module.num_experts,
                                                module.humming_expert_map, module.expert_count)

    a13, a2 = align(w13), align(w2)
    gate_up = hidden.new_empty((n, 2 * I))
    act = hidden.new_empty((n, I))
    down = hidden.new_empty((n, H))
    out = hidden.new_empty((tokens, H), dtype=torch.float32)
    wts = weights.float().contiguous()
    res = {"tokens": tokens, "routes": n, "mode": mode, "valid_rows": valid,
           "w13_entry": [e for e in w13.tuning if e[0] < valid <= e[1]], "w2_entry": [e for e in w2.tuning
                                                                                    if e[0] < valid <= e[1]]}
    res["align"] = timed(lambda: align(w13))
    res["w13"] = timed(lambda: w13(hidden, gate_up, a13, top_k=K, valid_rows=valid))
    acts = {}
    for flag in ("0", "1"):
        os.environ[eh.PAIRED_ACTIVATE] = flag
        res["activate_" + ("paired" if flag == "1" else "current")] = timed(
            lambda: eh.activate_routes(gate_up, flat, wts, act, module.expert_start, module.expert_count,
                                       module.gate_cap, module.up_cap))
        acts[flag] = act.clone()
    res["activate_same_bits"] = bool(torch.equal(acts["0"].view(torch.int16), acts["1"].view(torch.int16)))
    res["w2"] = timed(lambda: w2(act, down, a2, top_k=1, valid_rows=valid))
    res["combine"] = timed(lambda: eh._combine_routes[(tokens, (H + 511) // 512)](
        down, flat, out, module.expert_start, module.expert_count, H, K, 512))
    whole = {}
    for flag in ("0", "1"):
        os.environ[eh.PAIRED_ACTIVATE] = flag
        res["module_" + ("paired" if flag == "1" else "current")] = timed(lambda: module(hidden, ids, weights))
        whole[flag] = module(hidden, ids, weights)
    os.environ[eh.PAIRED_ACTIVATE] = "0"
    res["module_same_bits"] = bool(torch.equal(whole["0"], whole["1"]))
    flops = 2 * n * (H * 2 * I + I * H)
    res["gemm_tflops"] = round(flops / ((res["w13"]["us_median"] + res["w2"]["us_median"]) * 1e-6) / 1e12, 1)
    res["activate_bytes"] = n * (2 * I * 2 + I * 2)
    for k in ("activate_current", "activate_paired"):
        res[k]["tb_per_s"] = round(res["activate_bytes"] / (res[k]["us_median"] * 1e-6) / 1e12, 2)
    if tokens <= 2048:
        res["reference"] = inkling_reference(module, hidden, ids, weights, whole["1"], mode)
    return res


def inkling_reference(module, hidden, ids, weights, actual, mode) -> dict:
    """FP32 experts from the checkpoint tensors (the test suite's reference), against the engine's output."""
    sys.path.insert(0, os.environ.get("MOE_BENCH_TESTS", "/opt/moe_bench/tests"))
    from _inkling2_expert_reference import expert_reference

    module._reference_weights, module._reference_scales = module.reference_weights, module.reference_scales
    expected, _ = expert_reference(module, hidden, ids, weights, route_scale=True)
    err = (actual.float() - expected.float())
    return {"relative_l2": float(err.norm() / expected.float().norm()), "max_abs": float(err.abs().max()),
            "expected_max_abs": float(expected.float().abs().max())}


def humming_variants(tokens: int, gemm_name: str = "w13", mode="nvfp4") -> dict:
    """The engine's Humming GEMM at Inkling's shape under other M blocks than the heuristic's: time and bits."""
    from humming.forward import humming_forward
    from humming.kernel.humming import HummingKernel
    from resin_models_cuda import humming_moe

    module = inkling_module(mode)
    H, I, K = INKLING["hidden"], INKLING["intermediate"], INKLING["top_k"]
    g = torch.Generator(device="cuda").manual_seed(tokens)
    n = tokens * K
    gemm = module.humming[gemm_name]
    inputs = torch.randn(tokens if gemm_name == "w13" else n, H if gemm_name == "w13" else I, device="cuda",
                         generator=g).bfloat16()
    top_k = K if gemm_name == "w13" else 1
    ids, _ = routes(tokens, INKLING["experts"], K, tokens)
    valid = humming_moe.valid_shape_m(n, module.expert_count, module.num_experts)
    base = next(e for e in gemm.tuning if e[0] < valid <= e[1])[2]
    out_n = 2 * I if gemm_name == "w13" else H
    res = {"heuristic": base, "valid_rows": valid, "variants": []}
    ref = None
    for bm in [base["block_shape"][0], 64, 96, 128, 176, 192, 256]:
        cfg = json.loads(json.dumps(base))
        cfg["block_shape"][0] = bm
        if "warp_shape" in cfg and cfg["warp_shape"][0] == base["block_shape"][0]:
            cfg["warp_shape"][0] = bm
        row = {"block_m": bm, "config": cfg}
        try:
            tuning = json.dumps([[0, 1 << 30, cfg]])
            HummingKernel.prepare_kernels(gemm.config.to_str(), gemm.compute_config, tuning, inputs.device)
            align = humming_moe.moe_align_block_size(ids.contiguous(), bm, module.num_experts,
                                                     module.humming_expert_map, module.expert_count)
            outputs = inputs.new_empty((n, out_n))

            def run():
                humming_forward(gemm.config, inputs=inputs, weight=gemm.weight, weight_scale=gemm.weight_scale,
                                weight_scale_2=gemm.weight_scale_2, outputs=outputs, locks=gemm.locks,
                                sorted_ids=align[0], expert_ids=align[1], num_tokens_padded=align[2], top_k=top_k,
                                valid_shape_m=valid, compute_config=gemm.compute_config, tuning_config=tuning)
            row.update(timed(run))
            run()
            if ref is None:
                ref = outputs.clone()
            row["same_bits_as_heuristic"] = bool(torch.equal(outputs.view(torch.int16), ref.view(torch.int16)))
            flops = 2 * n * out_n * (H if gemm_name == "w13" else I)
            row["tflops"] = round(flops / (row["us_median"] * 1e-6) / 1e12, 1)
        except Exception as e:  # noqa: BLE001
            row["error"] = f"{type(e).__name__}: {e}"[:600]
        res["variants"].append(row)
        print(f"[bench] {gemm_name} block_m {bm}: {json.dumps({k: v for k, v in row.items() if k != 'config'})[:300]}",
              flush=True)
    return res


def wgmma_ceiling() -> dict:
    """Tensor-core throughput of one wgmma shape issued back to back (Humming's tops_bench: register operand, 2 CTAs
    x 2 warpgroups per SM), BF16 at 88/176/256 tokens and FP8 at 88/256."""
    from humming.kernel.tops_bench import TopsBenchKernel

    out = []
    for ab, k in (("bf16", 16), ("e4m3", 32)):
        for n_tok in ((88, 128, 176, 256) if ab == "bf16" else (88, 128, 256)):
            row = {"ab": ab, "tokens_n": n_tok, "k": k}
            for m, n in ((n_tok, 64), (64, n_tok)):
                try:
                    kern = TopsBenchKernel(mma_type="wgmma", mma_shape_m=m, mma_shape_n=n, mma_shape_k=k,
                                           ab_dtype=ab, cd_dtype="f32", repeat_count=4096, unroll_count=8)
                    t = timed(kern, reps=10, warm=2)
                    ops = kern.ops_per_call * 4096
                    row.update({"m": m, "n": n, **t, "tflops": round(ops / (t["us_median"] * 1e-6) / 1e12, 1)})
                    break
                except Exception as e:  # noqa: BLE001
                    row.setdefault("errors", []).append(f"m{m} n{n}: {type(e).__name__}: {e}"[:300])
            out.append(row)
            print(f"[bench] wgmma {row}", flush=True)
    return {"shapes": out}


# ---- DeepSeek --------------------------------------------------------------------------------------------------------
def deepseek_gemms(node_tokens: int) -> dict:
    """One EP4 rank's w13 and w2 at a prompt step of `node_tokens` (its share of the routes: node_tokens x 6 / 4),
    MXFP4 weights and FP8 activations as the engine runs them (HummingExpertGemm, mxfp4, fp8_group128)."""
    from resin_models_cuda import humming_moe

    H, I, E, K = DEEPSEEK["hidden"], DEEPSEEK["intermediate"], DEEPSEEK["local_experts"], DEEPSEEK["top_k"]
    rows = node_tokens // 4  # each rank's share of the routes, as rows of top 6 local experts
    torch.manual_seed(11)
    gemms = {}
    for name, (n, k, stacks) in {"w13": (2 * I, H, [I, I]), "w2": (H, I, None)}.items():
        weight = torch.randint(0, 256, (E, n, k // 2), device="cuda", dtype=torch.uint8)
        scale = torch.randint(118, 126, (E, n, k // 32), device="cuda", dtype=torch.uint8)
        gemms[name] = humming_moe.HummingExpertGemm(weight, scale, weight_format="mxfp4", input_format="fp8_group128",
                                                    shape_n_stacks=stacks, batch_invariant=True, stream_k=False)
    ids, _ = routes(rows, E, K, node_tokens)
    n_routes = rows * K
    expert_map = humming_moe.local_expert_map(E, 0, E, "cuda")
    valid = humming_moe.valid_shape_m(n_routes, E, E)
    res = {"node_tokens": node_tokens, "routes": n_routes, "valid_rows": valid}
    g = torch.Generator(device="cuda").manual_seed(3)
    for name, gemm in gemms.items():
        width = H if name == "w13" else I
        x = (torch.randn(rows if name == "w13" else n_routes, width, device="cuda", generator=g)).to(torch.float8_e4m3fn)
        xs = torch.rand(x.shape[0], width // 128, device="cuda", generator=g) + 0.5
        align = humming_moe.moe_align_block_size(ids.contiguous(), gemm.block_size(valid), E, expert_map, E)
        out = torch.empty(n_routes, gemm.shape_n, device="cuda", dtype=torch.bfloat16)
        t = timed(lambda: gemm(x, out, align, top_k=K if name == "w13" else 1, valid_rows=valid, input_scale=xs))
        flops = 2 * n_routes * gemm.shape_n * width
        weight_bytes = E * gemm.shape_n * width // 2
        res[name] = {**t, "entry": [e for e in gemm.tuning if e[0] < valid <= e[1]],
                     "tflops": round(flops / (t["us_median"] * 1e-6) / 1e12, 1),
                     "weight_gb_per_s": round(weight_bytes / (t["us_median"] * 1e-6) / 1e9, 1),
                     "fp8_compute_floor_us": round(flops / 1979e12 * 1e6, 1),
                     "weight_floor_us": round(weight_bytes / 4.8e12 * 1e6, 1)}
    return res


def validate(spec: dict) -> dict:
    """Measured M-block winners as a tuning table (ARC_MOE_TUNING_TABLE, resin_models_cuda.moe_tuning) on Inkling's
    experts: the whole expert chain with the table against without it, and with the paired activation, bits and time.
    spec: {gemm: {config, lower, upper, us, heuristic_us, finding}} from a sweep (humming_variants)."""
    from importlib.metadata import version

    from resin_models_cuda.inkling2 import expert_humming as eh

    os.environ.pop("ARC_MOE_TUNING_TABLE", None)
    os.environ[eh.PAIRED_ACTIVATE] = "0"
    base = inkling_module()
    layers = {g: base.humming[g].config.to_str() for g in ("w13", "w2")}
    table = {"schema": 1, "device": torch.cuda.get_device_name(), "humming": version("humming-kernels"),
             "entries": [{"gemm": g, "layer": layers[g], "batch_invariant": False, **s} for g, s in spec.items()]}
    path = "/tmp/moe_tuning_table.json"
    with open(path, "w") as fh:
        json.dump(table, fh, indent=1)
    os.environ["ARC_MOE_TUNING_TABLE"] = path
    tuned = inkling_module()
    os.environ.pop("ARC_MOE_TUNING_TABLE", None)
    res = {"table": table, "applied": {g: getattr(tuned.humming[g].tuning_applied, "entries", None)
                                       for g in ("w13", "w2")}}
    for tokens in (2048, 8192):
        g = torch.Generator(device="cuda").manual_seed(tokens)
        hidden = torch.randn(tokens, INKLING["hidden"], device="cuda", generator=g).bfloat16()
        ids, weights = routes(tokens, INKLING["experts"], INKLING["top_k"], tokens)
        row, outs = {}, {}
        arms = (("heuristic", base, "0"), ("table", tuned, "0"), ("heuristic_paired", base, "1"),
                ("table_paired", tuned, "1"))
        samples = {name: [] for name, _, _ in arms}
        for _ in range(6):  # rounds over the arms in turn, so drift in clocks hits every arm alike
            for name, module, flag in arms:
                os.environ[eh.PAIRED_ACTIVATE] = flag
                t = timed(lambda: module(hidden, ids, weights), reps=10, warm=2)
                samples[name].append(t["us_median"])
        for name, module, flag in arms:
            os.environ[eh.PAIRED_ACTIVATE] = flag
            outs[name] = module(hidden, ids, weights)
            row[name] = {"us_median_of_rounds": round(statistics.median(samples[name]), 2), "rounds": samples[name]}
        os.environ[eh.PAIRED_ACTIVATE] = "0"
        row["same_bits"] = {k: bool(torch.equal(outs["heuristic"], v)) for k, v in outs.items()}
        res[f"tokens_{tokens}"] = row
        print(f"[bench] validate {tokens}: {json.dumps(row)[:400]}", flush=True)
    return res


def main():
    out_path = sys.argv[1] if len(sys.argv) > 1 else "/tmp/moe_experts_bench.json"
    if len(sys.argv) > 3 and sys.argv[2] == "--validate":
        from importlib.metadata import version

        results = {"device": torch.cuda.get_device_name(), "humming": version("humming-kernels"),
                   "t": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
        guard("validate", results, lambda: validate(json.loads(sys.argv[3])))
        with open(out_path, "w") as fh:
            json.dump(results, fh, indent=1, default=str)
        return results
    from importlib.metadata import version

    results: dict = {"device": torch.cuda.get_device_name(), "torch": torch.__version__,
                     "humming": version("humming-kernels"), "triton": version("triton"),
                     "t": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    guard("inkling_8192", results, lambda: inkling_chain(8192))
    guard("inkling_2048", results, lambda: inkling_chain(2048))
    guard("inkling_8192_mxfp8", results, lambda: inkling_chain(8192, "mxfp8"))
    guard("deepseek_4096", results, lambda: deepseek_gemms(4096))
    guard("deepseek_8192", results, lambda: deepseek_gemms(8192))
    guard("wgmma_ceiling", results, wgmma_ceiling)
    guard("inkling_w13_variants_8192", results, lambda: humming_variants(8192, "w13"))
    guard("inkling_w2_variants_8192", results, lambda: humming_variants(8192, "w2"))
    with open(out_path, "w") as fh:
        json.dump(results, fh, indent=1, default=str)
    print(f"[bench] wrote {out_path}", flush=True)
    return results


if __name__ == "__main__":
    with torch.inference_mode():
        main()
