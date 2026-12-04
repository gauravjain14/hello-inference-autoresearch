"""The block-32 FP8 projections above 64 rows: cast-once FP8 MMA (RESIN_M_FP8_MANY_ROWS) against the BF16-copy path
(_dequant_path), at DeepSeek-V4.1-Flash's dense projection shapes (run 1204-060603's traced site block32_fp8_projection)
and row counts 16 to 4,096. Per call: median time over CUDA-graph replays, and the error of each path against an FP64
reference of the same block-32 math (the checkpoint's activation cast, exact e4m3 x UE8M0 values).

    python k3_many_rows_bench.py OUT.json

Bits: at every row count the cast-once path is compared with the swap-AB kernel run on the same config with the cast
inside every CTA (PREQUANT off): the same codes, scales and order, so the same bits are expected.
"""
from __future__ import annotations

import json
import os
import sys
import time

import torch

# the dense projections per decode step at 16 users (traced: weight [G, N, K], calls per step)
SHAPES = [(4608, 5120, 1, 43), (5120, 2304, 1, 43), (1792, 5120, 1, 34), (1024, 4096, 8, 34), (5120, 8192, 1, 34),
          (32768, 1280, 1, 28), (36864, 1280, 1, 6), (25600, 6144, 1, 2), (512, 5120, 1, 1.3), (5120, 15360, 1, 1),
          (1536, 5120, 1, 0.6)]
ROWS = [16, 32, 64, 96, 128, 192, 256, 512, 1024, 4096]
HUMMING_ROWS = (16, 32, 96, 192, 512, 4096)  # vLLM's Humming paths (each row count may JIT-compile its own config)


def _weights(n, k, g, device, gen):
    w = (torch.randn(g, n, k, generator=gen, device=device) * 0.5).clamp(-448, 448).to(torch.float8_e4m3fn)
    e = torch.randint(117, 125, (g, (n + 31) // 32, k // 32), generator=gen, device=device, dtype=torch.int32)
    return w, e.to(torch.uint8)


def _reference(x, w, e):
    """FP64: act_quant(x) per row and 32 K (UE8M0 scale 2^ceil(log2(max(amax,1e-4)/448)), e4m3 RNE) times the exact
    weight values."""
    m, g, k = x.shape
    xt = x.double().reshape(m, g, k // 32, 32)
    amax = xt.abs().amax(-1).clamp_min(1e-4)
    s = torch.exp2(torch.ceil(torch.log2(amax / 448.0)))
    q = (xt / s[..., None]).clamp(-448, 448).float().to(torch.float8_e4m3fn).double() * s[..., None]
    sw = torch.exp2(e.double() - 127.0).repeat_interleave(32, 1)[:, : w.shape[1]].repeat_interleave(32, 2)
    wv = w.double() * sw
    return torch.einsum("mgk,gnk->mgn", q.reshape(m, g, k), wv)


def _humming_dense(w2d, e2d, act: str):
    """vLLM v0.33's dense FP8 linear for this model on Hopper (HummingMxfp8LinearKernel,
    model_executor/kernels/linear/mxfp8/humming.py, through layers/quantization/utils/humming/linear.py): the e4m3
    weight with one UE8M0 scale per row and 32 K (the checkpoint's 32 x 32 block scales repeated over their 32 rows,
    no loss), Humming's dense GEMM. act "mxfp8": inputs cast to e4m3 with per-32 UE8M0 scales inside Humming
    (kMxfp8Dynamic, vLLM's choice); "bf16": BF16 inputs (W8A16). Returns a callable x [m, K] BF16 -> [m, N] BF16."""
    import json

    from humming import dtypes
    from humming.config import InputQuantizationMode
    from humming.forward import humming_forward
    from humming.schema import BaseWeightSchema, HummingInputSchema
    from humming.transform import prepare_and_transform_humming_tensors

    n, k = w2d.shape
    scale = e2d.repeat_interleave(32, 0)[:n].contiguous().view(torch.float8_e8m0fnu)
    tensors = {"weight": w2d.contiguous().view(torch.uint8).view(torch.int32), "weight_scale": scale}
    qc = {"quant_method": "humming", "dtype": "float8e4m3", "scale_dtype": "float8e8m0", "group_size": 32,
          "weight_scale_type": "group"}
    ws, tensors = BaseWeightSchema.from_config(qc).convert_humming(
        tensors=tensors, shape_n_stacks=[n], shape_k_stacks=[k], param_dtype=torch.bfloat16)
    ins = (HummingInputSchema(a_dtype=dtypes.float8e4m3, input_scale_group_size=32,
                              input_scale_dtype=dtypes.float8e8m0, input_quant_mode=InputQuantizationMode.DynamicGroup)
           if act == "mxfp8" else HummingInputSchema())
    config, prep = prepare_and_transform_humming_tensors(
        tensors=tensors, shape_n=n, shape_k=k, weight_schema=ws, input_schema=ins, pad_n_to_multiple=256,
        pad_k_to_multiple=128, has_bias=False, torch_dtype=torch.bfloat16, device=w2d.device)
    compute = json.dumps({"use_batch_invariant": False, "use_f16_accum": False, "gemm_type": "dense"})
    sms = torch.cuda.get_device_properties(w2d.device).multi_processor_count
    locks = torch.zeros(sms * 8, dtype=torch.int32, device=w2d.device)

    def fn(x):
        return humming_forward(config, inputs=x, weight=prep["weight"], weight_scale=prep.get("weight_scale"),
                               weight_scale_2=prep.get("weight_scale_2"), locks=locks, compute_config=compute)
    return fn


def _time(fn, reps=20):
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fn()
    ts = []
    for _ in range(reps):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        g.replay()
        b.record()
        torch.cuda.synchronize()
        ts.append(a.elapsed_time(b) * 1e3)
    return sorted(ts)[len(ts) // 2]


def main(out: str) -> None:
    os.environ["RESIN_M_FP8_MANY_ROWS"] = "1"
    os.environ.setdefault("RESIN_M_FP8_MANY_ROWS_MAX", "1000000")  # every row count here, to find the crossover
    from resin_models_cuda.deepseek_v41.sm90 import k3_fp8_gemm as k3
    device = torch.device("cuda")
    gen = torch.Generator(device=device).manual_seed(0)
    res = {"device": torch.cuda.get_device_name(), "shapes": [], "rows": ROWS}
    humming: dict = {}
    for n, k, g, calls in SHAPES:
        w, e = _weights(n, k, g, device, gen)
        gemm = k3.Fp8Block32Gemm(w if g > 1 else w[0], e if g > 1 else e[0])
        row = {"n": n, "k": k, "groups": g, "calls_per_step_16u": calls, "by_rows": {}}
        for m in ROWS:
            x = torch.randn(m, g, k, generator=gen, device=device, dtype=torch.bfloat16) if g > 1 else \
                torch.randn(m, k, generator=gen, device=device, dtype=torch.bfloat16)
            xi = x.reshape(m, g, k)
            ref = _reference(xi, w, e) if m * n * k * g <= 4096 * 8192 * 8192 else None
            got = {}
            many = k3.many_rows_plan(m, n, k, g, gemm.num_sms)
            dq = k3.Block32Config(128, 128, 1, 1, 8, 3, dequant=True)
            plans = {"current": k3.plan(m, n, k, g, gemm.num_sms) if m <= k3.SWAP_AB_MAX_ROWS else dq,
                     "dequant": dq, "cast_once": many,
                     "cast_in_cta": many._replace(quant_once=False)}
            for name, cfg in plans.items():
                try:
                    y = gemm(x, config=cfg)
                    entry = {"us": round(_time(lambda: gemm(x, config=cfg)), 2)}
                    if ref is not None:
                        d = (y.reshape(m, g, n).double() - ref)
                        entry["max_rel"] = float((d.abs().max() / ref.abs().max().clamp_min(1e-30)).item())
                        entry["rms_rel"] = float((d.pow(2).mean().sqrt() / ref.pow(2).mean().sqrt().clamp_min(1e-30)).item())
                    got[name] = (entry, y)
                except Exception as ex:  # noqa: BLE001
                    got[name] = ({"error": f"{type(ex).__name__}: {ex}"[:300]}, None)
            for act in (("mxfp8", "bf16") if m in HUMMING_ROWS else ()):  # vLLM's dense path (per group for O-A)
                name = f"vllm_humming_{act}"
                try:
                    fns = humming.setdefault((n, k, g, act), [_humming_dense(w[i], e[i], act) for i in range(g)])

                    def call(fns=fns):
                        return torch.stack([f(xi[:, i, :].contiguous()) for i, f in enumerate(fns)], 1)
                    y = call()
                    entry = {"us": round(_time(call), 2)}
                    if ref is not None:
                        d = (y.reshape(m, g, n).double() - ref)
                        entry["max_rel"] = float((d.abs().max() / ref.abs().max().clamp_min(1e-30)).item())
                        entry["rms_rel"] = float((d.pow(2).mean().sqrt() / ref.pow(2).mean().sqrt().clamp_min(1e-30)).item())
                    got[name] = (entry, None)
                except Exception as ex:  # noqa: BLE001
                    got[name] = ({"error": f"{type(ex).__name__}: {ex}"[:300]}, None)
            bits = None
            if got.get("cast_once", (0, None))[1] is not None and got.get("cast_in_cta", (0, None))[1] is not None:
                bits = bool(torch.equal(got["cast_once"][1], got["cast_in_cta"][1]))
            row["by_rows"][m] = {**{k_: v[0] for k_, v in got.items()}, "cast_once_equals_cast_in_cta": bits,
                                 "cast_once_config": many._asdict()}
            print(n, k, g, m, {k_: v[0].get("us") for k_, v in got.items()}, "bits", bits, flush=True)
        res["shapes"].append(row)
        humming.clear()
        del w, e, gemm
        torch.cuda.empty_cache()
    # per decode step at 16 users (96 rows) and 32 users (192 rows): the dense projections' sum
    for m in (96, 192, 16, 32):
        for path in ("dequant", "cast_once", "current", "vllm_humming_mxfp8", "vllm_humming_bf16"):
            tot = sum(r["calls_per_step_16u"] * (r["by_rows"][m].get(path) or {}).get("us", 0.0) for r in res["shapes"])
            res[f"step_ms_{path}_{m}rows"] = round(tot / 1e3, 3)
    json.dump(res, open(out, "w"), indent=1)
    print({k_: v for k_, v in res.items() if k_.startswith("step_ms")})
    try:
        res["hc"] = hc_bench()
    except Exception as ex:  # noqa: BLE001 - the GEMM numbers above are kept whatever happens here
        res["hc"] = {"error": f"{type(ex).__name__}: {ex}"[:500]}
    json.dump(res, open(out, "w"), indent=1)


HC_ROWS_LIST = [6, 16, 17, 32, 64, 96, 128, 192, 256]


def hc_bench() -> dict:
    """Lever 2 (hyper-connections above 16 rows): lane_m.hc_transition per call (one transition, CUDA graph) at 6-256
    rows, the current kernels against variants of the tiled kernel A (rows per program) and the per-row kernel A at
    every row count; each variant's outputs against the current ones (bits) and the fp64 reference (test_lane_m_gpu)."""
    sys.path.insert(0, "/opt/moe_bench/tests")
    import test_lane_m_gpu as T
    from resin_models_cuda.deepseek_v41 import lane_m as M

    base = {"HC_ROWS": M.HC_ROWS, "HC_BLOCK_R": M.HC_BLOCK_R, "HC_BLOCK_D": M.HC_BLOCK_D, "HC_PRECISION": M.HC_PRECISION}
    variants = {"current": {}, "tiled_r32": {"HC_ROWS": 0, "HC_BLOCK_R": 32}, "tiled_r64": {"HC_ROWS": 0, "HC_BLOCK_R": 64},
                "tiled_r8": {"HC_ROWS": 0, "HC_BLOCK_R": 8}, "rows_kernel": {"HC_ROWS": 4096},
                "tiled_r16_d128": {"HC_ROWS": 0, "HC_BLOCK_D": 128},
                "tiled_tf32": {"HC_ROWS": 0, "HC_PRECISION": "tf32"},
                "tiled_tf32_r32": {"HC_ROWS": 0, "HC_PRECISION": "tf32", "HC_BLOCK_R": 32},
                "tiled_tf32_r64": {"HC_ROWS": 0, "HC_PRECISION": "tf32", "HC_BLOCK_R": 64}}
    out = {"rows": HC_ROWS_LIST, "by_rows": {}}
    for rows in HC_ROWS_LIST:
        inputs = T.hc_inputs(rows, seed=rows)
        ref = T.reference64(*inputs)
        row = {}
        cur = None
        for name, over in variants.items():
            for k_, v in {**base, **over}.items():
                setattr(M, k_, v)
            try:
                def call():
                    return M.hc_transition(*inputs, norm_eps=T.NORM_EPS, hc_eps=T.HC_EPS, iters=T.ITERS)
                got = call()
                graph, _ = T._graph(call)
                us = T._time(graph)
                entry = {"us": round(us, 2), "value_rel_l2": float(T.rel_l2(got[0], ref[0]))}
                if cur is None:
                    cur = got
                entry["same_bits_as_current"] = all(torch.equal(a, b) for a, b in zip(got, cur))
                row[name] = entry
            except Exception as ex:  # noqa: BLE001
                row[name] = {"error": f"{type(ex).__name__}: {ex}"[:300]}
        for k_, v in base.items():
            setattr(M, k_, v)
        out["by_rows"][rows] = row
        print("hc", rows, {k_: v.get("us") for k_, v in row.items()}, flush=True)
    # per decode step: 84 transitions (2 per layer, 42 layers incl. draft)
    for rows in (96, 192):
        out[f"step_ms_at_{rows}_rows"] = {k_: round(84 * v["us"] / 1e3, 3) for k_, v in out["by_rows"][rows].items()
                                         if "us" in v}
    return out


SWITCHES = ("0", "1", "1v", "1vc", "1vo", "1vco")


def engine_switches(out: str) -> None:
    """The engine's own switched paths as they ship (RESIN_M_FP8_HUMMING through Fp8Block32Gemm, RESIN_M_HC_TF32
    through lane_m.hc_transition) against the default paths: per call at 16, 96 and 192 rows, and per decode step."""
    from resin_models_cuda.deepseek_v41 import lane_m
    from resin_models_cuda.deepseek_v41.sm90 import k3_fp8_gemm as k3
    device = torch.device("cuda")
    gen = torch.Generator(device=device).manual_seed(1)
    res = {"device": torch.cuda.get_device_name(), "dense": [], "hc": {}}
    for n, k, g, calls in SHAPES:
        row = {"n": n, "k": k, "groups": g, "calls": calls, "by_rows": {}}
        w, e = _weights(n, k, g, device, gen)
        # off; on (batch-invariant); stream-K; stream-K + the K<2048 row cap; ordered stream-K (+ the cap)
        for switch in SWITCHES:
            os.environ["RESIN_M_FP8_HUMMING"] = switch[0]
            os.environ["RESIN_M_FP8_HUMMING_INVARIANT"] = "0" if switch.startswith("1v") else "1"
            os.environ["RESIN_M_FP8_HUMMING_MAX_ROWS"] = "512" if "c" in switch else "0"
            os.environ["RESIN_M_FP8_HUMMING_ORDERED"] = "1" if switch.endswith("o") else "0"
            lane_m.flag.cache_clear()
            gemm = k3.Fp8Block32Gemm(w.clone() if g > 1 else w[0].clone(), e if g > 1 else e[0])
            for m in (16, 96, 192, 4096):
                x = torch.randn(m, g, k, generator=gen, device=device, dtype=torch.bfloat16) if g > 1 else \
                    torch.randn(m, k, generator=gen, device=device, dtype=torch.bfloat16)
                row["by_rows"].setdefault(m, {})[f"humming_{switch}"] = round(_time(lambda: gemm(x)), 2)
            del gemm
        res["dense"].append(row)
        print("engine dense", n, k, g, row["by_rows"], flush=True)
    for m in (16, 96, 192, 4096):
        for sw in SWITCHES:
            res[f"dense_step_ms_{m}rows_humming{sw}"] = round(sum(r["calls"] * r["by_rows"][m][f"humming_{sw}"]
                                                                  for r in res["dense"]) / 1e3, 3)
    for v in ("RESIN_M_FP8_HUMMING", "RESIN_M_FP8_HUMMING_INVARIANT", "RESIN_M_FP8_HUMMING_MAX_ROWS",
              "RESIN_M_FP8_HUMMING_ORDERED"):
        os.environ.pop(v, None)
    lane_m.flag.cache_clear()
    sys.path.insert(0, "/opt/moe_bench/tests")
    import test_lane_m_gpu as T
    for rows in (6, 16, 96, 192):
        inputs = T.hc_inputs(rows, seed=rows)
        for sw in ("0", "1"):
            os.environ["RESIN_M_HC_TF32"] = sw

            def call():
                return lane_m.hc_transition(*inputs, norm_eps=T.NORM_EPS, hc_eps=T.HC_EPS, iters=T.ITERS)
            call()
            graph, _ = T._graph(call)
            res["hc"].setdefault(rows, {})[f"tf32_{sw}"] = round(T._time(graph), 2)
        print("engine hc", rows, res["hc"][rows], flush=True)
    os.environ.pop("RESIN_M_HC_TF32", None)
    for rows in (6, 16, 96, 192):
        for sw in ("0", "1"):
            res["hc"][f"step_ms_{rows}rows_tf32{sw}"] = round(84 * res["hc"][rows][f"tf32_{sw}"] / 1e3, 3)
    json.dump(res, open(out, "w"), indent=1)
    print({k_: v for k_, v in res.items() if "step_ms" in k_}, res["hc"], flush=True)


if __name__ == "__main__":
    t0 = time.time()
    if len(sys.argv) > 2 and sys.argv[2] == "--engine":
        engine_switches(sys.argv[1])
        print(f"done in {time.time() - t0:.0f} s")
        sys.exit(0)
    main(sys.argv[1])
    print(f"done in {time.time() - t0:.0f} s")
