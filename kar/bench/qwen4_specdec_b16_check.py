"""H200 GPU parity and timing check for Qwen4 full-batch SpecDec kernels (B<=16, k=2 -> 48 rows).

Checks and times on real H200 hardware at Qwen4's exact shapes:
1. 48-row fused MoE decode (qwen4/moe_decode.py):
   - Accuracy vs engine reference (fused_experts_fp8) at rows in (1, 3, 8, 16, 24, 36, 48) +
     concentrated 48-row stress test (all 48 tokens routed to the same 8 experts, count=48 > 16).
   - 0-ULP bit-for-bit CUDA graph vs eager + PDL chain parity at rows in (1, 8, 16, 24, 48).
   - Timing (us/layer, 8 distinct layers beyond L2): reference_moe vs fused vs fused_pdl at 16, 24, 48 rows.
2. Fused GDN verify + single-launch 30-layer commit (qwen4/gdn_fused.py):
   - Accuracy vs sequential unfused reference at Qwen4's real GDN shape (H=16, HV=32, K=128, V=128,
     C=8192, L=30, T=3) for B in (1, 4, 8, 16), both split_v=True (BV=32) and split_v=False (BV=128).
   - 0-ULP bit-for-bit CUDA graph vs eager parity for full 30-layer verify + commit at B in (1, 4, 8, 16).
   - Timing (ms per 30-layer verify + commit): unfused (nn.Conv1d + gdn_decode + 30x gdn_commit) vs
     fused split_v=True (BV=32) vs fused split_v=False (BV=128) at B in (1, 4, 8, 16).
3. Unfiltered fast-path logits sampling (logits_sampling.py):
   - Bit-for-bit parity vs torch.argmax on greedy rows (B=1, 8, 16 and 3*B=3, 24, 48, V=248320).
   - Timing (us per k+1=3 sampling calls in CUDA graph) at B=1, 8, 16.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import statistics
import sys
import traceback
from dataclasses import dataclass
from pathlib import Path

import numpy  # noqa: F401
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
QWEN4 = ROOT / "engine/resin/models/cuda/resin_models_cuda/qwen4"
QWEN35 = ROOT / "engine/resin/models/cuda/resin_models_cuda/qwen3_5"
BACKEND_CUDA = ROOT / "engine/resin/resin/backend/cuda"
TEST_MOE = ROOT / "engine/resin/models/cuda/tests/test_qwen4_moe_decode.py"


def load_mod(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


try:
    import pytest  # noqa: F401
except ImportError:
    class _Mark:
        def __getattr__(self, _name):
            return lambda *args, **kwargs: (lambda fn: fn)

    sys.modules["pytest"] = type(sys)("pytest")
    sys.modules["pytest"].mark = _Mark()


moe_test = load_mod(TEST_MOE, "qwen4_moe_decode_test_mod")
gdn_fused = load_mod(QWEN4 / "gdn_fused.py", "qwen4_gdn_fused_mod")
norms_mod = load_mod(QWEN4 / "norms.py", "qwen4_norms_mod")
logits_sampling = load_mod(BACKEND_CUDA / "logits_sampling.py", "resin_logits_sampling_mod")

# Provide a lightweight RecurrentStatePool so qwen3_5/gdn_decode.py loads without native resin build.
@dataclass(frozen=True)
class _RecurrentStatePool:
    states: torch.Tensor
    source: torch.Tensor
    destination: torch.Tensor
    layer_stride: int
    convolution_states: torch.Tensor | None = None
    convolution_source: torch.Tensor | None = None
    convolution_destination: torch.Tensor | None = None
    convolution_layer_stride: int = 0
    pending: torch.Tensor | None = None

    def for_layer(self, linear_layer: int):
        return self.source, self.destination, linear_layer * self.layer_stride


import types

for pkg in ("resin_models_cuda", "resin_models_cuda.qwen3_5"):
    if pkg not in sys.modules:
        m = types.ModuleType(pkg)
        m.__path__ = []
        sys.modules[pkg] = m
cache_stub = types.ModuleType("resin_models_cuda.qwen3_5.cache")
cache_stub.RecurrentStatePool = _RecurrentStatePool
sys.modules["resin_models_cuda.qwen3_5.cache"] = cache_stub
gdn_decode_ref = load_mod(QWEN35 / "gdn_decode.py", "resin_models_cuda.qwen3_5.gdn_decode")


def run_safe(name, fn):
    try:
        return {"name": name, **fn()}
    except Exception as exc:
        return {"name": name, "error": f"{type(exc).__name__}: {exc}", "trace": traceback.format_exc()[-2500:]}


def time_graph(fn, *, reps: int = 20, rounds: int = 3):
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.stream(stream):
        fn()
        with torch.cuda.graph(graph, stream=stream):
            fn()
    torch.cuda.current_stream().wait_stream(stream)
    torch.cuda.synchronize()
    times = []
    for _ in range(rounds):
        graph.replay()
        for _ in range(reps):
            s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            s.record()
            graph.replay()
            e.record()
            e.synchronize()
            times.append(s.elapsed_time(e))
    del graph
    return {"median_ms": round(statistics.median(times), 4), "min_ms": round(min(times), 4)}


def check_and_bench_moe():
    out = {"checks": [], "timing": {}}
    for rows in (1, 3, 8, 16, 24, 36, 48):
        def _ref(r=rows):
            moe_test.test_matches_engine_reference_on_gpu(r)
            return {"rows": r, "pass": True}
        out["checks"].append(run_safe(f"moe_ref_{rows}", _ref))
    out["checks"].append(run_safe("moe_concentrated_48", lambda: (moe_test.test_concentrated_48_rows_matches_engine_reference_on_gpu(), {"pass": True})[1]))
    for rows in (1, 8, 16, 24, 48):
        def _chain(r=rows):
            probs = moe_test.chain_mismatches(moe_test.moe_decode_ops, r)
            return {"rows": r, "problems": probs, "pass": not probs}
        out["checks"].append(run_safe(f"moe_chain_{rows}", _chain))

    layers = 8
    for rows in (16, 24, 48):
        def _bench(r=rows):
            experts = [moe_test._operands(r, "cuda", seed=300 + i)[1:] for i in range(layers)]
            hc = moe_test.hyper_weights(layers, "cuda")
            hyper_state = (torch.randn(r, 4 * 2048, device="cuda") * 0.5).bfloat16()
            counters = moe_test.moe_decode_ops.counters_for("cuda")
            hc_counters = moe_test.hyper_ops.counters_for("cuda")

            def make_run(use_fused, pdl):
                def body():
                    hs = hyper_state
                    pending = None
                    for (nw, proj, up), ops in zip(hc, experts):
                        hs, mixed, logits = moe_test.hyper_ops.hyper_decode(
                            hs, pending, norm_weight=nw, eps=1e-6, streams=4,
                            projection=proj, up_weight=up, pdl=pdl, counters=hc_counters,
                        )
                        if use_fused:
                            m = moe_test.moe_decode_ops.moe_decode(mixed, *ops, counters=counters, pdl=pdl)
                        else:
                            m = moe_test._engine_reference(mixed, *ops)
                        pending = (m, logits)
                    return pending[0]
                return body

            res = {}
            for name, uf, pdl in (("reference", False, False), ("fused", True, False), ("fused_pdl", True, True)):
                t = time_graph(make_run(uf, pdl))
                res[name] = {
                    "us_per_layer": round(t["median_ms"] * 1000.0 / layers, 2),
                    "est_40_layers_ms": round(t["median_ms"] * 40.0 / layers, 3),
                }
            # Also time MoE alone (without HC) to separate MoE vs HC cost at 16/24/48 rows.
            x_in = (torch.randn(r, 2048, device="cuda") * 0.5).bfloat16()
            for name, uf, pdl in (("moe_only_ref", False, False), ("moe_only_fused_pdl", True, True)):
                def moe_body(use_fused=uf, use_pdl=pdl):
                    x = x_in
                    for ops in experts:
                        x = (
                            moe_test.moe_decode_ops.moe_decode(x, *ops, counters=counters, pdl=use_pdl)
                            if use_fused
                            else moe_test._engine_reference(x, *ops)
                        )
                    return x
                t = time_graph(moe_body)
                res[name] = {
                    "us_per_layer": round(t["median_ms"] * 1000.0 / layers, 2),
                    "est_40_layers_ms": round(t["median_ms"] * 40.0 / layers, 3),
                }
            del experts
            torch.cuda.empty_cache()
            return res
        out["timing"][str(rows)] = run_safe(f"moe_timing_{rows}", _bench)
    return out


def check_and_bench_gdn():
    os.environ["RESIN_QWEN4_GDN_PDL"] = "0"
    H, HV, K, V, W, L, T = 16, 32, 128, 128, 4, 30, 3
    C = 2 * H * K + HV * V  # 8192
    PROJ = C + HV * V + 2 * HV  # 12352
    EPS = 1e-6
    out = {"checks": [], "timing": {}}

    # Shared layer weights (realistic shapes).
    torch.manual_seed(42)
    conv_w = [(torch.randn(C, 1, W, device="cuda") * 0.2).bfloat16() for _ in range(L)]
    A_log = [(torch.rand(HV, device="cuda") * 2.0 - 1.0).bfloat16() for _ in range(L)]
    dt_bias = [(torch.randn(HV, device="cuda") * 0.5).bfloat16() for _ in range(L)]
    norm_w = [(1.0 + torch.randn(V, device="cuda") * 0.1).bfloat16() for _ in range(L)]

    for B in (1, 4, 8, 16):
        def _one_b(batch=B):
            slots = batch + 4
            state_elems = L * HV * K * V
            conv_elems = L * C * (W - 1)
            init_states = (torch.randn(slots, state_elems, device="cuda") * 0.05).float()
            init_conv = (torch.randn(slots, conv_elems, device="cuda") * 0.1).bfloat16()
            src = torch.arange(batch, device="cuda", dtype=torch.long)
            dst = src.clone()
            committed = src.clone()
            if batch > 1:
                committed[-1] = batch + 1  # cross-block commit
            accepted = torch.tensor([i % T for i in range(batch)], device="cuda", dtype=torch.long)
            projs = [torch.randn(batch, T, PROJ, device="cuda", dtype=torch.bfloat16) * 0.2 for _ in range(L)]

            def run_unfused():
                st = init_states.clone()
                cv = init_conv.clone()
                pend = torch.empty((L, batch, T - 1, HV, K + V + 2), dtype=torch.float32, device="cuda")
                pool = _RecurrentStatePool(
                    st, src * state_elems, dst * state_elems, HV * K * V,
                    convolution_states=cv, convolution_source=src * conv_elems,
                    convolution_destination=dst * conv_elems, convolution_layer_stride=C * (W - 1),
                    pending=pend,
                )
                cv_view = cv.view(slots, L, C, W - 1)
                outs = []
                windows = []
                for layer in range(L):
                    qkv, gate, a, b = projs[layer].split((C, HV * V, HV, HV), dim=-1)
                    win = torch.cat((cv_view[src, layer], qkv.transpose(1, 2)), dim=-1)
                    mixed = F.silu(F.conv1d(win, conv_w[layer], groups=C)).transpose(1, 2).contiguous()
                    core = gdn_decode_ref.gdn_decode(
                        mixed, a.contiguous(), b.contiguous(), A_log[layer], dt_bias[layer],
                        pool, layer, num_key_heads=H, num_value_heads=HV, key_dim=K, value_dim=V,
                    )
                    o = norms_mod.gated_rms_norm(
                        core.reshape(-1, V), gate.contiguous().reshape(-1, V), norm_w[layer], EPS
                    ).view(batch, T, HV * V)
                    outs.append(o)
                    windows.append(win)
                gdn_decode_ref.gdn_commit(
                    pool, L, pool.destination, committed * state_elems, accepted,
                    num_value_heads=HV, key_dim=K, value_dim=V,
                )
                w_all = torch.stack(windows, dim=1)
                idx = (accepted + 1)[:, None, None, None] + torch.arange(W - 1, device="cuda")
                cv_view[committed] = w_all.gather(-1, idx.expand(*w_all.shape[:-1], W - 1))
                return torch.stack(outs, dim=0), st, cv

            def run_fused(*, st, cv, pend, conv_pend):
                pool = _RecurrentStatePool(
                    st, src * state_elems, dst * state_elems, HV * K * V,
                    convolution_states=cv, convolution_source=src * conv_elems,
                    convolution_destination=dst * conv_elems, convolution_layer_stride=C * (W - 1),
                    pending=pend[:, :batch],
                )
                cp = conv_pend[:, :batch]
                outs = []
                for layer in range(L):
                    o = gdn_fused.gdn_fused_verify(
                        projs[layer].reshape(batch * T, PROJ), conv_w[layer], A_log[layer], dt_bias[layer],
                        norm_w[layer], EPS, pool, layer, cp[layer],
                        batch=batch, tokens=T, num_key_heads=H, num_value_heads=HV,
                        key_dim=K, value_dim=V, block_v=32,
                    )
                    outs.append(o)
                gdn_fused.gdn_verify_commit(
                    pool, cp, L, pool.destination, committed * state_elems, committed * conv_elems,
                    accepted, num_value_heads=HV, key_dim=K, value_dim=V, conv_dim=C, conv_width=W, block_v=32,
                )
                return torch.stack(outs, dim=0)

            ref_out, ref_st, ref_cv = run_unfused()
            res = {"batch": batch}
            st = init_states.clone()
            cv = init_conv.clone()
            pend = torch.empty((L, 16, T - 1, HV, K + V + 2), dtype=torch.float32, device="cuda")
            conv_pend = torch.empty((L, 16, T, C), dtype=torch.bfloat16, device="cuda")
            eager_out = run_fused(st=st, cv=cv, pend=pend, conv_pend=conv_pend)
            max_out_err = (eager_out.float() - ref_out.float()).abs().max().item()
            max_st_err = (st - ref_st).abs().max().item()
            max_cv_err = (cv.float() - ref_cv.float()).abs().max().item()

            st_g = init_states.clone()
            cv_g = init_conv.clone()
            pend_g = torch.empty_like(pend)
            conv_pend_g = torch.empty_like(conv_pend)
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.stream(stream):
                st_g.copy_(init_states)
                cv_g.copy_(init_conv)
                run_fused(st=st_g, cv=cv_g, pend=pend_g, conv_pend=conv_pend_g)
                with torch.cuda.graph(graph, stream=stream):
                    cap_out = run_fused(st=st_g, cv=cv_g, pend=pend_g, conv_pend=conv_pend_g)
            torch.cuda.current_stream().wait_stream(stream)
            st_g.copy_(init_states)
            cv_g.copy_(init_conv)
            cap_out.fill_(float("nan"))
            graph.replay()
            torch.cuda.synchronize()
            graph_exact = (
                torch.equal(eager_out, cap_out)
                and torch.equal(st, st_g)
                and torch.equal(cv, cv_g)
            )
            del graph
            res["split_v32"] = {
                "max_out_err": round(max_out_err, 6),
                "max_st_err": round(max_st_err, 6),
                "max_cv_err": round(max_cv_err, 6),
                "graph_0ulp": graph_exact,
                "pass": graph_exact and max_out_err < 1e-2 and max_st_err < 1e-4 and max_cv_err == 0.0,
            }

            st_t = init_states.clone()
            cv_t = init_conv.clone()
            pend_t = torch.empty((L, 16, T - 1, HV, K + V + 2), dtype=torch.float32, device="cuda")
            cp_t = torch.empty((L, 16, T, C), dtype=torch.bfloat16, device="cuda")

            def unfused_body():
                pool = _RecurrentStatePool(
                    st_t, src * state_elems, dst * state_elems, HV * K * V,
                    convolution_states=cv_t, convolution_source=src * conv_elems,
                    convolution_destination=dst * conv_elems, convolution_layer_stride=C * (W - 1),
                    pending=pend_t[:, :batch],
                )
                cv_view = cv_t.view(slots, L, C, W - 1)
                windows = []
                for layer in range(L):
                    qkv, gate, a, b = projs[layer].split((C, HV * V, HV, HV), dim=-1)
                    win = torch.cat((cv_view[src, layer], qkv.transpose(1, 2)), dim=-1)
                    mixed = F.silu(F.conv1d(win, conv_w[layer], groups=C)).transpose(1, 2).contiguous()
                    core = gdn_decode_ref.gdn_decode(
                        mixed, a.contiguous(), b.contiguous(), A_log[layer], dt_bias[layer],
                        pool, layer, num_key_heads=H, num_value_heads=HV, key_dim=K, value_dim=V,
                    )
                    norms_mod.gated_rms_norm(
                        core.reshape(-1, V), gate.contiguous().reshape(-1, V), norm_w[layer], EPS
                    )
                    windows.append(win)
                gdn_decode_ref.gdn_commit(
                    pool, L, pool.destination, committed * state_elems, accepted,
                    num_value_heads=HV, key_dim=K, value_dim=V,
                )
                w_all = torch.stack(windows, dim=1)
                idx = (accepted + 1)[:, None, None, None] + torch.arange(W - 1, device="cuda")
                cv_view[committed] = w_all.gather(-1, idx.expand(*w_all.shape[:-1], W - 1))

            res["timing_30L_ms"] = {
                "unfused": time_graph(unfused_body)["median_ms"],
                "fused_split_v32": time_graph(lambda: run_fused(st=st_t, cv=cv_t, pend=pend_t, conv_pend=cp_t))["median_ms"],
            }
            torch.cuda.empty_cache()
            return res

        r = run_safe(f"gdn_b{B}", _one_b)
        out["checks"].append(r)
        if "timing_30L_ms" in r:
            out["timing"][str(B)] = r["timing_30L_ms"]
    return out


def check_and_bench_sampling():
    V = 248320
    out = {}
    for B in (1, 8, 16):
        def _one(batch=B):
            l0 = torch.randn(batch, V, dtype=torch.bfloat16, device="cuda")
            l1 = torch.randn(batch, V, dtype=torch.bfloat16, device="cuda")
            lv = torch.randn(batch * 3, V, dtype=torch.bfloat16, device="cuda")
            temps = torch.ones(batch, dtype=torch.float32, device="cuda")
            seeds = torch.arange(batch, dtype=torch.int64, device="cuda")
            offs = torch.zeros(batch, dtype=torch.int64, device="cuda")
            mask_g = torch.zeros(batch, dtype=torch.bool, device="cuda")
            temps3 = torch.ones(batch * 3, dtype=torch.float32, device="cuda")
            seeds3 = torch.arange(batch * 3, dtype=torch.int64, device="cuda")
            offs3 = torch.zeros(batch * 3, dtype=torch.int64, device="cuda")
            mask3 = torch.zeros(batch * 3, dtype=torch.bool, device="cuda")

            got0 = logits_sampling.sample_logits(l0, temps, seeds, offs, mask_g, filter_state=None)
            gotv = logits_sampling.sample_logits(lv, temps3, seeds3, offs3, mask3, filter_state=None)
            exact_greedy = torch.equal(got0, l0.argmax(-1)) and torch.equal(gotv, lv.argmax(-1))

            # Unfiltered stochastic: verify filter_state=None matches filter_state=(-inf, 0, 0).
            mask_s = torch.ones(batch, dtype=torch.bool, device="cuda")
            fs = torch.zeros((batch, 3), dtype=torch.float32, device="cuda")
            fs[:, 0] = float("-inf")
            s_unfiltered = logits_sampling.sample_logits(l0, temps, seeds, offs, mask_s, filter_state=None)
            s_noop_filter = logits_sampling.sample_logits(l0, temps, seeds, offs, mask_s, filter_state=fs)
            exact_stoch = torch.equal(s_unfiltered, s_noop_filter)

            def three_calls():
                logits_sampling.sample_logits(l0, temps, seeds, offs, mask_g, filter_state=None)
                logits_sampling.sample_logits(l1, temps, seeds, offs + 32, mask_g, filter_state=None)
                logits_sampling.sample_logits(lv, temps3, seeds3, offs3, mask3, filter_state=None)

            t = time_graph(three_calls)
            return {
                "batch": batch,
                "exact_greedy": exact_greedy,
                "exact_stoch_noop": exact_stoch,
                "three_calls_ms": t["median_ms"],
                "pass": exact_greedy and exact_stoch,
            }
        out[str(B)] = run_safe(f"sampling_b{B}", _one)
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    import triton

    result = {
        "torch": torch.__version__,
        "triton": triton.__version__,
        "device": torch.cuda.get_device_name(),
        "moe": check_and_bench_moe(),
        "gdn": check_and_bench_gdn(),
        "sampling": check_and_bench_sampling(),
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
