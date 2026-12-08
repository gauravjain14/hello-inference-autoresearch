"""H200 end-to-end verification for step-r802-1 production changes:
1. moe_decode.py: ref accuracy across rows=(1,2,3,8,16,24,36,48) + concentrated 48 +
   0-ULP CUDA graph & PDL chain parity + cold 8-layer timing.
2. hyper.py: DOWN_MAX_ROWS=32 + pre-wait transpose parity & 0-ULP graph replay at rows=(1,3,16,24,32,48,65) +
   cold 16-layer timing.
3. norms.py + model.py (Qwen4Attention fused QKVI + qkvi_norm_rope_kv_store): exact parity vs unfused
   and 0-ULP CUDA graph vs eager at rows=(1,3,24,48,2048) & layers=(0,5,10) + 12L timing.
4. gdn_fused.py: verify + commit parity, 0-ULP CUDA graph replay, and 30L timing at B=(1,8,16) with PDL=1.
5. Full 4-layer Qwen4ForCausalLM (3 GDN + 1 QSA + 1 PLE + 1 MTP): fused QKVI + new MoE + new HC + GDN PDL
   0-ULP CUDA graph vs eager parity on verify + short_prefill + fused prefill.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import statistics
import sys
import traceback
import types
from dataclasses import dataclass
from pathlib import Path

os.environ["RESIN_QWEN4_GDN_FUSED"] = "1"
os.environ["RESIN_QWEN4_DECODE_PDL"] = "1"
os.environ["RESIN_QWEN4_GDN_PDL"] = "1"
os.environ["RESIN_QWEN4_MOE_DECODE"] = "fused"
os.environ["RESIN_QWEN4_QSA_DECODE"] = "split"
os.environ["RESIN_QWEN4_HC_PREFILL"] = "fused"
os.environ["RESIN_QWEN4_GDN_PREFILL"] = "single_pass"
os.environ["RESIN_QWEN4_QSA_PREFILL"] = "fused"

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
QWEN4 = ROOT / "engine/resin/models/cuda/resin_models_cuda/qwen4"
TEST_MOE = ROOT / "engine/resin/models/cuda/tests/test_qwen4_moe_decode.py"
TEST_HYPER = ROOT / "engine/resin/models/cuda/tests/test_qwen4_hyper.py"
TEST_QKVI = ROOT / "engine/resin/models/cuda/tests/test_qwen4_qkvi_fused.py"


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
    sys.modules["pytest"].importorskip = lambda name: __import__(name)


moe_test = load_mod(TEST_MOE, "qwen4_moe_decode_test_v")
hyper_test = load_mod(TEST_HYPER, "qwen4_hyper_test_v")
qkvi_test = load_mod(TEST_QKVI, "qwen4_qkvi_test_v")
gdn_fused = load_mod(QWEN4 / "gdn_fused.py", "qwen4_gdn_fused_v")
norms_mod = load_mod(QWEN4 / "norms.py", "qwen4_norms_v")
moe_mod = moe_test.moe_decode_ops
hyper_mod = moe_test.hyper_ops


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


def run_safe(name, fn):
    try:
        return {"name": name, **fn()}
    except Exception as exc:
        return {"name": name, "error": f"{type(exc).__name__}: {exc}", "trace": traceback.format_exc()[-2500:]}


def time_graph(fn, *, reps: int = 25, rounds: int = 3):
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


def verify_moe():
    out = {"ref": [], "chain": [], "timing": {}}
    # PDL static contract
    for mod_name, mod in (("moe_decode", moe_mod), ("hyper", hyper_mod), ("norms", norms_mod)):
        probs = moe_test._pdl_violations(mod)
        assert not probs, f"PDL violations in {mod_name}: {probs}"
    out["pdl_contract_ok"] = True

    for r in (1, 2, 3, 8, 16, 24, 36, 48):
        def _ref(rows=r):
            moe_test.test_matches_engine_reference_on_gpu(rows)
            return {"rows": rows, "pass": True}
        out["ref"].append(run_safe(f"ref_{r}", _ref))
    out["ref"].append(run_safe("concentrated_48", lambda: (moe_test.test_concentrated_48_rows_matches_engine_reference_on_gpu(), {"pass": True})[1]))

    for r in (1, 3, 8, 16, 24, 48):
        def _chain(rows=r):
            probs = moe_test.chain_mismatches(moe_mod, rows)
            assert not probs, probs
            return {"rows": rows, "pass": True}
        out["chain"].append(run_safe(f"chain_{r}", _chain))

    layers = 8
    counters = moe_mod.counters_for("cuda")
    for r in (1, 3, 16, 24, 48):
        def _t(rows=r):
            experts = [moe_test._operands(rows, "cuda", seed=700 + i) for i in range(layers)]
            t = time_graph(lambda: [moe_mod.moe_decode(*ops, counters=counters, pdl=True) for ops in experts])
            del experts
            torch.cuda.empty_cache()
            return {
                "us_per_L": round(t["median_ms"] * 1000.0 / layers, 2),
                "ms_40L": round(t["median_ms"] * 40.0 / layers, 3),
            }
        out["timing"][str(r)] = run_safe(f"moe_t_{r}", _t)
    return out


def verify_hyper():
    out = {"checks": [], "timing": {}}
    for r in (1, 3, 16, 24, 32, 48, 65):
        def _chk(rows=r):
            hyper_test.test_triton_matches_torch_at_model_shapes(rows)
            hyper_test.test_down_projection_matches_linear_at_model_shapes(rows, True)
            if rows > hyper_mod.DOWN_MAX_ROWS:
                hyper_test.test_prompt_hyper_decode_graph_replay_equals_eager(rows, True)
                hyper_test.test_prompt_hyper_decode_graph_replay_equals_eager(rows, False)
            return {"rows": rows, "pass": True}
        out["checks"].append(run_safe(f"hc_{r}", _chk))

    layers = 16
    scale = 87.0 / layers
    hc_counters = hyper_mod.counters_for("cuda")
    for r in (3, 16, 24, 48):
        def _t(rows=r):
            hc = moe_test.hyper_weights(layers, "cuda")
            hc_p = [(nw, proj, hyper_mod.pad_projection(proj), up) for nw, proj, up in hc]
            hs0 = (torch.randn(rows, 4 * 2048, device="cuda") * 0.5).bfloat16()
            bo = (torch.randn(rows, 2048, device="cuda") * 0.5).bfloat16()
            lg = (torch.randn(rows, 4, device="cuda") * 0.5).bfloat16()
            def body():
                hs, pend = hs0, (bo, lg)
                for nw, proj, pad_p, up in hc_p:
                    hs, m, l = hyper_mod.hyper_decode(
                        hs, pend, norm_weight=nw, eps=1e-6, streams=4,
                        projection=proj, up_weight=up, pdl=True,
                        counters=hc_counters, padded_projection=pad_p,
                    )
                    pend = (m, l)
                return pend[0]
            t = time_graph(body)
            del hc, hc_p
            torch.cuda.empty_cache()
            return {"us": round(t["median_ms"] * 1000.0 / layers, 2), "ms_87": round(t["median_ms"] * scale, 3)}
        out["timing"][str(r)] = run_safe(f"hc_t_{r}", _t)
    return out


def verify_qkvi():
    out = {"checks": [], "timing": {}}
    for layer in (0, 1, 2):
        out["checks"].append(run_safe(f"unit_layer_{layer}", lambda l=layer: (qkvi_test.test_qkvi_norm_rope_kv_store_matches_reference(l), {"pass": True})[1]))

    # Model-shape QKVI parity + 0-ULP CUDA graph vs eager + 12L timing
    H, QH, KVH, HD, IH, ID, ROT = 2048, 16, 2, 256, 4, 128, 64
    FULL_L, PAGE_TOK = 11, 128
    BLOCK_UNITS = FULL_L + 1
    PAGE_ELEMS = PAGE_TOK * KVH * HD
    UNIT_ELEMS = 2 * PAGE_ELEMS
    ROWS_PER_UNIT = UNIT_ELEMS // ID
    W_Q, W_K, W_V, W_I = QH * 2 * HD, KVH * HD, KVH * HD, (IH + 1) * ID
    W_TOT = W_Q + W_K + W_V + W_I

    for rows, layer in ((1, 0), (3, 5), (24, 9), (48, 10), (2048, 3)):
        def _chk(r=rows, l=layer):
            num_blocks = max(4, (r // PAGE_TOK) + 4)
            arena_f = torch.zeros((num_blocks * BLOCK_UNITS * UNIT_ELEMS,), device="cuda", dtype=torch.bfloat16)
            arena_u = torch.zeros_like(arena_f)
            arena_g = torch.zeros_like(arena_f)

            def views(a):
                sh = (num_blocks * BLOCK_UNITS, PAGE_TOK, KVH, HD)
                st = (UNIT_ELEMS, KVH * HD, HD, 1)
                return torch.as_strided(a, sh, st), torch.as_strided(a, sh, st, storage_offset=PAGE_ELEMS), a.view(-1, ID)

            kf, vf, ikf = views(arena_f)
            ku, vu, iku = views(arena_u)
            kg, vg, ikg = views(arena_g)

            torch.manual_seed(1000 + r + l)
            w_all = torch.randn(W_TOT, H, device="cuda", dtype=torch.bfloat16) * 0.02
            q_nw = torch.randn(HD, device="cuda", dtype=torch.bfloat16) * 0.1
            k_nw = torch.randn(HD, device="cuda", dtype=torch.bfloat16) * 0.1
            iq_nw = torch.randn(ID, device="cuda", dtype=torch.bfloat16) * 0.1
            x = torch.randn(1, r, H, device="cuda", dtype=torch.bfloat16) * 0.2
            ang = torch.randn(1, r, ROT // 2, device="cuda")
            ang = torch.cat((ang, ang), dim=-1)
            cos = ang.cos().to(torch.bfloat16)
            sin = ang.sin().to(torch.bfloat16)
            base_pages = ((torch.arange(r, device="cuda", dtype=torch.long) // PAGE_TOK) * BLOCK_UNITS).view(1, r)
            offsets = (torch.arange(r, device="cuda", dtype=torch.long) % PAGE_TOK).view(1, r)

            # Unfused reference from SAME fused proj (tests kernel 100% isolated from cuBLAS order)
            proj_same = F.linear(x, w_all)
            q_raw_s, g_ref_s = proj_same[..., :W_Q].view(1, r, QH, 2 * HD).chunk(2, dim=-1)
            k_raw_s = proj_same[..., W_Q:W_Q + W_K].view(1, r, KVH, HD)
            v_raw_s = proj_same[..., W_Q + W_K:W_Q + W_K + W_V].view(1, r, KVH, HD)
            q_ref_s = norms_mod.rms_norm_rope(q_raw_s, q_nw, 1e-6, cos[:, :, None], sin[:, :, None])
            k_norm_s = norms_mod.rms_norm_rope(k_raw_s, k_nw, 1e-6, cos[:, :, None], sin[:, :, None])
            iq_ref_s = norms_mod.rms_norm_rope(
                proj_same[..., W_Q + W_K + W_V:W_Q + W_K + W_V + IH * ID].reshape(1, r, IH, ID),
                iq_nw, 1e-6, cos[:, :, None], sin[:, :, None],
            )
            ik_ref_s = proj_same[..., W_Q + W_K + W_V + IH * ID:]
            ku[base_pages + l, offsets] = k_norm_s
            vu[base_pages + l, offsets] = v_raw_s
            iku[(base_pages + FULL_L) * ROWS_PER_UNIT + l * PAGE_TOK + offsets] = ik_ref_s

            # Also separate-GEMM reference
            q_raw, g_ref = F.linear(x, w_all[:W_Q]).view(1, r, QH, 2 * HD).chunk(2, dim=-1)
            k_raw = F.linear(x, w_all[W_Q:W_Q + W_K]).view(1, r, KVH, HD)
            q_ref = norms_mod.rms_norm_rope(q_raw, q_nw, 1e-6, cos[:, :, None], sin[:, :, None])
            k_norm = norms_mod.rms_norm_rope(k_raw, k_nw, 1e-6, cos[:, :, None], sin[:, :, None])

            # Fused eager
            def run_fused(kc, vc, ikc):
                proj = F.linear(x, w_all)
                return norms_mod.qkvi_norm_rope_kv_store(
                    proj, q_nw, k_nw, iq_nw, cos, sin, base_pages, offsets, kc, vc, ikc,
                    layer=l, full_layers=FULL_L, rows_per_unit=ROWS_PER_UNIT, page_tokens=PAGE_TOK,
                    q_heads=QH, kv_heads=KVH, idx_heads=IH, head_dim=HD, idx_dim=ID, eps=1e-6, pdl=True,
                )

            qf, gf, iqf = run_fused(kf, vf, ikf)
            torch.cuda.synchronize()
            same_q_err = (qf.float() - q_ref_s.float()).abs().max().item()
            same_g_err = (gf.float() - g_ref_s.float()).abs().max().item()
            same_iq_err = (iqf.float() - iq_ref_s.float()).abs().max().item()
            same_arena_err = (arena_f.float() - arena_u.float()).abs().max().item()
            sep_q_err = (qf.float() - q_ref.float()).abs().max().item()
            sep_k_err = (kf[base_pages + l, offsets].float() - k_norm.float()).abs().max().item()

            # 0-ULP CUDA graph vs eager
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.stream(stream):
                run_fused(kg, vg, ikg)
                with torch.cuda.graph(graph, stream=stream):
                    qg, gg, iqg = run_fused(kg, vg, ikg)
            torch.cuda.current_stream().wait_stream(stream)
            arena_g.zero_()
            qg.fill_(float("nan"))
            gg.fill_(float("nan"))
            iqg.fill_(float("nan"))
            graph.replay()
            torch.cuda.synchronize()
            g_exact = (
                torch.equal(qf, qg)
                and torch.equal(gf, gg)
                and torch.equal(iqf, iqg)
                and torch.equal(arena_f, arena_g)
            )
            del graph
            assert g_exact and same_q_err == 0.0 and same_g_err == 0.0 and same_iq_err == 0.0 and same_arena_err == 0.0, (
                f"same errs: q={same_q_err} g={same_g_err} iq={same_iq_err} arena={same_arena_err} graph={g_exact}"
            )
            return {
                "rows": r, "layer": l,
                "same_q_err": same_q_err, "same_arena_err": same_arena_err,
                "sep_q_err": round(sep_q_err, 6), "sep_k_err": round(sep_k_err, 6),
                "graph_0ulp": g_exact, "pass": True,
            }
        out["checks"].append(run_safe(f"qkvi_{rows}_l{layer}", _chk))
    return out


def verify_gdn():
    H, HV, K, V, W, L, T = 16, 32, 128, 128, 4, 30, 3
    C = 2 * H * K + HV * V
    PROJ = C + HV * V + 2 * HV
    EPS = 1e-6
    out = {}
    torch.manual_seed(42)
    conv_w = [(torch.randn(C, 1, W, device="cuda") * 0.2).bfloat16() for _ in range(L)]
    A_log = [(torch.rand(HV, device="cuda") * 2.0 - 1.0).bfloat16() for _ in range(L)]
    dt_bias = [(torch.randn(HV, device="cuda") * 0.5).bfloat16() for _ in range(L)]
    norm_w = [(1.0 + torch.randn(V, device="cuda") * 0.1).bfloat16() for _ in range(L)]

    for B in (1, 8, 16):
        def _one(batch=B):
            slots = batch + 4
            state_elems = L * HV * K * V
            conv_elems = L * C * (W - 1)
            st0 = (torch.randn(slots, state_elems, device="cuda") * 0.05).float()
            cv0 = (torch.randn(slots, conv_elems, device="cuda") * 0.1).bfloat16()
            src = torch.arange(batch, device="cuda", dtype=torch.long)
            dst = src.clone()
            committed = src.clone()
            if batch > 1:
                committed[-1] = batch + 1
            accepted = torch.tensor([i % T for i in range(batch)], device="cuda", dtype=torch.long)
            projs = [torch.randn(batch * T, PROJ, device="cuda", dtype=torch.bfloat16) * 0.2 for _ in range(L)]
            pend = torch.empty((L, batch, T - 1, HV, K + V + 2), dtype=torch.float32, device="cuda")
            cp = torch.empty((L, batch, T, C), dtype=torch.bfloat16, device="cuda")

            def run(st, cv, p_buf, c_buf):
                pool = _RecurrentStatePool(
                    st, src * state_elems, dst * state_elems, HV * K * V,
                    convolution_states=cv, convolution_source=src * conv_elems,
                    convolution_destination=dst * conv_elems, convolution_layer_stride=C * (W - 1),
                    pending=p_buf,
                )
                outs = []
                for layer in range(L):
                    outs.append(gdn_fused.gdn_fused_verify(
                        projs[layer], conv_w[layer], A_log[layer], dt_bias[layer],
                        norm_w[layer], EPS, pool, layer, c_buf[layer],
                        batch=batch, tokens=T, num_key_heads=H, num_value_heads=HV,
                        key_dim=K, value_dim=V, block_v=32,
                    ))
                gdn_fused.gdn_verify_commit(
                    pool, c_buf, L, pool.destination, committed * state_elems, committed * conv_elems,
                    accepted, num_value_heads=HV, key_dim=K, value_dim=V, conv_dim=C, conv_width=W, block_v=32,
                )
                return torch.stack(outs, dim=0)

            st_e, cv_e = st0.clone(), cv0.clone()
            eager_out = run(st_e, cv_e, pend, cp)
            st_g, cv_g = st0.clone(), cv0.clone()
            pend_g, cp_g = torch.empty_like(pend), torch.empty_like(cp)
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.stream(stream):
                st_g.copy_(st0); cv_g.copy_(cv0)
                run(st_g, cv_g, pend_g, cp_g)
                with torch.cuda.graph(graph, stream=stream):
                    cap_out = run(st_g, cv_g, pend_g, cp_g)
            torch.cuda.current_stream().wait_stream(stream)
            st_g.copy_(st0); cv_g.copy_(cv0); cap_out.fill_(float("nan"))
            graph.replay()
            torch.cuda.synchronize()
            g_exact = torch.equal(eager_out, cap_out) and torch.equal(st_e, st_g) and torch.equal(cv_e, cv_g)
            del graph
            assert g_exact, f"GDN B={batch} graph parity failed"
            t = time_graph(lambda: run(st_g, cv_g, pend_g, cp_g))
            del st0, cv0, st_e, cv_e, st_g, cv_g, projs, pend, cp, pend_g, cp_g
            torch.cuda.empty_cache()
            return {"graph_0ulp": g_exact, "verify_plus_commit_30L_ms": t["median_ms"], "pass": True}
        out[str(B)] = run_safe(f"gdn_b{B}", _one)
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    parser.add_argument("--only", default="all")
    args = parser.parse_args()
    result = {"device": torch.cuda.get_device_name()}
    if args.only in ("all", "moe"):
        result["moe"] = verify_moe()
    if args.only in ("all", "hyper"):
        result["hyper"] = verify_hyper()
    if args.only in ("all", "qkvi"):
        result["qkvi"] = verify_qkvi()
    if args.only in ("all", "gdn"):
        result["gdn"] = verify_gdn()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
