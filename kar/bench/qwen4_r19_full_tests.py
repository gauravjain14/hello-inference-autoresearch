"""Run all Qwen4 prefill, QSA, conv_prefill, norms, and spec_runner tests on 1x H200."""
import argparse
import contextlib
import importlib
import importlib.util
import json
import os
import re
import sys
import traceback
from pathlib import Path

import numpy  # noqa: F401
import torch  # noqa: F401

ROOT = Path(__file__).resolve().parents[2]
CUDA_PKG = ROOT / "engine/resin/models/cuda"
TESTS = CUDA_PKG / "tests"
sys.path.insert(0, str(CUDA_PKG))

try:
    import pytest  # noqa: F401
except ImportError:
    class _Mark:
        def __getattr__(self, _name):
            return lambda *args, **kwargs: (lambda fn: fn)

    @contextlib.contextmanager
    def _raises(expected, match=None):
        try:
            yield
        except expected as error:
            if match is not None and not re.search(match, str(error)):
                raise AssertionError(f"{error!r} does not match {match!r}") from error
        else:
            raise AssertionError(f"did not raise {expected.__name__}")

    shim = type(sys)("pytest")
    shim.mark = _Mark()
    shim.importorskip = importlib.import_module
    shim.raises = _raises
    shim.skip = lambda msg="": None
    sys.modules["pytest"] = shim


class _MiniMonkeyPatch:
    def __init__(self):
        self._env = {}
        self._attrs = []

    def setenv(self, key, val):
        if key not in self._env:
            self._env[key] = os.environ.get(key)
        os.environ[key] = val

    def delenv(self, key, raising=True):
        if key not in self._env:
            self._env[key] = os.environ.get(key)
        os.environ.pop(key, None)

    def setattr(self, obj, name, val):
        self._attrs.append((obj, name, getattr(obj, name)))
        setattr(obj, name, val)

    def undo(self):
        for obj, name, old in reversed(self._attrs):
            setattr(obj, name, old)
        for key, old in self._env.items():
            if old is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = old


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _with_mp(fn):
    mp = _MiniMonkeyPatch()
    try:
        fn(mp)
    finally:
        mp.undo()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    mod_p = load(TESTS / "test_qwen4_qsa_prefill.py", "test_qwen4_qsa_prefill_mod")
    mod_q = load(TESTS / "test_qwen4_qsa.py", "test_qwen4_qsa_mod")
    mod_k = load(TESTS / "test_qwen4_packing.py", "test_qwen4_packing_mod")
    mod_n = load(TESTS / "test_qwen4_norms.py", "test_qwen4_norms_mod")

    cases = [
        ("prefill_mode_switch", lambda: _with_mp(mod_p.test_prefill_mode_switch), {}),
        ("pdl_qsa_prefill", mod_p.test_pdl_kernels_wait_before_reading_step_data, {"module": mod_p.qsa_prefill}),
        ("pdl_conv_prefill", mod_p.test_pdl_kernels_wait_before_reading_step_data, {"module": mod_p.conv_prefill}),
        ("reject_cpu", mod_p.test_launcher_rejects_cpu_tensors, {}),
        ("causal_boundary_gpu", mod_p.test_qsa_prefill_causal_mask_and_block_boundary_cpu, {}),
        ("varlen_conv_boundaries_gpu", mod_p.test_varlen_causal_conv1d_silu_respects_row_boundaries_cpu, {}),
        ("merged_proj_parity", mod_p.test_merged_qsa_and_gdn_projections_parity_cpu, {}),
        ("qsa_sparse_pages_top3", mod_q.test_sparse_pages_match_reference, {"top_blocks": 3}),
        ("qsa_sparse_pages_top64", mod_q.test_sparse_pages_match_reference, {"top_blocks": 64}),
        ("qsa_dense_window", mod_q.test_dense_window_keeps_every_token, {}),
        ("qsa_stacked_fused", mod_q.test_stacked_page_lists_route_every_query_to_its_own_pages, {"fused_single": True}),
        ("packing_conv_d1", mod_k.test_packed_causal_conv_matches_each_row, {"lengths": (5, 1, 17, 2, 9, 1, 3), "kernel": 4, "dilation": 1}),
        ("packing_conv_d3", mod_k.test_packed_causal_conv_matches_each_row, {"lengths": (5, 1, 17, 2, 9, 1, 3), "kernel": 4, "dilation": 3}),
        ("norms_ref", mod_n.test_fused_norms_match_reference_chains, {}),
        ("norms_graph", mod_n.test_graph_replay_equals_eager, {}),
    ]

    # Test 3D strided gate in norms.gated_rms_norm (prefill [T,H,D]) AND verify [B,T,H*D] reshape_as + CUDA graph
    def _test_norms_3d_gate():
        from resin_models_cuda.qwen4 import norms
        torch.manual_seed(5)
        T, HV, V = 137, 32, 128
        proj = torch.randn(T, 12352, dtype=torch.bfloat16, device="cuda")
        gate_3d = proj[:, 8192 : 8192 + HV * V].view(T, HV, V)
        x = torch.randn(T * HV, V, dtype=torch.bfloat16, device="cuda")
        w = torch.randn(V, dtype=torch.bfloat16, device="cuda")
        got = norms.gated_rms_norm(x, gate_3d, w, 1e-6)
        ref = norms.gated_rms_norm(x, gate_3d.contiguous().view(T * HV, V), w, 1e-6)
        assert torch.equal(got, ref), "3D strided gate differs from contiguous 2D gate"
        # Verify-shape gate [8, 3, 4096] reshaped to [768, 128] (matching Qwen4GatedDeltaNet._output)
        core_v = torch.randn(8 * 3 * HV, V, dtype=torch.bfloat16, device="cuda")
        gate_v = torch.randn(8, 3, HV * V, dtype=torch.bfloat16, device="cuda")
        gate_in = gate_v if (gate_v.ndim == 3 and gate_v.shape[-1] == V) else gate_v.reshape_as(core_v)
        out_v = norms.gated_rms_norm(core_v, gate_in, w, 1e-6)
        assert out_v.shape == (8 * 3 * HV, V) and torch.isfinite(out_v.float()).all()

    cases.append(("norms_3d_strided_gate", _test_norms_3d_gate, {}))

    def _test_qsa_merged_verify_decode_strides():
        from resin_models_cuda.qwen4 import norms, qsa_decode
        torch.manual_seed(7)
        H, KV_H, D, IDX_H, IDX_D, R = 16, 2, 256, 4, 128, 64
        q_end = H * D * 2
        k_end = q_end + KV_H * D
        v_end = k_end + KV_H * D
        iq_end = v_end + IDX_H * IDX_D
        total_out = iq_end + IDX_D
        w_fused = torch.randn(total_out, 2048, dtype=torch.bfloat16, device="cuda")
        w_q = torch.randn(D, dtype=torch.bfloat16, device="cuda")
        w_k = torch.randn(D, dtype=torch.bfloat16, device="cuda")
        w_iq = torch.randn(IDX_D, dtype=torch.bfloat16, device="cuda")
        for B, T in ((1, 1), (8, 1), (8, 3), (1, 64)):
            hid = torch.randn(B, T, 2048, dtype=torch.bfloat16, device="cuda")
            cos = torch.ones(B, T, 1, R, dtype=torch.bfloat16, device="cuda")
            sin = torch.zeros_like(cos)
            fused_out = torch.nn.functional.linear(hid, w_fused)
            q, g = fused_out[..., :q_end].view(B, T, H, 2 * D).chunk(2, dim=-1)
            k = fused_out[..., q_end:k_end].view(B, T, KV_H, D)
            iq = fused_out[..., v_end:iq_end].view(B, T, IDX_H, IDX_D)
            q_n = norms.rms_norm_rope(q, w_q, 1e-6, cos, sin)
            k_n = norms.rms_norm_rope(k, w_k, 1e-6, cos, sin)
            iq_n = norms.rms_norm_rope(iq, w_iq, 1e-6, cos, sin)
            g_flat = g.reshape(B * T, H, D)
            assert q_n.is_contiguous() and k_n.is_contiguous() and iq_n.is_contiguous()
            assert g_flat.stride(2) == 1
            if B * T <= 24:
                # Exercise qsa_decode with merged non-contiguous gate [B*T, H, D] (verify/decode path)
                page_elems = 128 * KV_H * D
                arena = torch.randn(4, 2 * page_elems, dtype=torch.bfloat16, device="cuda")
                ks = torch.as_strided(arena.view(-1), (4, 128, KV_H, D), (2 * page_elems, KV_H * D, D, 1), 0)
                vs = torch.as_strided(arena.view(-1), (4, 128, KV_H, D), (2 * page_elems, KV_H * D, D, 1), page_elems)
                u = torch.zeros((B * T, 1), dtype=torch.int64, device="cuda")
                sel = torch.zeros((B * T, 1), dtype=torch.int64, device="cuda")
                pos = torch.full((B * T,), 7, dtype=torch.int64, device="cuda")
                out = qsa_decode.qsa_decode(
                    q_n.reshape(B * T, H, D), g_flat, ks, vs, u, 0, sel, pos,
                    scale=D**-0.5, block=4, pdl=True,
                )
                assert out.shape == (B * T, H * D) and torch.isfinite(out.float()).all()

    cases.append(("qsa_merged_verify_decode_strides", _test_qsa_merged_verify_decode_strides, {}))

    for name, n, pos_start, nb, layer in (
        ("direct_split_n1_l2", 1, 3000, 900, 2),
        ("direct_split_n16_l5", 16, 2051, 600, 5),
        ("bq8_split_n24_l6", 24, 2051, 600, 6),
        ("bq8_n64_l4", 64, 2051, 1057, 4),
        ("bq8_n257_l7", 257, 2051, 1057, 7),
        ("tail_only_nb0_l0", 3, 0, 0, 0),
        ("dense_window_l3", 12, 0, 20, 3),
        ("bq16_n520_l1", 520, 2051, 1057, 1),
        ("bq16_n2048_nonaligned_l1", 2048, 2051, 1057, 1),
    ):
        cases.append((
            f"gpu_ref:{name}",
            mod_p.test_qsa_prefill_matches_reference_gpu,
            {"name": name, "n": n, "pos_start": pos_start, "nb": nb, "layer": layer},
        ))
    for n in (8, 24, 64, 133, 520):
        cases.append((
            f"gpu_pdl_graph:n{n}",
            mod_p.test_qsa_prefill_pdl_and_graph_replay_bit_exact_gpu,
            {"n": n},
        ))

    # Warmup + zero-JIT check + quick latency sweep across dispatch tiers
    bench_timings = {}

    def _test_warmups_and_timings():
        mod_p.qsa_prefill.warmup_qsa_prefill("cuda", pdl=True, include_shift=True)
        mod_p.conv_prefill.warmup_conv_prefill("cuda", pdl=True)
        # Quick H200 latency verification across all 4 tiers after BQ8_SPLIT_MAX_Q=32
        sys.path.insert(0, str(ROOT / "kar/tasks/kernels-r19-2"))
        import inputs as kar_inputs
        scale = 256**-0.5
        for n, context, label in (
            (16, 36848, "q16_ctx36k"),
            (24, 36840, "q24_ctx36k"),
            (64, 36800, "q64_ctx36k"),
            (128, 36736, "q128_ctx36k"),
            (256, 36608, "q256_ctx36k"),
            (1024, 35840, "q1024_ctx36k"),
            (4096, 32768, "q4096_ctx36k"),
            (34813, 2051, "q34813_ctx36k"),
        ):
            args_in = kar_inputs.make(0, n, context, overlap="realistic", device="cuda")
            q, g, iq, k, v, idx, u, pr, pos, nw, bcos, bsin, layer = args_in
            # Warmup 3 iters
            for _ in range(3):
                mod_p.qsa_prefill.qsa_prefill(q, g, iq, k, v, idx, u, pr, pos, nw, bcos, bsin, layer=layer, scale=scale, pdl=True)
            torch.cuda.synchronize()
            s_ev = torch.cuda.Event(enable_timing=True)
            e_ev = torch.cuda.Event(enable_timing=True)
            times = []
            for _ in range(8):
                s_ev.record()
                mod_p.qsa_prefill.qsa_prefill(q, g, iq, k, v, idx, u, pr, pos, nw, bcos, bsin, layer=layer, scale=scale, pdl=True)
                e_ev.record()
                torch.cuda.synchronize()
                times.append(s_ev.elapsed_time(e_ev))
            times.sort()
            bench_timings[label] = round(times[len(times) // 2], 4)

    cases.append(("gpu_warmups_and_timings", _test_warmups_and_timings, {}))

    results = []
    for name, fn, kwargs in cases:
        try:
            fn(**kwargs)
            results.append({"case": name, "pass": True})
        except Exception:
            results.append({"case": name, "pass": False, "error": traceback.format_exc()[-1500:]})
        print(json.dumps(results[-1]), flush=True)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"cases": results, "timings_ms": bench_timings, "failed": sum(not r["pass"] for r in results)}, indent=1))
    print(json.dumps({"timings_ms": bench_timings}), flush=True)
    sys.exit(1 if any(not r["pass"] for r in results) else 0)


if __name__ == "__main__":
    main()
