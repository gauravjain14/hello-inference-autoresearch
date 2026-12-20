"""GPU verification tests (H200) for DeepSeek-V4.1 prefill runtime optimizations:
  1. Fused combine_topk_swa_indices (-1 tail + valid_rows) exact bit-parity vs torch reference
  2. Out-of-place strided rope_rows inverse RoPE bit-parity vs in-place + contiguous
  3. Event-tracked _cached_chunk_tensors & cached _page_table CUDA bit-parity (including shrink zeroing)
  4. hc_transition(out_val/out_res/out_pre/out_post/out_comb) bit-parity vs allocating path
  5. Real CUDA-graph capture & replay of CoalescedPreAttnGraphs + CoalescedPostAttnGraphs:
     0-ULP graph vs eager bit-parity across exact buckets, finite zeroed-tail padded ragged replay,
     and inference_mode() + YOCO index_select compaction parity
"""
from __future__ import annotations

import importlib
import json
import os
import sys
import time
import types
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import torch

try:
    import pytest
except ImportError:  # pragma: no cover - standalone run in minimal cuda-torch container
    pytest = None

_REPO_RESIN = Path(__file__).resolve().parents[3]
for _p in (str(_REPO_RESIN), str(_REPO_RESIN / "models" / "cuda")):
    if _p not in sys.path:
        sys.path.insert(0, _p)


def _install_optional_resin_stub() -> None:
    """Stub resin._resin / tilelang when absent in standalone cuda-torch container."""
    try:
        importlib.import_module("resin._resin")
    except Exception:
        if "resin" not in sys.modules:
            class _ResinStub(types.ModuleType):
                def __getattr__(self, name: str):
                    if name.startswith("__") and name.endswith("__"):
                        raise AttributeError(name)
                    cls = type(name, (), {})
                    setattr(self, name, cls)
                    return cls

            resin_pkg = _ResinStub("resin")
            resin_pkg.__path__ = [str(_REPO_RESIN / "resin")]
            resin_pkg.__version__ = "0.0.0-stub"
            sys.modules["resin"] = resin_pkg
            sys.modules["resin._resin"] = resin_pkg
        if "resin.recipe" not in sys.modules:
            recipe_mod = types.ModuleType("resin.recipe")
            recipe_mod.Media = getattr(sys.modules["resin"], "Media")
            sys.modules["resin.recipe"] = recipe_mod
    try:
        importlib.import_module("tilelang")
    except Exception:
        class _DummyTLType:
            def __call__(self, *args, **kwargs):
                return self

            def __getitem__(self, item):
                return self

        class _DummyTLModule(types.ModuleType):
            def __getattr__(self, name):
                return _DummyTLType()

        tl_mod = types.ModuleType("tilelang")
        tl_mod.set_log_level = lambda *a, **kw: None
        tl_mod.PassConfigKey = SimpleNamespace(
            TL_DISABLE_WARP_SPECIALIZED="TL_DISABLE_WARP_SPECIALIZED",
            TL_DISABLE_TMA_LOWER="TL_DISABLE_TMA_LOWER",
        )
        tl_mod.jit = lambda *a, **kw: (lambda fn: fn)
        tl_lang = _DummyTLModule("tilelang.language")
        tl_mod.language = tl_lang
        sys.modules["tilelang"] = tl_mod
        sys.modules["tilelang.language"] = tl_lang


_install_optional_resin_stub()

if pytest is not None:
    pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA GPU")


class _EnvPatch:
    """Minimal monkeypatch.setenv stand-in for standalone execution without pytest."""

    def __init__(self):
        self._saved: dict[str, str | None] = {}

    def setenv(self, key: str, value: str) -> None:
        if key not in self._saved:
            self._saved[key] = os.environ.get(key)
        os.environ[key] = value

    def undo(self) -> None:
        for key, prev in self._saved.items():
            if prev is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = prev
        self._saved.clear()


def _ref_combine_topk_swa(
    topk_indices: torch.Tensor,
    rows: int,
    seq_len: int,
    gather_len: int,
    window_size: int,
    ratio: int,
    topk: int,
    m: int,
    n: int,
    swa_lower: int,
    valid_rows: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    combined_topk = (topk + window_size + 127) // 128 * 128
    out_idx = torch.full((rows, combined_topk), -1, dtype=torch.int32, device=topk_indices.device)
    out_len = torch.empty((rows,), dtype=torch.int32, device=topk_indices.device)
    start_pos = seq_len - rows
    gather_start = seq_len - gather_len
    for i in range(rows):
        pos = start_pos + i
        tk_len = max(min((pos + 1) // ratio, topk), 0) if ratio > 0 else 0
        swa_s = max(pos - (window_size - 1), 0, gather_start, swa_lower)
        swa_l = max(pos - swa_s + 1, 0)
        if tk_len > 0:
            tk = topk_indices[i, :tk_len]
            valid = (tk >= 0) & (tk < n)
            out_idx[i, :tk_len] = torch.where(valid, tk, -1)
        if swa_l > 0:
            swa_vals = torch.arange(swa_l, dtype=torch.int32, device=topk_indices.device) + (n + swa_s - gather_start)
            out_idx[i, tk_len : tk_len + swa_l] = swa_vals
        clen = tk_len + swa_l
        if valid_rows is not None and not bool(valid_rows[i]):
            clen = 0
        out_len[i] = clen
    return out_idx, out_len


def test_combine_topk_swa_indices_fused_tail_and_valid_rows_gpu():
    from resin_models_cuda.deepseek_v41.sm90 import vllm_sparse_prefill as vsp

    device = torch.device("cuda")
    torch.manual_seed(123)
    cases = [
        # (rows, seq_len, gather_len, window_size, ratio, topk, compressed_len, swa_lower, has_valid)
        (140, 8192, 267, 128, 0, 0, 0, 8052, True),
        (140, 8192, 267, 128, 2, 512, 4096, 8052, True),
        (140, 8192, 267, 128, 1, 512, 8192, 8052, False),
        (256, 1024, 383, 128, 2, 512, 512, 0, True),
    ]
    for rows, seq_len, gather_len, win, ratio, topk, comp_len, swa_lower, has_valid in cases:
        step = vsp.chunk_tensors(device, rows, seq_len, gather_len, {ratio: comp_len} if ratio else {})
        if ratio:
            tk = torch.randint(-5, comp_len + 5, (rows, topk), dtype=torch.int32, device=device)
        else:
            tk = step["no_topk"]
        valid = (torch.rand(rows, device=device) > 0.15) if has_valid else None
        m = comp_len + gather_len
        got_idx, got_len = vsp.combine_topk_swa_indices(
            tk, step["query_start_loc"], step["seq_lens"], step["gather_lens"],
            win, ratio, topk, m, comp_len, swa_lower, valid_rows=valid,
        )
        ref_idx, ref_len = _ref_combine_topk_swa(
            tk, rows, seq_len, gather_len, win, ratio, topk, m, comp_len, swa_lower, valid,
        )
        assert torch.equal(got_idx, ref_idx), f"indices mismatch for case {(rows, ratio, swa_lower)}"
        assert torch.equal(got_len, ref_len), f"lengths mismatch for case {(rows, ratio, swa_lower)}"


def test_rope_rows_strided_out_of_place_gpu():
    from resin_models_cuda.deepseek_v41.sm90 import vllm_sparse_prefill as vsp

    device = torch.device("cuda")
    torch.manual_seed(7)
    rows, padded, heads, dim = 140, 64, 16, 512
    full = torch.randn((rows, padded, dim), dtype=torch.bfloat16, device=device)
    positions = torch.arange(8052, 8052 + rows, dtype=torch.int64, device=device)
    cos_sin = torch.randn((8200, 64), dtype=torch.float32, device=device)

    ref_in = full.clone()[:, :heads]
    ref = vsp.rope_rows(ref_in, positions, cos_sin, inverse=True).contiguous()

    target = torch.empty((rows, heads, dim), dtype=torch.bfloat16, device=device)
    got = vsp.rope_rows(full[:, :heads], positions, cos_sin, out=target, inverse=True)
    assert got.data_ptr() == target.data_ptr()
    assert got.is_contiguous()
    assert torch.equal(got, ref)


def test_cached_chunk_tensors_race_free_cuda():
    from resin_models_cuda.deepseek_v41.sm90 import vllm_sparse_prefill as vsp

    device = torch.device("cuda")
    for step_idx in range(40):
        rows = 8192 if step_idx % 2 == 0 else 140
        seq_len = 8192 + step_idx * 128
        gather_len = rows + 127
        comp = {1: seq_len, 2: seq_len // 2}
        got = vsp._cached_chunk_tensors(device, rows, seq_len, gather_len, comp)
        ref = vsp.chunk_tensors(device, rows, seq_len, gather_len, comp)
        assert torch.equal(got["seq_lens"], ref["seq_lens"])
        assert torch.equal(got["gather_lens"], ref["gather_lens"])
        assert torch.equal(got["query_start_loc"], ref["query_start_loc"])
        assert torch.equal(got["compressed_lens"][1], ref["compressed_lens"][1])
        assert torch.equal(got["compressed_lens"][2], ref["compressed_lens"][2])
        assert torch.equal(got["no_topk"], ref["no_topk"])
    rows_of = lambda starts: starts + 256  # noqa: E731
    for first, end in ((0, 64), (16, 48), (60, 64), (0, 1)):
        got_t = vsp._page_table(rows_of, first, end, 128, device, cache_key="cuda_win")
        ref_t = vsp._page_table(rows_of, first, end, 128, device)
        assert torch.equal(got_t, ref_t)
    vsp.clear_prefill_caches()


def test_hc_transition_preallocated_outputs_bit_exact_gpu(monkeypatch):
    from resin_models_cuda.deepseek_v41 import lane_m

    device = torch.device("cuda")
    # Disable deep_gemm large path in cuda-torch sandbox image so Triton _hc_transition_a/b runs directly
    monkeypatch.setenv("RESIN_M_HC_LARGE", "0")
    monkeypatch.setenv("RESIN_M_HC_FUSED", "0")
    monkeypatch.setenv("RESIN_M_HC_TF32", "1")
    monkeypatch.setenv("RESIN_M_HC_HOST_FAST", "1")
    monkeypatch.setenv("RESIN_M_PDL", "0")
    lane_m.flag.cache_clear()
    lane_m._cached_hc_knobs.cache_clear()

    dim, hc, nmix = 5120, 4, 24
    torch.manual_seed(99)
    fn = torch.randn(nmix, hc * dim, dtype=torch.float32, device=device) * 0.02
    scale = torch.tensor([0.1, 0.1, 0.1], dtype=torch.float32, device=device)
    base = torch.randn(nmix, dtype=torch.float32, device=device) * 0.05
    norm_w = torch.ones(dim, dtype=torch.bfloat16, device=device)

    for rows in (1, 16, 140, 256, 1024):
        out_in = torch.randn(rows, dim, dtype=torch.bfloat16, device=device) * 0.2
        res_in = torch.randn(rows, hc, dim, dtype=torch.bfloat16, device=device) * 0.2
        post_in = torch.full((rows, hc), 0.5, dtype=torch.float32, device=device)
        comb_in = torch.eye(hc, dtype=torch.float32, device=device).expand(rows, hc, hc).contiguous()
        pre_in = torch.full((rows, hc), 0.25, dtype=torch.float32, device=device)

        for has_post in (True, False):
            ref = lane_m.hc_transition(
                out_in if has_post else None,
                res_in,
                post_in if has_post else None,
                comb_in if has_post else None,
                pre_in,
                fn, scale, base, norm_w,
                norm_eps=1e-6, hc_eps=1e-6, iters=20,
            )
            ov = torch.empty(rows, dim, dtype=torch.bfloat16, device=device)
            ores = torch.empty(rows, hc, dim, dtype=torch.bfloat16, device=device)
            opre = torch.empty(rows, hc, dtype=torch.float32, device=device)
            opost = torch.empty(rows, hc, dtype=torch.float32, device=device)
            ocomb = torch.empty(rows, hc, hc, dtype=torch.float32, device=device)
            got = lane_m.hc_transition(
                out_in if has_post else None,
                res_in,
                post_in if has_post else None,
                comb_in if has_post else None,
                pre_in,
                fn, scale, base, norm_w,
                norm_eps=1e-6, hc_eps=1e-6, iters=20,
                out_val=ov,
                out_res=ores if has_post else None,
                out_pre=opre,
                out_post=opost,
                out_comb=ocomb,
            )
            assert got[0].data_ptr() == ov.data_ptr()
            if has_post:
                assert got[1].data_ptr() == ores.data_ptr()
            else:
                assert got[1].data_ptr() == res_in.data_ptr()
            assert got[2].data_ptr() == opre.data_ptr()
            assert got[3].data_ptr() == opost.data_ptr()
            assert got[4].data_ptr() == ocomb.data_ptr()
            for idx, (g, r) in enumerate(zip(got, ref, strict=True)):
                assert torch.equal(g, r), f"mismatch output[{idx}] at rows={rows}, has_post={has_post}"

    lane_m.flag.cache_clear()
    lane_m._cached_hc_knobs.cache_clear()


def test_coalesced_prefill_cuda_graph_capture_replay_0ulp_gpu(monkeypatch):
    """Real CUDA graph capture + replay via CudaGraphExecutor verifying 0-ULP parity on H200."""
    from resin.backend.cuda.graphs import CudaGraphExecutor
    from resin_models_cuda.deepseek_v41 import lane_m
    from resin_models_cuda.deepseek_v41.prefill_graphs import configure_coalesced_prefill_graphs

    device = torch.device("cuda")
    monkeypatch.setenv("RESIN_M_HC_LARGE", "0")
    monkeypatch.setenv("RESIN_M_HC_FUSED", "0")
    monkeypatch.setenv("RESIN_M_HC_TF32", "1")
    monkeypatch.setenv("RESIN_M_HC_HOST_FAST", "1")
    monkeypatch.setenv("RESIN_M_PDL", "0")
    lane_m.flag.cache_clear()
    lane_m._cached_hc_knobs.cache_clear()

    dim, hc, head_dim, n_heads, n_groups = 512, 4, 64, 8, 2
    n_layers = 4

    class _CudaMockLayer:
        def __init__(self, lid: int):
            self.layer_id = lid
            self.args = SimpleNamespace(dim=dim, hc_mult=hc, norm_eps=1e-6, hc_eps=1e-6, hc_sinkhorn_iters=20)
            self.engram = None
            torch.manual_seed(200 + lid)
            self.hc_attn_fn = torch.randn(24, hc * dim, dtype=torch.float32, device=device) * 0.02
            self.hc_attn_scale = torch.tensor([0.1, 0.1, 0.1], dtype=torch.float32, device=device)
            self.hc_attn_base = torch.randn(24, dtype=torch.float32, device=device) * 0.05
            self.attn_norm = SimpleNamespace(weight=torch.ones(dim, dtype=torch.bfloat16, device=device))
            self.hc_ffn_fn = torch.randn(24, hc * dim, dtype=torch.float32, device=device) * 0.02
            self.hc_ffn_scale = torch.tensor([0.1, 0.1, 0.1], dtype=torch.float32, device=device)
            self.hc_ffn_base = torch.randn(24, dtype=torch.float32, device=device) * 0.05
            self.ffn_norm = SimpleNamespace(weight=torch.ones(dim, dtype=torch.bfloat16, device=device))
            self.w_qkv = torch.randn(head_dim + 64, dim, dtype=torch.bfloat16, device=device) * 0.05
            self.w_qb = torch.randn(n_heads * head_dim, 64, dtype=torch.bfloat16, device=device) * 0.05
            self.w_wo = torch.randn(dim, n_heads * head_dim, dtype=torch.bfloat16, device=device) * 0.05
            self.w_ffn = torch.randn(dim, dim, dtype=torch.bfloat16, device=device) * 0.05
            self.attn = SimpleNamespace(
                layer_id=lid, dim=dim, head_dim=head_dim,
                n_local_heads=n_heads, n_local_groups=n_groups,
                _project=self._project, project_query=self._project_query,
                wo_a=lambda x: x, wo_b=lambda x: x @ self.w_wo.T,
            )

        def _project(self, hidden):
            p = hidden @ self.w_qkv.T
            return p[..., :64], p[..., 64:]

        def _project_query(self, qr):
            return qr @ self.w_qb.T, None

        def _fused_transition(self, output, residual, post, comb, pre_shift, name, **out_kwargs):
            return lane_m.hc_transition(
                output, residual, post, comb, pre_shift,
                getattr(self, f"hc_{name}_fn"),
                getattr(self, f"hc_{name}_scale"),
                getattr(self, f"hc_{name}_base"),
                getattr(self, f"{name}_norm").weight,
                norm_eps=1e-6, hc_eps=1e-6, iters=20,
                **out_kwargs,
            )

        def ffn(self, x, ids):
            scale = (1.0 + (ids.reshape(-1) % 3).to(torch.bfloat16) * 0.1).unsqueeze(-1)
            return ((x.reshape(-1, dim) @ self.w_ffn.T) * scale).view_as(x)

    class _CudaTestRunner:
        def __init__(self):
            self.device = device
            self.cuda_graph_prefill = "breakable"
            self._prefill_graph_active = True
            self._distributed_prefill_scope = False
            self._distributed_prefill_bucket = None
            self._distributed_prefill_region_buckets = {}
            self._parallel_graph_groups = None
            self._parallel_graph_model = None
            self._prefill_tensor_graphs = {}
            self._executor = CudaGraphExecutor(device, {}, synchronize_failure=lambda: torch.cuda.synchronize(device))

        def _require_cuda_graph_executor(self):
            return self._executor

        def _parallel_graph_capacity(self, capacity, *, valid_rows=None):
            return nullcontext()

        def _run_cuda_graph(self, mode, shape, inputs):
            return self._executor.mode(mode).run(shape, inputs)

        def _cuda_graph_fallback(self, mode, reason):
            raise AssertionError(f"unexpected fallback {mode}: {reason}")

    layers = tuple(_CudaMockLayer(i) for i in range(n_layers))
    model = SimpleNamespace(layers=layers, args=SimpleNamespace(dim=dim), hc_mult=hc, target_layer_ids=frozenset())
    runner = _CudaTestRunner()
    pool, pre_g, post_g = configure_coalesced_prefill_graphs(runner, model, max_tokens=256)
    # CudaGraphExecutor.capture_all runs 3 warmups + capture + replay + torch.equal check on EVERY shape!
    runner._executor.capture_all()

    def run_stack(tokens: int, use_graph: bool):
        runner._prefill_graph_active = use_graph
        torch.manual_seed(55)
        hidden = torch.randn((1, tokens, hc, dim), dtype=torch.bfloat16, device=device)
        pre = torch.full((1, tokens, hc), 0.25, dtype=torch.float32, device=device)
        ids = torch.arange(tokens, dtype=torch.int64, device=device)[None]
        for layer in layers:
            res, attn_pre, post, comb, kv, q, idx_q, idx_w, val_k = layer.prefill_pre_attn(hidden, pre)
            attn_raw = q.squeeze(0).reshape(tokens, n_groups, n_heads // n_groups * head_dim) * 0.5
            if use_graph:
                pool.attn_out_buf[:tokens].copy_(attn_raw)
                attn_out = pool.attn_out_buf[:tokens]
            else:
                attn_out = attn_raw
            hidden, pre = layer.prefill_post_attn(attn_out, res, attn_pre, post, comb, ids)
        torch.cuda.synchronize(device)
        return hidden.clone(), pre.residual.clone()

    # Exact buckets: 0-ULP bit-exact between CUDA graph replay and eager!
    for tokens in (1, 16, 128, 160, 256):
        pool.attn_out_buf.fill_(float("nan"))
        g_h, g_res = run_stack(tokens, use_graph=True)
        e_h, e_res = run_stack(tokens, use_graph=False)
        assert torch.equal(g_h, e_h), f"graph vs eager hidden mismatch at exact tokens={tokens}"
        assert torch.equal(g_res, e_res), f"graph vs eager residual mismatch at exact tokens={tokens}"

    # Padded ragged length (140 -> bucket 160): finite, zero NaN tail, and matches eager closely (exact on row-independent ops)
    pool.attn_out_buf.fill_(float("nan"))
    g_h, g_res = run_stack(140, use_graph=True)
    e_h, e_res = run_stack(140, use_graph=False)
    assert torch.isfinite(g_h).all() and torch.isfinite(g_res).all()
    assert torch.equal(pool.attn_out_buf[140:160], torch.zeros_like(pool.attn_out_buf[140:160]))
    max_diff = float((g_h.float() - e_h.float()).abs().max().item())
    assert max_diff < 1e-2, f"unexpected diff at padded tokens=140: {max_diff}"

    # inference_mode() + YOCO index_select compaction must not crash on inference-tensor ids
    with torch.inference_mode():
        runner._prefill_graph_active = True
        torch.manual_seed(66)
        hidden = torch.randn((1, 16, hc, dim), dtype=torch.bfloat16, device=device)
        pre = torch.full((1, 16, hc), 0.25, dtype=torch.float32, device=device)
        ids = torch.arange(16, dtype=torch.int64, device=device)[None]
        replay_idx = torch.arange(10, 16, dtype=torch.long, device=device)
        for idx_l, layer in enumerate(layers):
            if idx_l == 2:
                hidden = hidden.index_select(1, replay_idx)
                pre = type(pre)(*(v.index_select(1, replay_idx) for v in (pre.residual, pre.pre, pre.post, pre.comb)))
                ids = ids.index_select(1, replay_idx)
            toks = hidden.shape[1]
            res, attn_pre, post, comb, kv, q, _, _, _ = layer.prefill_pre_attn(hidden, pre)
            attn_raw = q.squeeze(0).reshape(toks, n_groups, n_heads // n_groups * head_dim) * 0.5
            pool.attn_out_buf[:toks].copy_(attn_raw)
            hidden, pre = layer.prefill_post_attn(pool.attn_out_buf[:toks], res, attn_pre, post, comb, ids)
        torch.cuda.synchronize(device)
        assert hidden.shape == (1, 6, dim) and torch.isfinite(hidden).all()

    pre_g.clear()
    post_g.clear()
    runner._executor.close()
    pool.clear()
    lane_m.flag.cache_clear()
    lane_m._cached_hc_knobs.cache_clear()


if __name__ == "__main__":
    assert torch.cuda.is_available(), "CUDA GPU required"
    tests = [
        ("combine_topk_swa_indices", lambda: test_combine_topk_swa_indices_fused_tail_and_valid_rows_gpu()),
        ("rope_rows_strided_out", lambda: test_rope_rows_strided_out_of_place_gpu()),
        ("cached_chunk_tensors", lambda: test_cached_chunk_tensors_race_free_cuda()),
    ]
    results = {}
    for name, fn in tests:
        t0 = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        results[name] = {"ok": True, "s": round(time.perf_counter() - t0, 3)}
    for name, fn in [
        ("hc_transition_prealloc", test_hc_transition_preallocated_outputs_bit_exact_gpu),
        ("coalesced_prefill_graph_0ulp", test_coalesced_prefill_cuda_graph_capture_replay_0ulp_gpu),
    ]:
        patch = _EnvPatch()
        t0 = time.perf_counter()
        try:
            fn(patch)
            torch.cuda.synchronize()
            results[name] = {"ok": True, "s": round(time.perf_counter() - t0, 3)}
        finally:
            patch.undo()
    print(json.dumps({"ok": True, "device": torch.cuda.get_device_name(0), "tests": results}, indent=2))
