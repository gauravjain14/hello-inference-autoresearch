"""CPU unit tests and negative control for DeepSeek-V4.1 prefill runtime optimizations:
  1. TP4 skip_placeholder (stop_at_boundary in _run_layers & DeepSeekV41CudaRunner._stops_at_boundary)
  2. NvlinkAllReduce 84 MiB workspace cap + chunked slicing above max_token_num
  3. Coalesced two-region prefill CUDA graphs (PrefillBufferPool, CoalescedPreAttnGraphs, CoalescedPostAttnGraphs)
  4. Cached prefill metadata (_cached_chunk_tensors, _page_table cache, _padded_sink cache)
"""
from __future__ import annotations

import importlib
import os
import sys
import types
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

_REPO_RESIN = Path(__file__).resolve().parents[3]
for _p in (str(_REPO_RESIN), str(_REPO_RESIN / "models" / "cuda")):
    if _p not in sys.path:
        sys.path.insert(0, _p)


def _install_optional_cpu_stubs() -> None:
    """Stub GPU/Rust-only packages absent in CPU-only test environments while loading real Python modules."""
    import inspect

    for _dtype_name in ("float8_e8m0fnu", "float4_e2m1fn_x2", "float8_e4m3fn"):
        if not hasattr(torch, _dtype_name):
            setattr(torch, _dtype_name, torch.uint8)
    _orig_compile = getattr(torch, "compile", None)
    if _orig_compile is not None and "recompile_limit" not in inspect.signature(_orig_compile).parameters:
        def _compat_compile(model=None, *args, **kwargs):
            kwargs.pop("recompile_limit", None)
            if model is None:
                return lambda fn: fn
            return _orig_compile(model, *args, **kwargs)
        torch.compile = _compat_compile  # type: ignore[assignment]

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
            resin_pkg.__version__ = "0.0.0-cpu-stub"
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

    try:
        importlib.import_module("triton")
    except Exception:
        triton_mod = types.ModuleType("triton")
        triton_mod.jit = lambda fn=None, **kw: fn if fn is not None else (lambda f: f)
        triton_mod.autotune = lambda *a, **kw: (lambda fn: fn)
        triton_mod.Config = lambda *a, **kw: None
        triton_mod.cdiv = lambda a, b: (a + b - 1) // b
        triton_lang = types.ModuleType("triton.language")
        triton_lang.constexpr = object
        triton_mod.language = triton_lang
        sys.modules["triton"] = triton_mod
        sys.modules["triton.language"] = triton_lang

    try:
        importlib.import_module("tokenizers")
    except Exception:
        tok_mod = types.ModuleType("tokenizers")
        tok_mod.Tokenizer = type("Tokenizer", (), {})
        sys.modules["tokenizers"] = tok_mod


_install_optional_cpu_stubs()


# ---------------------------------------------------------------------------
# 1. TP4 skip_placeholder (stop_at_boundary in _run_layers)
# ---------------------------------------------------------------------------


class _DummyMetadata:
    def __init__(self, positions: torch.Tensor):
        self.positions = positions
        self.context_lens = positions + 1
        self.valid_token_mask = torch.ones_like(positions, dtype=torch.bool).flatten()
        self.slot_mapping_store_swa = positions.clone()
        self.kv_swa_index = positions[..., None].clone()
        self.positions_c = {1: positions.clone()}
        self.slot_mapping_store_ca = {1: positions.clone()}
        self.klen = {1: positions + 1}
        self.state_block_idx = positions.clone()
        self.query_indices = torch.zeros_like(positions).flatten()
        self.block_tables = torch.zeros((positions.numel(), 1), dtype=torch.int32)
        self.draft_slots = positions.clone()
        self.draft_indices = positions[..., None].clone()


class _DummyCache:
    def __init__(self):
        self.shared_kv_writes: list[tuple[int, torch.Tensor]] = []

    def prepare_metadata(self, positions: torch.Tensor):
        return _DummyMetadata(positions)


class _DummyAttn:
    def __init__(self, layer_id: int, dim: int, cache_log: list):
        self.layer_id = layer_id
        self.dim = dim
        self.cache_log = cache_log
        self.forward_calls = 0

    def prepare_shared_kv(self, full_value, positions, cache, runtime):
        self.cache_log.append((self.layer_id, full_value.detach().clone()))
        cache.shared_kv_writes.append((self.layer_id, full_value.detach().clone()))
        runtime.setdefault("full_index_kv_stored", set()).add(self.layer_id)

    def __call__(self, value, positions, capacity, cache, runtime, cp=None, *, prefill=False):
        self.forward_calls += 1
        return value * 0.5


class _DummyBlock:
    def __init__(self, layer_id: int, dim: int, cache_log: list):
        self.layer_id = layer_id
        self.engram = None
        self.prefill_pre_attn = None
        self.prefill_post_attn = None
        self.attn = _DummyAttn(layer_id, dim, cache_log)
        self.forward_calls = 0

    def attn_norm(self, x):
        return x

    def attention_input(self, hidden, pre):
        return hidden

    def __call__(self, hidden, pre, ids, attention, *, prefill=False):
        self.forward_calls += 1
        out = attention(hidden.mean(-2))
        return hidden + out.unsqueeze(-2) * 0.1, pre


def _make_dummy_transformer(*, n_layers: int = 6, boundary: int = 3, attn_dp: int = 1, dim: int = 16):
    from resin_models_cuda.deepseek_v41.model import Transformer

    cache_log: list = []
    model = object.__new__(Transformer)
    model.args = SimpleNamespace(dim=dim, image_token_id=999999)
    model.hc_mult = 4
    model.vision = None
    model.engram_hash = None
    model.engram_runtime = None
    model.target_layer_ids = frozenset({n_layers - 1})
    model.prefill_boundary = boundary
    model.cp_partition = "attention"
    model.cp_min_rows_per_rank = 256
    model.parallel_groups = SimpleNamespace(
        cp=SimpleNamespace(size=1),
        attn_dp=SimpleNamespace(size=attn_dp),
        distributed=None,
    )
    torch.manual_seed(42)
    embed_w = torch.randn(64, dim)
    model.embed = lambda ids: embed_w[ids]
    model.layers = [_DummyBlock(i, dim, cache_log) for i in range(n_layers)]
    model.norm = lambda x: x
    model.head = lambda x, full_logits=False: x if full_logits else x[:, -1]
    return model, cache_log


def test_skip_placeholder_tp4_stops_at_boundary_and_matches_shared_kv(monkeypatch):
    """Non-final chunk on TP4 (cp=1, attn_dp=1) stops right after prepare_shared_kv at prefill_boundary."""
    from resin_models_cuda.deepseek_v41 import lane_m

    ids = torch.arange(8, dtype=torch.long)[None]

    # Baseline: skip_placeholder=0 runs all layers including consumer placeholder
    monkeypatch.setenv("RESIN_STACK_SKIP_PLACEHOLDER", "0")
    lane_m.flag.cache_clear()
    m0, log0 = _make_dummy_transformer(n_layers=6, boundary=3, attn_dp=1)
    c0 = _DummyCache()
    out0, main0 = m0.forward_prefill(ids, 0, cache=c0, replay_start=16, compact_replay=True)
    assert all(layer.forward_calls == 1 for layer in m0.layers)
    assert main0 is not None

    # Candidate: skip_placeholder=1 stops after boundary layer's prepare_shared_kv
    monkeypatch.setenv("RESIN_STACK_SKIP_PLACEHOLDER", "1")
    lane_m.flag.cache_clear()
    m1, log1 = _make_dummy_transformer(n_layers=6, boundary=3, attn_dp=1)
    c1 = _DummyCache()
    out1, main1 = m1.forward_prefill(ids, 0, cache=c1, replay_start=16, compact_replay=True)
    assert [layer.forward_calls for layer in m1.layers] == [1, 1, 1, 0, 0, 0]
    assert main1 is None
    assert out1.shape == out0.shape
    # Producer shared C1 KV written at boundary is bit-identical
    assert len(log1) == len(log0) == 1
    assert log1[0][0] == log0[0][0] == 3
    assert torch.equal(log1[0][1], log0[0][1])

    # Guard checks: return_hidden=True, attn_dp>1, or final chunk (replay_start < end) MUST NOT stop early
    m_ret, _ = _make_dummy_transformer(n_layers=6, boundary=3, attn_dp=1)
    _, main_ret = m_ret.forward_prefill(ids, 0, cache=_DummyCache(), replay_start=16, compact_replay=True, return_hidden=True)
    assert [layer.forward_calls for layer in m_ret.layers] == [1, 1, 1, 1, 1, 1]
    assert main_ret is not None

    m_dp, _ = _make_dummy_transformer(n_layers=6, boundary=3, attn_dp=2)
    _, main_dp = m_dp.forward_prefill(ids, 0, cache=_DummyCache(), replay_start=16, compact_replay=True)
    assert [layer.forward_calls for layer in m_dp.layers] == [1, 1, 1, 1, 1, 1]
    assert main_dp is not None

    m_final, _ = _make_dummy_transformer(n_layers=6, boundary=3, attn_dp=1)
    _, main_final = m_final.forward_prefill(ids, 0, cache=_DummyCache(), replay_start=6, compact_replay=True)
    assert [layer.forward_calls for layer in m_final.layers] == [1, 1, 1, 1, 1, 1]
    assert main_final is not None
    lane_m.flag.cache_clear()


def test_runner_stops_at_boundary_matches_model_conditions(monkeypatch):
    from resin_models_cuda.deepseek_v41 import lane_m
    from resin_models_cuda.deepseek_v41.cuda import DeepSeekV41CudaRunner

    monkeypatch.setenv("RESIN_STACK_SKIP_PLACEHOLDER", "1")
    lane_m.flag.cache_clear()
    runner = object.__new__(DeepSeekV41CudaRunner)
    runner._model = SimpleNamespace(prefill_boundary=20)
    runner.parallel_groups = SimpleNamespace(attn_dp=SimpleNamespace(size=1))

    ids = torch.zeros((1, 8192), dtype=torch.long)
    opts = {"replay_start": 16000, "compact_replay": True, "return_hidden": False}
    assert runner._stops_at_boundary(ids, 0, opts) is True
    assert runner._stops_at_boundary(ids, 8192, opts) is False
    assert runner._stops_at_boundary(ids, 0, {**opts, "return_hidden": True}) is False
    assert runner._stops_at_boundary(ids, 0, {**opts, "compact_replay": False}) is False
    runner.parallel_groups = SimpleNamespace(attn_dp=SimpleNamespace(size=2))
    assert runner._stops_at_boundary(ids, 0, opts) is False
    lane_m.flag.cache_clear()


# ---------------------------------------------------------------------------
# 2. NvlinkAllReduce cap & chunked slicing
# ---------------------------------------------------------------------------


def test_nvlink_allreduce_default_cap_and_chunked_slicing():
    from resin_models_cuda.deepseek_v41 import nvlink_allreduce

    # Default cap covers 8192 BF16 rows of width 5120 (80 MiB <= 84 MiB)
    assert nvlink_allreduce.DEFAULT_MAX_BYTES >= 8192 * 5120 * 2

    # Chunked slicing through FlashInfer wrapper when rows > max_token_num
    calls: list[int] = []

    class _FakeFI:
        dtype = torch.bfloat16
        max_token_num = 16

        def sum(self, t: torch.Tensor) -> torch.Tensor:
            calls.append(t.shape[0])
            return t * 4.0

    ar = object.__new__(nvlink_allreduce.NvlinkAllReduce)
    ar._buf = None
    ar._flashinfer = _FakeFI()
    ar.hidden_dim = 32
    ar.max_bytes = 16 * 32 * 2
    ar.group = None

    x = torch.randn((40, 32), dtype=torch.bfloat16)
    y = ar(x)
    assert calls == [16, 16, 8]
    assert torch.equal(y, x * 4.0)


# ---------------------------------------------------------------------------
# 3. Coalesced two-region prefill graphs (buffer pool, padding tail, parity)
# ---------------------------------------------------------------------------


class _FakeGraphExecutor:
    """CPU stand-in for CudaGraphExecutor that validates step.inputs/output and replays launch()."""

    def __init__(self):
        self.modes = {}
        self.steps = {}
        self.replays = 0

    def add_mode(self, name, mode):
        self.modes[name] = mode

    def capture_all(self):
        for name, mode in self.modes.items():
            for shape in mode.shapes:
                step = mode.build(shape)
                # Verify launch() never mutates its own inputs (required for eager-vs-graph validation)
                snap = {k: v.clone() for k, v in step.inputs.items()}
                step.launch()
                for k, v in snap.items():
                    assert torch.equal(step.inputs[k], v), f"mode={name} shape={shape} mutated input {k}"
                self.steps[(name, shape)] = step

    def run(self, name, shape, inputs):
        step = self.steps[(name, shape)]
        assert step.inputs is inputs
        step.launch()
        self.replays += 1
        return step.output


class _FakePrefillRunner:
    def __init__(self, device=torch.device("cpu")):
        self.device = device
        self.cuda_graph_prefill = "breakable"
        self._prefill_graph_active = True
        self._distributed_prefill_scope = False
        self._distributed_prefill_bucket = None
        self._distributed_prefill_region_buckets = {}
        self._parallel_graph_groups = None
        self._parallel_graph_model = None
        self._executor = _FakeGraphExecutor()
        self._prefill_tensor_graphs = {}
        self.fallbacks = []

    def _require_cuda_graph_executor(self):
        return self._executor

    def _parallel_graph_capacity(self, capacity, *, valid_rows=None):
        return nullcontext()

    def _run_cuda_graph(self, mode, shape, inputs):
        return self._executor.run(mode, shape, inputs)

    def _cuda_graph_fallback(self, mode, reason):
        self.fallbacks.append((mode, reason))


class _MockLayer:
    def __init__(self, layer_id: int, dim: int, hc: int, head_dim: int, n_heads: int, n_groups: int):
        self.layer_id = layer_id
        self.args = SimpleNamespace(dim=dim, hc_mult=hc)
        self.engram = None
        torch.manual_seed(100 + layer_id)
        self.w_qkv = torch.randn(head_dim + 16, dim, dtype=torch.bfloat16) * 0.05
        self.w_qb = torch.randn(n_heads * head_dim, 16, dtype=torch.bfloat16) * 0.05
        self.w_wo = torch.randn(dim, n_heads * head_dim, dtype=torch.bfloat16) * 0.05
        self.w_ffn = torch.randn(dim, dim, dtype=torch.bfloat16) * 0.05
        self.attn = SimpleNamespace(
            layer_id=layer_id,
            dim=dim,
            head_dim=head_dim,
            n_local_heads=n_heads,
            n_local_groups=n_groups,
            _project=self._project,
            project_query=self._project_query,
            wo_a=lambda x: x,
            wo_b=lambda x: x @ self.w_wo.T,
        )

    def _project(self, hidden):
        proj = hidden @ self.w_qkv.T
        return proj[..., :16], proj[..., 16:]

    def _project_query(self, qr):
        return qr @ self.w_qb.T, None

    def _fused_transition(
        self, output, residual, post, comb, pre_shift, name,
        *, out_val=None, out_res=None, out_pre=None, out_post=None, out_comb=None,
    ):
        rows = residual.shape[-3]
        hc, dim = residual.shape[-2], residual.shape[-1]
        lead = residual.shape[:-2]
        res_f = residual.reshape(rows, hc, dim).float()
        if output is not None:
            o = output.reshape(rows, dim).float()
            p = post.reshape(rows, hc, 1).float()
            c = comb.reshape(rows, hc, hc).float()
            new_res = (p * o[:, None, :] + torch.einsum("rij,rid->rjd", c, res_f)).to(torch.bfloat16)
            if out_res is not None:
                out_res.copy_(new_res)
                new_res = out_res
        else:
            new_res = residual.reshape(rows, hc, dim)
        val = (new_res.float() * pre_shift.reshape(rows, hc, 1).float()).sum(-2).to(torch.bfloat16)
        if out_val is not None:
            out_val.copy_(val)
            val = out_val
        pre_n = torch.full((rows, hc), 0.25, dtype=torch.float32)
        post_n = torch.full((rows, hc), 0.5, dtype=torch.float32)
        comb_n = torch.eye(hc, dtype=torch.float32).unsqueeze(0).expand(rows, hc, hc).contiguous()
        if out_pre is not None:
            out_pre.copy_(pre_n)
            pre_n = out_pre
        if out_post is not None:
            out_post.copy_(post_n)
            post_n = out_post
        if out_comb is not None:
            out_comb.copy_(comb_n)
            comb_n = out_comb
        return (
            val.view(*lead, dim),
            new_res.view(*lead, hc, dim),
            pre_n.view(*lead, hc),
            post_n.view(*lead, hc),
            comb_n.view(*lead, hc, hc),
        )

    def ffn(self, x, ids):
        # Row-independent FFN using token id parity (tests ids staging too)
        scale = (1.0 + (ids.reshape(-1) % 3).to(torch.bfloat16) * 0.1).unsqueeze(-1)
        out = (x.reshape(-1, x.shape[-1]) @ self.w_ffn.T) * scale
        return out.view_as(x)


def test_coalesced_prefill_graphs_parity_and_padding_tail_zeroing():
    """Coalesced 2-region prefill graphs match eager bit-for-bit across exact and ragged padded lengths,
    and zero poisoned padding tails when attn_out_buf is reused across smaller chunks."""
    from resin_models_cuda.deepseek_v41.prefill_graphs import configure_coalesced_prefill_graphs

    dim, hc, head_dim, n_heads, n_groups = 16, 4, 8, 4, 2
    layers = tuple(_MockLayer(i, dim, hc, head_dim, n_heads, n_groups) for i in range(3))
    model = SimpleNamespace(
        layers=layers,
        args=SimpleNamespace(dim=dim),
        hc_mult=hc,
        target_layer_ids=frozenset(),
    )
    runner = _FakePrefillRunner()
    pool, pre_g, post_g = configure_coalesced_prefill_graphs(runner, model, max_tokens=16)
    runner._executor.capture_all()

    # Poison the entire attn_out_buf with NaN before a ragged 5-token chunk (bucket 8).
    # If stage(track_tail=False) fails to zero [5:8] when attn_out aliases attn_out_buf[:5],
    # finish_output or downstream rows will observe NaNs in the buffer tail!
    pool.attn_out_buf.fill_(float("nan"))

    def run_stack(tokens: int, use_graph: bool, *, alias_attn_out: bool):
        runner._prefill_graph_active = use_graph
        torch.manual_seed(77)
        hidden = torch.randn((1, tokens, hc, dim), dtype=torch.bfloat16)
        pre = torch.full((1, tokens, hc), 0.25, dtype=torch.float32)
        ids = torch.arange(tokens, dtype=torch.int64)[None]
        for layer in layers:
            res, attn_pre, post, comb, kv, q, idx_q, idx_w, val_k = layer.prefill_pre_attn(hidden, pre)
            attn_raw = q.squeeze(0).reshape(tokens, n_groups, n_heads // n_groups * head_dim) * 0.5
            if alias_attn_out:
                # Simulate rope_rows(..., out=pool.attn_out_buf[:tokens]) direct write
                pool.attn_out_buf[:tokens].copy_(attn_raw)
                attn_out = pool.attn_out_buf[:tokens]
            else:
                attn_out = attn_raw
            hidden, pre = layer.prefill_post_attn(attn_out, res, attn_pre, post, comb, ids)
        return hidden.clone(), pre.residual.clone()

    for tokens in (1, 5, 8, 13, 16):
        pool.attn_out_buf.fill_(float("nan"))
        g_h, g_res = run_stack(tokens, use_graph=True, alias_attn_out=True)
        # Verify the padding tail of attn_out_buf was zeroed (no lingering NaNs in [tokens:bucket])
        bucket = next(b for b in post_g.buckets if b >= tokens)
        if tokens < bucket:
            assert torch.equal(pool.attn_out_buf[tokens:bucket], torch.zeros_like(pool.attn_out_buf[tokens:bucket]))
        e_h, e_res = run_stack(tokens, use_graph=False, alias_attn_out=False)
        assert torch.isfinite(g_h).all() and torch.isfinite(g_res).all()
        assert torch.equal(g_h, e_h), f"hidden mismatch at tokens={tokens}"
        assert torch.equal(g_res, e_res), f"residual mismatch at tokens={tokens}"

    # Verify inference_mode() + YOCO index_select compaction (F1: no ._version crash on inference ids)
    with torch.inference_mode():
        torch.manual_seed(88)
        hidden = torch.randn((1, 8, hc, dim), dtype=torch.bfloat16)
        pre = torch.full((1, 8, hc), 0.25, dtype=torch.float32)
        ids = torch.arange(8, dtype=torch.int64)[None]
        replay_idx = torch.tensor([5, 6, 7], dtype=torch.long)
        runner._prefill_graph_active = True
        for idx_l, layer in enumerate(layers):
            if idx_l == 1:
                hidden = hidden.index_select(1, replay_idx)
                pre = type(pre)(*(v.index_select(1, replay_idx) for v in (pre.residual, pre.pre, pre.post, pre.comb)))
                ids = ids.index_select(1, replay_idx)
            toks = hidden.shape[1]
            res, attn_pre, post, comb, kv, q, _, _, _ = layer.prefill_pre_attn(hidden, pre)
            attn_raw = q.squeeze(0).reshape(toks, n_groups, n_heads // n_groups * head_dim) * 0.5
            hidden, pre = layer.prefill_post_attn(attn_raw, res, attn_pre, post, comb, ids)
        assert hidden.shape == (1, 3, dim) and torch.isfinite(hidden).all()

    # Verify invoke_empty (layer.prefill_ffn) preserves non-empty rows instead of dropping them (F4)
    x_nonempty = torch.randn((4, dim), dtype=torch.bfloat16)
    ids_nonempty = torch.arange(4, dtype=torch.int64)
    got_nonempty = layers[0].prefill_ffn(x_nonempty, ids_nonempty)
    ref_nonempty = layers[0].ffn(x_nonempty, ids_nonempty)
    assert torch.equal(got_nonempty, ref_nonempty)

    # Verify clear() releases step input references and pool buffers (F6)
    pre_g.clear()
    post_g.clear()
    pool.clear()
    assert not pre_g._step_inputs and not post_g._step_inputs
    assert pool.attn_out_buf is None


def test_nvlink_allreduce_cross_rank_agreement(monkeypatch):
    """Cross-rank max_bytes mismatch raises ValueError; rank-local init failure agrees on fallback (F2)."""
    from resin_models_cuda.deepseek_v41 import nvlink_allreduce

    # Simulate rank-0 max_bytes=84MiB vs rank-1 max_bytes=48MiB via dist.all_reduce MIN
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)

    def _mismatch_reduce(t, op=None, group=None):
        # min(84M, 48M) = 48M, min(-84M, -48M) = -84M -> lo != hi
        t[0] = 48 * 1024 * 1024
        t[1] = -84 * 1024 * 1024

    monkeypatch.setattr(torch.distributed, "all_reduce", _mismatch_reduce)
    with pytest.raises(ValueError, match="must match across ranks"):
        nvlink_allreduce._agree_equal_int(object(), torch.device("cpu"), 84 * 1024 * 1024, "RESIN_M_NVLINK_AR_MAX_BYTES")

    # Simulate one peer failing local_ok=False -> _agree_all_ok returns False on every rank
    def _peer_failed(t, op=None, group=None):
        t.fill_(0)

    monkeypatch.setattr(torch.distributed, "all_reduce", _peer_failed)
    assert nvlink_allreduce._agree_all_ok(object(), torch.device("cpu"), True) is False


# ---------------------------------------------------------------------------
# 4. Cached prefill metadata (vllm_sparse_prefill)
# ---------------------------------------------------------------------------


def test_vllm_sparse_prefill_cached_tables_and_sink():
    from resin_models_cuda.deepseek_v41.sm90 import vllm_sparse_prefill as vsp

    dev = torch.device("cpu")
    # _cached_chunk_tensors matches fresh chunk_tensors across varying chunk shapes
    for rows, seq_len, gather_len, comp in [
        (8192, 8192, 8192, {1: 8192, 2: 4096}),
        (140, 8192, 267, {1: 8192, 2: 4096}),
        (33, 512, 160, {2: 256}),
    ]:
        ref = vsp.chunk_tensors(dev, rows, seq_len, gather_len, comp)
        got = vsp._cached_chunk_tensors(dev, rows, seq_len, gather_len, comp)
        for key in ("seq_lens", "gather_lens", "query_start_loc", "no_topk"):
            assert torch.equal(got[key], ref[key])
        assert set(got["compressed_lens"]) == set(ref["compressed_lens"])
        for r in comp:
            assert torch.equal(got["compressed_lens"][r], ref["compressed_lens"][r])

    # _page_table with cache_key matches fresh _page_table, including zeroing [:first] after shrink
    rows_of = lambda starts: starts + 256  # noqa: E731
    t_big = vsp._page_table(rows_of, 0, 10, 128, dev, cache_key="test_win")
    t_big_ref = vsp._page_table(rows_of, 0, 10, 128, dev)
    assert torch.equal(t_big, t_big_ref)
    t_sub = vsp._page_table(rows_of, 4, 8, 128, dev, cache_key="test_win")
    t_sub_ref = vsp._page_table(rows_of, 4, 8, 128, dev)
    assert torch.equal(t_sub, t_sub_ref)

    # _padded_sink caches and invalidates on in-place parameter update, and handles inference tensors (F5)
    sink = torch.randn(16, dtype=torch.bfloat16)
    s1 = vsp._padded_sink(sink, 64)
    s2 = vsp._padded_sink(sink, 64)
    assert s1.data_ptr() == s2.data_ptr()
    assert torch.equal(s1[:16], sink.float())
    assert torch.equal(s1[16:], torch.zeros(48, dtype=torch.float32))
    sink.add_(1.0)
    s3 = vsp._padded_sink(sink, 64)
    assert torch.equal(s3[:16], sink.float())
    with torch.inference_mode():
        inf_sink = torch.randn(16, dtype=torch.bfloat16)
        s_inf = vsp._padded_sink(inf_sink, 64)
        assert torch.equal(s_inf[:16], inf_sink.float())
        assert torch.equal(s_inf[16:], torch.zeros(48, dtype=torch.float32))
    vsp.clear_prefill_caches()
