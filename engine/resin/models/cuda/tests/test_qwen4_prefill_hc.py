"""Qwen4 prefill with fused hyper-connections (RESIN_QWEN4_HC_PREFILL=fused) against the reference prompt path.

``Qwen4TextModel.forward`` (``resin_models_cuda/qwen4/model.py``, loaded from this checkout) runs twice on one tiny
model: once with ``hc_prefill = "reference"`` (``Qwen4GatedResidual.forward`` + ``inject`` as PyTorch ops) and once
with ``"fused"`` (``_prefill_fused``: each block's inject carried as ``pending`` into the next hyper-connection, the
pending inject flushed before a PLE layer, the final mixer's injected stream returned as the drafter's multi stream).
The hyper-connections are the real modules; the blocks (GDN, attention, MoE, PLE) are deterministic stand-ins with
the engine's call signatures that record their inputs. Every returned tensor (hidden, GDN recurrent and convolution
states, PLE state, multi stream) and every block input (what attention would write to the KV cache) must agree.
The PLE stand-in reads the hyper state, so a pending inject applied after it (or never) changes the result.
Negative control: plants/qwen4_prefill_hc_no_ple_flush.patch.

CPU: ``hyper_decode`` runs its PyTorch forms (FP32), so the two paths must agree to FP32 rounding. GPU: the Triton
kernels and cuBLAS (BF16), at a decode-sized (40) and a prompt-sized (300) token count, within BF16 rounding.
Engine modules besides model, config, hyper, indexing, packing, pdl, norms and moe_decode are stand-ins.
"""

from __future__ import annotations

import importlib.util
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch import nn

pytest.importorskip("triton.language")

_MODELS = Path(__file__).resolve().parents[1]  # engine/resin/models/cuda
_QWEN4 = _MODELS / "resin_models_cuda" / "qwen4"
HIDDEN, STREAMS, LOWRANK, VOCAB = 16, 4, 8, 50  # the CPU model; the GPU one has the checkpoint's HC geometry
LAYER_TYPES = ("linear_attention", "full_attention", "linear_attention", "full_attention")
PLE_LAYER = 2  # zero-based; a pending inject exists when it runs


def _load_model_module():
    """model.py with package shells over the real folders; attention and moe (native imports) are stand-ins."""
    names = ("resin_models_cuda", "resin_models_cuda.qwen4")
    saved = {name: module for name, module in sys.modules.items() if name.startswith("resin_models_cuda")}
    package = types.ModuleType(names[0])
    package.__path__ = [str(_MODELS / "resin_models_cuda")]
    qwen4 = types.ModuleType(names[1])
    qwen4.__path__ = [str(_QWEN4)]
    attention = types.ModuleType("resin_models_cuda.qwen4.attention")
    attention.apply_partial_rotary = None
    attention.rms_norm_one_centered = None
    moe = types.ModuleType("resin_models_cuda.qwen4.moe")
    moe.fused_experts_fp8 = None
    for name in list(saved):
        del sys.modules[name]
    sys.modules.update({names[0]: package, names[1]: qwen4, attention.__name__: attention, moe.__name__: moe})
    try:
        spec = importlib.util.spec_from_file_location("qwen4_model_prefill_hc_test", _QWEN4 / "model.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    finally:
        for name in [name for name in sys.modules if name.startswith("resin_models_cuda")]:
            del sys.modules[name]
        sys.modules.update(saved)
    return module


model_module = _load_model_module()


class _Block(nn.Module):
    """tanh(x @ W): any function of the block input, recording every input it sees."""

    def __init__(self, name: str, width_in: int, width_out: int, log: list) -> None:
        super().__init__()
        self.name, self.log = name, log
        self.weight = nn.Parameter(torch.randn(width_in, width_out) * width_in**-0.5)

    def record(self, x):
        self.log.append((self.name, x.detach().clone()))
        return torch.tanh(x @ self.weight)


class _Gdn(_Block):
    def forward(self, mixed, recurrent, convolution, packing=None):
        out = self.record(mixed)
        summary = mixed.float().mean()
        return out, recurrent + summary, convolution * 0.5 + summary


class _Attention(_Block):
    def forward(self, mixed, positions, cos, sin, cache, attention):
        return self.record(mixed)


class _Mlp(_Block):
    def forward(self, mixed):
        return self.record(mixed)


class _Ple(_Block):
    def forward(self, hyper, token_ids, context, conv_state, packing):
        added = self.record(hyper)
        return added, context + 1, conv_state * 0.5 + hyper.float().mean()


def _model(device, dtype, log, hidden, lowrank):
    torch.manual_seed(0)
    width = hidden * STREAMS
    config = SimpleNamespace(
        hidden_size=hidden, hc_count=STREAMS, hc_hidden_size=width, hc_lowrank=lowrank, rms_norm_eps=1e-6,
    )
    model = model_module.Qwen4TextModel.__new__(model_module.Qwen4TextModel)
    nn.Module.__init__(model)
    model.config = config
    model.embed_tokens = nn.Embedding(VOCAB, hidden)
    layers = []
    for index, kind in enumerate(LAYER_TYPES):
        layer = nn.Module()
        layer.layer_type = kind
        layer.ple = _Ple(f"ple{index}", width, width, log) if index == PLE_LAYER else None
        if kind == "linear_attention":
            layer.linear_attn = _Gdn(f"gdn{index}", hidden, hidden, log)
        else:
            layer.self_attn = _Attention(f"attn{index}", hidden, hidden, log)
        layer.mlp = _Mlp(f"mlp{index}", hidden, hidden, log)
        layer.attn_hyper_connection = model_module.Qwen4GatedResidual(config)
        layer.mlp_hyper_connection = model_module.Qwen4GatedResidual(config)
        layers.append(layer)
    model.layers = nn.ModuleList(layers)
    model.hyper_connection_mixer = model_module.Qwen4GatedResidual(config, use_combine=False)
    model.inv_freq = 1.0 / (10000 ** (torch.arange(0, 4, 2, dtype=torch.float32) / 4))
    for module in model.modules():
        if isinstance(module, model_module.Qwen4GatedResidual):
            with torch.no_grad():
                module.hc_norm.weight.normal_(0.0, 0.1)
    model.to(device=device, dtype=dtype)
    model.inv_freq = model.inv_freq.to(device=device, dtype=torch.float32)
    counters = model_module.hyper_counters_for(device)
    for module in model.modules():
        if isinstance(module, model_module.Qwen4GatedResidual):
            module.fuse_projections()
            module.decode_counters = counters
    return model


def _run(model, mode, tokens, device, dtype, prefill_region=None):
    width = model.config.hc_hidden_size
    generator = torch.Generator().manual_seed(tokens)
    token_ids = torch.randint(0, VOCAB, (1, tokens), generator=generator).to(device)
    positions = torch.arange(tokens, device=device)[None]
    linear = sum(kind == "linear_attention" for kind in LAYER_TYPES)
    recurrent = torch.randn(1, linear, 3, generator=generator).to(device, dtype)
    convolution = torch.randn(1, linear, 5, generator=generator).to(device, dtype)
    ple_states = (
        torch.randint(0, VOCAB, (1, 2), generator=generator).to(device),
        torch.randn(1, width, 9, generator=generator).to(device, dtype),
    )
    model.hc_prefill = mode
    with torch.no_grad():
        return model.forward(
            token_ids, positions, cache=None, attention=None, recurrent_states=recurrent,
            convolution_states=convolution, ple_states=ple_states, packing=SimpleNamespace(tokens=tokens),
            prefill_region=prefill_region,
        )


def _compare(device, dtype, tokens, tolerance, hidden, lowrank):
    reference_log, fused_log = [], []
    reference = _run(_model(device, dtype, reference_log, hidden, lowrank), "reference", tokens, device, dtype)
    fused = _run(_model(device, dtype, fused_log, hidden, lowrank), "fused", tokens, device, dtype)
    names = ("hidden", "recurrent", "convolution", "ple", "multi")
    for name, want, got in zip(names, reference, fused):
        pairs = zip(want, got) if name == "ple" else [(want, got)]
        for want_part, got_part in pairs:
            assert got_part.shape == want_part.shape, name
            torch.testing.assert_close(got_part.float(), want_part.float(), **tolerance, msg=name)
    assert [name for name, _ in fused_log] == [name for name, _ in reference_log]
    for (name, want), (_, got) in zip(reference_log, fused_log):
        assert got.shape == want.shape, name
        torch.testing.assert_close(got.float(), want.float(), **tolerance, msg=f"input of {name}")


@pytest.mark.parametrize("tokens", [5, 70])
def test_fused_prefill_matches_reference_cpu(tokens):
    _compare("cpu", torch.float32, tokens, {"atol": 1e-5, "rtol": 1e-5}, HIDDEN, LOWRANK)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="the fused kernels need a GPU")
@pytest.mark.parametrize("tokens", [40, 300])  # decode-sized kernels; prompt-sized (> DOWN_MAX_ROWS) path
def test_fused_prefill_matches_reference_gpu(tokens):
    # The model's HC geometry (the kernels need it); BF16 rounding flips of the normed streams (FP32 rsqrt order)
    # propagate through four layers of stand-ins.
    _compare("cuda", torch.bfloat16, tokens, {"atol": 0.06, "rtol": 0.05}, 2048, 256)


# ---------------------------------------------------------------------------------------------------------------
# Breakable prompt graphs (prefill_graphs.py): ``_prefill_fused`` with every layer's HC -> MoE -> next-HC span run
# through PrefillLayerGraphs (padded to a row bucket, the hyper state chained between two buffers without copies)
# must equal the eager regions. Layers 0 (before the PLE layer) and 3 (the last) end in a pending inject; layers 1
# and 2 chain into the next attention hyper-connection. Negative control:
# plants/qwen4_prefill_graphs_skips_fresh_copy.patch (a region input that is not the previous region's output is
# taken as already in place).


def _load_prefill_graphs():
    """prefill_graphs.py with stand-ins for resin.backend.cuda.graphs' two records (the job image has no resin build;
    the module only constructs them)."""
    names = ("resin", "resin.backend", "resin.backend.cuda", "resin.backend.cuda.graphs")
    saved = {name: sys.modules[name] for name in names if name in sys.modules}
    graphs = types.ModuleType(names[-1])
    graphs.CudaGraphMode = lambda shapes, build, capture_inputs: SimpleNamespace(
        shapes=tuple(shapes), build=build, capture_inputs=capture_inputs
    )
    graphs.CudaGraphStep = lambda inputs, output, launch: SimpleNamespace(inputs=inputs, output=output, launch=launch)
    graphs.GraphShape = tuple
    shells = {name: types.ModuleType(name) for name in names[:-1]}
    sys.modules.update({**shells, names[-1]: graphs})
    try:
        spec = importlib.util.spec_from_file_location("qwen4_prefill_graphs_test", _QWEN4 / "prefill_graphs.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    finally:
        for name in names:
            sys.modules.pop(name, None)
        sys.modules.update(saved)
    return module


prefill_graphs = _load_prefill_graphs()


class _GraphRunner:
    """The runner surface PrefillLayerGraphs uses. ``capture``: each shape is captured as a CUDA graph on first use
    (one warm-up launch, one shared pool) and replayed; otherwise a replay runs the step's launch eagerly."""

    def __init__(self, device, capture: bool) -> None:
        self.device = torch.device(device)
        self.cuda_graph_prefill = "breakable"
        self._prefill_graph_active = True
        self.capture = capture
        self.modes, self.steps, self.graphs = {}, {}, {}
        self.replays, self.fallbacks = [], []
        self.pool = None

    def _require_cuda_graph_executor(self):
        return self

    def add_mode(self, name, mode):
        assert name not in self.modes
        self.modes[name] = mode

    def _cuda_graph_fallback(self, mode, reason):
        self.fallbacks.append((mode, reason))

    def _run_cuda_graph(self, mode, shape, inputs):
        assert shape in self.modes[mode].shapes
        step = self.steps.get(shape)
        if step is None:
            step = self.steps[shape] = self.modes[mode].build(shape)
            if self.capture:
                stream = torch.cuda.Stream()
                stream.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(stream):
                    step.launch()
                torch.cuda.current_stream().wait_stream(stream)
                graph = torch.cuda.CUDAGraph()
                self.pool = torch.cuda.graph_pool_handle() if self.pool is None else self.pool
                with torch.cuda.graph(graph, pool=self.pool):
                    step.launch()
                self.graphs[shape] = graph
        assert step.inputs is inputs, "a replay must pass the step's own input mapping (nothing staged)"
        self.replays.append(shape)
        if self.capture:
            self.graphs[shape].replay()
        else:
            step.launch()
        return step.output


def _padded_eager_region(model, buckets):
    """The eager region on the inputs zero-padded to the bucket graphs would use, sliced back to the rows."""

    def region(index, hyper, output, logits):
        tokens = hyper.shape[0]
        bucket = next(size for size in buckets if size >= tokens)

        def pad(value):
            return torch.cat((value, value.new_zeros(bucket - tokens, value.shape[1])))

        return tuple(
            value[:tokens] for value in model.prefill_layer_region(index, pad(hyper), pad(output), pad(logits))
        )

    return region


def _region_compare(device, dtype, token_counts, max_tokens, hidden, lowrank, *, capture, tolerance):
    """One PrefillLayerGraphs serves forwards of every count in turn; each must match the eager regions (and the
    eager regions at the padded row count exactly). Returns the graphs' runner."""
    graph_log = []
    graph_model = _model(device, dtype, graph_log, hidden, lowrank)
    graph_model.hc_prefill = "fused"
    runner = _GraphRunner(device, capture)
    graphs = prefill_graphs.PrefillLayerGraphs(runner, graph_model, max_tokens=max_tokens, dtype=dtype)
    assert runner.modes["prefill"].shapes == tuple(
        (bucket, layer + 1) for layer in range(len(LAYER_TYPES)) for bucket in graphs.buckets
    )
    for tokens in token_counts:
        bucket = next(size for size in graphs.buckets if size >= tokens)
        eager_log, padded_log = [], []
        eager = _run(_model(device, dtype, eager_log, hidden, lowrank), "fused", tokens, device, dtype)
        padded_model = _model(device, dtype, padded_log, hidden, lowrank)
        padded = _run(
            padded_model, "fused", tokens, device, dtype, _padded_eager_region(padded_model, graphs.buckets)
        )
        del graph_log[:]
        replays = len(runner.replays)
        graphed = _run(graph_model, "fused", tokens, device, dtype, graphs.run)
        assert runner.replays[replays:] == [(bucket, layer + 1) for layer in range(len(LAYER_TYPES))]
        names = ("hidden", "recurrent", "convolution", "ple", "multi")
        for name, want, exact, got in zip(names, eager, padded, graphed):
            pairs = zip(want, exact, got) if name == "ple" else [(want, exact, got)]
            for want_part, exact_part, got_part in pairs:
                assert got_part.shape == want_part.shape, name
                torch.testing.assert_close(got_part, exact_part, atol=0, rtol=0, msg=f"{name} vs padded eager")
                torch.testing.assert_close(got_part.float(), want_part.float(), **tolerance, msg=name)
        # Every block input: eager attention (and PLE/GDN) inputs, and, when replays run the launch eagerly, the MoE
        # inputs at the bucket's rows (zero padding rows). Captured MoE calls log during capture only.
        wanted, seen = eager_log, list(graph_log)
        if capture:
            wanted = [entry for entry in wanted if not entry[0].startswith("mlp")]
            seen = [entry for entry in seen if not entry[0].startswith("mlp")]
        assert [name for name, _ in seen] == [name for name, _ in wanted], tokens
        for (name, want), (_, got) in zip(wanted, seen):
            if name.startswith("mlp"):
                assert got.shape[-2] == bucket and torch.count_nonzero(got[..., tokens:, :]) == 0, name
                got = got[..., :tokens, :]
            assert got.shape == want.shape, name
            torch.testing.assert_close(got.float(), want.float(), **tolerance, msg=f"input of {name}")
    assert runner.fallbacks == []
    return runner


def test_prefill_buckets():
    assert prefill_graphs.prefill_buckets(96) == (1, 2, 4, 8, 16, 32, 64, 96)
    buckets = prefill_graphs.prefill_buckets(8192)
    assert buckets[:11] == (1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024) and buckets[-1] == 8192
    assert len(buckets) == 10 + 3 * 16 + 1
    # Padding above 1024 rows stays within 1/16 of the rows: 2063 (a 2048-token prompt with 15 decode rows) -> 2176.
    assert next(size for size in buckets if size >= 2063) == 2176
    assert all(later - earlier <= earlier // 16 for earlier, later in zip(buckets[10:], buckets[11:]))


def test_prefill_graph_policy_is_opt_in(monkeypatch):
    monkeypatch.delenv(prefill_graphs.POLICY_ENV, raising=False)
    assert prefill_graphs.policy_from_env() == "disabled"
    for value in prefill_graphs.POLICIES:
        monkeypatch.setenv(prefill_graphs.POLICY_ENV, value)
        assert prefill_graphs.policy_from_env() == value
    monkeypatch.setenv(prefill_graphs.POLICY_ENV, "full")
    with pytest.raises(ValueError, match=prefill_graphs.POLICY_ENV):
        prefill_graphs.policy_from_env()


def test_breakable_graphs_need_the_fused_hyper_connections():
    model = _model("cpu", torch.float32, [], HIDDEN, LOWRANK)
    model.hc_prefill = "reference"
    with pytest.raises(ValueError, match="RESIN_QWEN4_HC_PREFILL=fused"):
        prefill_graphs.PrefillLayerGraphs(_GraphRunner("cpu", capture=False), model, max_tokens=8)
    disabled = _GraphRunner("cpu", capture=False)
    disabled.cuda_graph_prefill = "disabled"
    graphs = prefill_graphs.PrefillLayerGraphs(disabled, model, max_tokens=8)
    assert graphs.buckets == () and disabled.modes["prefill"].shapes == ()


def test_layer_regions_match_eager_cpu():
    # 70 then 5 then 64 rows through one set of buffers: stale rows of a larger forward must not leak.
    _region_compare(
        "cpu", torch.float32, (70, 5, 64), 96, HIDDEN, LOWRANK, capture=False,
        tolerance={"atol": 1e-5, "rtol": 1e-5},
    )


def test_layer_regions_match_eager_at_deployed_chunk_cpu():
    # arc_engine.json's chunk (36864): a whole c16 wave of 2048-token prompts (32768 rows) and the largest bucket
    # through the full-size buffers, then a smaller step (stale rows must not leak). Negative control:
    # plants/qwen4_prefill_graphs_buffers_capped_8192.patch (the attention-output buffer sized for 8192 rows
    # whatever the chunk).
    _region_compare(
        "cpu", torch.float32, (36864, 32768, 33000, 2063), 36864, HIDDEN, LOWRANK, capture=False,
        tolerance={"atol": 1e-5, "rtol": 1e-5},
    )


def test_activation_reserve_use():
    gib = 1024**3
    # 80 GiB free at plan, 60 GiB planned (KV + workspace + region buffers), 15 GiB free after capture: 5 GiB used.
    assert prefill_graphs.activation_reserve_use(80 * gib, 15 * gib, 60 * gib, 12 * gib) == 5 * gib
    assert prefill_graphs.activation_reserve_use(80 * gib, 8 * gib, 60 * gib, 12 * gib) == 12 * gib
    with pytest.raises(RuntimeError, match="activation reserve"):
        prefill_graphs.activation_reserve_use(80 * gib, 8 * gib - 1, 60 * gib, 12 * gib)


def test_layer_regions_eager_when_inactive_or_too_long():
    log = []
    model = _model("cpu", torch.float32, log, HIDDEN, LOWRANK)
    model.hc_prefill = "fused"
    runner = _GraphRunner("cpu", capture=False)
    graphs = prefill_graphs.PrefillLayerGraphs(runner, model, max_tokens=8, dtype=torch.float32)
    want = _run(_model("cpu", torch.float32, [], HIDDEN, LOWRANK), "fused", 9, "cpu", torch.float32)
    got = _run(model, "fused", 9, "cpu", torch.float32, graphs.run)
    torch.testing.assert_close(got[0], want[0], atol=1e-5, rtol=1e-5)
    assert runner.replays == [] and runner.fallbacks == [("prefill", "tokens")] * len(LAYER_TYPES)
    runner._prefill_graph_active = False
    _run(model, "fused", 5, "cpu", torch.float32, graphs.run)
    assert runner.replays == [] and len(runner.fallbacks) == len(LAYER_TYPES)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA graphs need a GPU")
def test_layer_region_graphs_replay_equals_eager_gpu():
    # The model's HC geometry; decode-sized (40), the first prompt-sized bucket (65 -> 128), prompt chunks exactly at
    # a bucket (2048, 8192) and padded (300 -> 512, 2063 -> 2176, 4097 -> 4352). Graph replays equal the eager
    # regions at the padded row count bit for bit; against unpadded eager regions, cuBLAS may pick another kernel
    # for another row count (BF16 rounding through four layers of stand-ins).
    runner = _region_compare(
        "cuda", torch.bfloat16, (40, 65, 300, 2048, 2063, 4097, 8192), 8192, 2048, 256, capture=True,
        tolerance={"atol": 0.06, "rtol": 0.05},
    )
    assert len(runner.graphs) == 7 * len(LAYER_TYPES)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA graphs need a GPU")
def test_layer_region_graphs_every_bucket_at_deployed_chunk_gpu():
    # arc_engine.json's chunk (36864): every bucket captured (largest first, one shared pool, as the engine does) and
    # replayed at its exact row count, then padded counts (2063 -> 2176, 33000 -> 34816); each equals the padded
    # eager regions bit for bit. Peak device memory of the captures is printed for the record.
    buckets = prefill_graphs.prefill_buckets(36864)
    torch.cuda.reset_peak_memory_stats()
    before = torch.cuda.memory_allocated()
    runner = _region_compare(
        "cuda", torch.bfloat16, (*reversed(buckets), 2063, 33000), 36864, 2048, 256, capture=True,
        tolerance={"atol": 0.06, "rtol": 0.05},
    )
    assert set(runner.graphs) == {(bucket, layer + 1) for bucket in buckets for layer in range(len(LAYER_TYPES))}
    peak = (torch.cuda.max_memory_allocated() - before) / 1024**3
    print(f"buckets {len(buckets)}; peak allocated above start {peak:.2f} GiB")
