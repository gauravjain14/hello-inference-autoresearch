"""Qwen4 speculative decoding through the runner's own code, against plain decode.

``Qwen4CudaRunner`` (``resin_models_cuda/qwen4/cuda.py``, loaded from this checkout)
runs its real prompt, draft, verify, commit, reseed and drafting-policy code over a
toy model with exact integer state:

* ``_eager_forward`` -> ``_prefill`` (packed prompts, optionally in two chunks so a
  continuing row's first drafter pass reads the stream stored before its chunk) ->
  ``_prefill_draft``; decode steps through ``_eager_forward`` (``_speculative_decode``
  or ``_ordinary_decode``) or ``_graph_forward`` -> the captured step bodies
  (``_new_speculative_graph_step`` / ``_new_decode_graph_step``, run eagerly on their
  static input buffers padded to the graph's batch, as a replay would) ->
  ``_enqueue_graph_output``; ``_initialize_drafts``, ``_draft_step``,
  ``_commit_draft_state`` and ``_may_draft`` all run.
* The reference is a plain token-by-token greedy loop: every case must emit exactly
  its tokens.
* Acceptance per step must equal an independent replay of exact-match acceptance.
  The toy drafter predicts the target exactly from the seed it is given (except at
  fixed positions, so some drafts are rejected) and reads its own KV at the previous
  position: a wrong seed (``next_seed`` gather), a stale drafter KV (rewrite pass) or
  a wrong stored stream (``target_hidden_states``) changes acceptance, which lossless
  verification would otherwise hide from the tokens.
* Drafting policy & prefix-cache persistence: every prompt and ordinary decode
  step maintains shifted ``MTP_GROUP`` KV (physical slot ``p + 1``, never
  writing shared read-only prefix slots ``< context`` or past the step's lease)
  and ``target_hidden_states``, so prefix-cache hits and sequences that
  temporarily shared a batch over ``speculative_max_batch`` draft cleanly once
  their decode batch fits the limit.

The toy target's next token depends on a recurrent state (committed by a stand-in
for ``gdn_commit`` with the kernel's contract: apply the first ``accepted`` pending
updates to the state verification wrote at ``positions``, store at the committed
slot) and on three sliding windows of different lengths (GDN conv window, PLE
n-gram history, PLE conv window), so a state stored at the wrong slot or shifted by
the wrong count changes the tokens. The toy cache addresses state by sequence (the
engine's page tables), so rows may join and leave batches.

Not covered here: the CUDA kernels, real attention/QSA paging and CUDA graph capture
itself. Engine modules this code imports besides ``indexing``, ``packing`` and
``completion`` are stand-ins.
"""

from __future__ import annotations

import contextlib
import enum
import importlib.util
import sys
import types
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

_MODELS = Path(__file__).resolve().parents[1]  # engine/resin/models/cuda
_QWEN4 = _MODELS / "resin_models_cuda" / "qwen4"
_COMPLETION = _MODELS.parents[1] / "resin" / "backend" / "cuda" / "completion.py"
_VERIFICATION = _MODELS.parents[1] / "resin" / "backend" / "cuda" / "verification.py"

# ------------------------------------------------------------------ the toy model
V, EOS = 13, 12  # vocabulary; EOS fills a fresh row's n-gram history
H, MULTI = 2, 10  # hidden [next token, sharpness]; multi stream = encoded state
HMOD = 101  # recurrent state modulus (< 256: exact in BF16)
CONV, NGRAM, PLE = 3, 2, 4  # sliding state lengths
ROWS_MAX, LENGTH = 4, 256  # graph batch and positions per sequence
SEQUENCES = 2 * ROWS_MAX  # real sequences 0..3, graph padding rows 4..7
SHARP = 4.0
# The drafter is wrong for positions 2, 3 (mod 7). With a period prime to every step
# length, each run reaches steps that keep no draft (anchor at 2 mod 7) and every
# draft (anchor at 3 mod 7: 4, 5, 6, 0 are right).
WRONG, PERIOD = (2, 3), 7


def fresh_state():
    return 0, (0,) * CONV, (EOS,) * NGRAM, (0,) * PLE


def advance(state, token):
    h, conv, ngram, ple = state
    token = int(token)
    return (7 * h + token + 1) % HMOD, conv[1:] + (token,), ngram[1:] + (token,), ple[1:] + (token,)


def next_token(state):
    """The target's greedy token after ``state``: every state part matters."""
    h, conv, ngram, ple = state
    return (h + 2 * conv[0] + 3 * ngram[0] + 5 * ple[0]) % V


def encode(state):
    h, conv, ngram, ple = state
    return [float(h), *map(float, conv), *map(float, ngram), *map(float, ple)]


def decode(vector):
    values = [round(value) for value in vector.float().tolist()]
    return (
        values[0],
        tuple(values[1 : 1 + CONV]),
        tuple(values[1 + CONV : 1 + CONV + NGRAM]),
        tuple(values[1 + CONV + NGRAM :]),
    )


def drafter_token(state, predicted):
    """The drafter's token for position ``predicted`` from the state before it:
    exact, except at the positions in WRONG (a rejected draft)."""
    token = next_token(state)
    return (token + 1) % V if predicted % PERIOD in WRONG else token


def toy_logits(hidden):
    """[..., 2] -> [..., V]: a peak at hidden[..., 0] of width 1 / hidden[..., 1]."""
    peak = hidden[..., :1].float()
    sharpness = hidden[..., 1:].float()
    return -sharpness * (torch.arange(V, dtype=torch.float32) - peak).abs()


def _row(values):
    return torch.tensor(values, dtype=torch.bfloat16)


@dataclass
class ToyPool:
    states: torch.Tensor  # flat recurrent states (one element per slot)
    source: torch.Tensor
    destination: torch.Tensor
    pending: torch.Tensor | None = None


class ToyCache:
    """State slots and drafter KV by (sequence, position): the batch's rows resolve
    to sequences through ``bind`` (the engine's per-step page tables)."""

    def __init__(self) -> None:
        slots = SEQUENCES * LENGTH
        self.recurrent_states = torch.zeros(slots, 1, 1, 1, 1, dtype=torch.float64)
        self.convolution_states = torch.zeros(slots, 1, 1, CONV, dtype=torch.float64)
        self.ngram_context = torch.zeros(slots, NGRAM, dtype=torch.long)
        self.ple_conv_states = torch.zeros(slots, 1, 1, PLE, dtype=torch.float64)
        self.target_hidden_states = torch.zeros(slots, MULTI, dtype=torch.bfloat16)
        # Shifted MTP_GROUP storage: logical position p lives at physical slot p + 1.
        self.draft_kv = torch.full((SEQUENCES, LENGTH + 2), -1.0, dtype=torch.float64)
        self.readonly_prefix = [0] * SEQUENCES  # shared read-only prefix slots [0 .. n-1]
        self.lease_end = [LENGTH + 2] * SEQUENCES  # exclusive upper bound on writable physical slot
        self.sequences = torch.arange(ROWS_MAX)

    def bind(self, sequences, rows, *, lease_ends: dict[int, int] | None = None):
        """Rows 0..len(sequences)-1 are these sequences; padding rows up to ``rows``
        get scratch sequences (as graph padding gets scratch slabs)."""
        padding = list(range(ROWS_MAX, ROWS_MAX + rows - len(sequences)))
        self.sequences = torch.tensor(list(sequences) + padding)
        if lease_ends is not None:
            for sequence, limit in lease_ends.items():
                self.lease_end[sequence] = limit
        for pad in padding:
            self.readonly_prefix[pad] = 0
            self.lease_end[pad] = LENGTH + 2

    def select(self, rows: torch.Tensor) -> ToyCache:
        """A view over a subset of bound rows (mirrors ``qwen4.cache.select_rows``)."""
        view = object.__new__(ToyCache)
        view.__dict__.update(self.__dict__)
        view.sequences = self.sequences.index_select(0, rows)
        return view

    def row(self, row: int) -> ToyCache:
        """A 1-row view (mirrors ``Qwen4DeviceCache.row``)."""
        return self.select(torch.tensor([row], dtype=torch.long))

    def mtp_view(self) -> ToyCache:
        """Identity view for stubbed dense MTP attention in packed-attention tests."""
        return self

    def state_slots(self, positions):
        if positions.ndim != 1 or len(positions) > len(self.sequences):
            raise ValueError(f"one position per bound row, got {tuple(positions.shape)}")
        if bool((positions < 0).any()) or bool((positions >= LENGTH).any()):
            raise ValueError(f"position outside the toy cache: {positions.tolist()}")
        return self.sequences[: len(positions)] * LENGTH + positions

    state_offsets = state_slots  # one recurrent element per slot

    def recurrent_pool(self, previous, positions):
        return ToyPool(
            self.recurrent_states.view(-1),
            self.state_offsets(previous),
            self.state_offsets(positions),
        )


@dataclass
class PackedView:  # packed_cache(cache, token_rows)
    cache: ToyCache
    token_rows: torch.Tensor


def toy_gdn_commit(pool, linear_layers, stored, committed, accepted, **_):
    """``gdn_commit``'s contract: rows with accepted > 0 apply their first
    ``accepted`` pending updates to the state at ``stored`` and write it at
    ``committed``; other rows keep the verified state where it is."""
    assert linear_layers == 1
    for row in range(len(accepted)):
        count = int(accepted[row])
        if count:
            h = int(pool.states[stored[row]])
            for step in range(count):
                h = (7 * h + int(pool.pending[0, row, step]) + 1) % HMOD
            pool.states[committed[row]] = h


class ToyLanguageModel:
    hc_prefill = "reference"

    def embed_tokens(self, token_ids):
        return token_ids.to(torch.bfloat16)[..., None]

    def rotary(self, positions, dtype):
        return positions, positions

    def __call__(
        self, token_ids, positions, *, cache, attention, recurrent_states=None,
        convolution_states=None, ple_states=None, recurrent_pool=None, packing=None,
        prefill_region=None,
    ):
        if recurrent_pool is not None:
            return self._decode(token_ids, positions, cache, recurrent_pool), None, None, None, None
        return self._prefill(token_ids, cache, recurrent_states, convolution_states, ple_states, packing)

    def _prefill(self, token_ids, cache, recurrent, convolution, ple_states, packing):
        assert isinstance(cache, PackedView) and token_ids.shape == (1, packing.tokens)
        ngram, ple = ple_states
        tokens = token_ids.shape[1]
        hidden = torch.zeros(1, tokens, H, dtype=torch.bfloat16)
        multi = torch.zeros(1, tokens, MULTI, dtype=torch.bfloat16)
        recurrent, convolution = recurrent.clone(), convolution.clone()
        ngram, ple = ngram.clone(), ple.clone()
        for row, (start, end) in enumerate(zip(packing.starts, packing.ends, strict=True)):
            assert cache.token_rows[start:end].eq(row).all()
            state = (
                round(float(recurrent[row].item())),
                tuple(round(v) for v in convolution[row, 0, 0].tolist()),
                tuple(ngram[row].tolist()),
                tuple(round(v) for v in ple[row, 0].tolist()),
            )
            for index in range(start, end):
                state = advance(state, token_ids[0, index])
                hidden[0, index] = _row([next_token(state), SHARP])
                multi[0, index] = _row(encode(state))
            h, conv, history, window = state
            recurrent[row] = h
            convolution[row, 0, 0] = torch.tensor(conv, dtype=torch.float64)
            ngram[row] = torch.tensor(history)
            ple[row, 0] = torch.tensor(window, dtype=torch.float64)
        return hidden, recurrent, convolution, (ngram, ple), multi

    @staticmethod
    def _stored(cache, pool, read, row):
        return (
            round(float(pool.states[pool.source[row]])),
            tuple(round(v) for v in cache.convolution_states[read[row], 0, 0].tolist()),
            tuple(cache.ngram_context[read[row]].tolist()),
            tuple(round(v) for v in cache.ple_conv_states[read[row], 0, 0].tolist()),
        )

    def _decode(self, token_ids, positions, cache, pool):
        """One token per row; reads every state at P - 1 and writes it at P."""
        rows = token_ids.shape[0]
        assert token_ids.shape == positions.shape == (rows, 1)
        read = cache.state_slots((positions[:, 0] - 1).clamp_min(0))
        write = cache.state_slots(positions[:, 0])
        hidden = torch.zeros(rows, 1, H, dtype=torch.bfloat16)
        for row in range(rows):
            state = advance(self._stored(cache, pool, read, row), token_ids[row, 0])
            h, conv, history, window = state
            pool.states[pool.destination[row]] = h
            cache.convolution_states[write[row], 0, 0] = torch.tensor(conv, dtype=torch.float64)
            cache.ngram_context[write[row]] = torch.tensor(history)
            cache.ple_conv_states[write[row], 0, 0] = torch.tensor(window, dtype=torch.float64)
            cache.target_hidden_states[write[row]] = _row(encode(state))
            hidden[row, 0] = _row([next_token(state), SHARP])
        return hidden

    def verify(self, token_ids, positions, cache, attention, pool):
        """``Qwen4TextModel.verify``'s contract: T tokens per row, the state after
        token one written at the pool's destination, tokens 2..T as pending updates,
        the windows returned (stored state, then one column per token), nothing
        else stored."""
        rows, tokens = token_ids.shape
        assert positions.shape == (rows, tokens) and pool.pending is not None
        read = cache.state_slots((positions[:, 0] - 1).clamp_min(0))
        hidden = torch.zeros(rows, tokens, H, dtype=torch.bfloat16)
        multi = torch.zeros(rows, tokens, MULTI, dtype=torch.bfloat16)
        windows = torch.cat(
            (cache.convolution_states[read], token_ids[:, None, None, :].double()), dim=-1
        )
        history = torch.cat((cache.ngram_context[read], token_ids), dim=1)
        ple_window = torch.cat(
            (cache.ple_conv_states[read][:, 0], token_ids[:, None, :].double()), dim=-1
        )
        for row in range(rows):
            state = self._stored(cache, pool, read, row)
            for column in range(tokens):
                state = advance(state, token_ids[row, column])
                if column == 0:
                    pool.states[pool.destination[row]] = state[0]
                else:
                    pool.pending[0, row, column - 1] = float(token_ids[row, column])
                hidden[row, column] = _row([next_token(state), SHARP])
                multi[row, column] = _row(encode(state))
        return hidden, multi, windows, (history, ple_window)


class ToyMTP:
    """The drafter: the pass at logical p takes token p + 1 and the stream at p
    (encoded state S_p), writes shifted MTP_GROUP physical slot p + 1 (asserting
    it never overwrites shared read-only prefix slots or writes past the step's
    lease), and returns S_{p+1} and its guess for token p + 2. A pass whose
    previous shifted KV slot p disagrees with its input stream guesses wrong."""

    def __call__(self, embeddings, multi, positions, cos, sin, cache, attention):
        rows, tokens = positions.shape
        if isinstance(cache, PackedView):
            assert rows == 1
            store = cache.cache
            kv_rows = store.sequences[cache.token_rows].view(1, tokens)
        else:
            store = cache
            kv_rows = store.sequences[:rows, None].expand(rows, tokens)
        entries = [(row, column) for row in range(rows) for column in range(tokens)]
        given, made = {}, {}
        for row, column in entries:  # the block's KV is written before it is read
            given[row, column] = decode(multi[row, column])
            made[row, column] = advance(given[row, column], embeddings[row, column, 0].round())
            seq = int(kv_rows[row, column])
            physical = int(positions[row, column]) + 1
            assert physical >= store.readonly_prefix[seq], (
                f"MTP overwrote shared read-only prefix slot {physical} < {store.readonly_prefix[seq]} for seq {seq}"
            )
            assert physical < store.lease_end[seq], (
                f"MTP wrote physical slot {physical} >= lease {store.lease_end[seq]} for seq {seq}"
            )
            store.draft_kv[seq, physical] = made[row, column][0]
        hidden = torch.zeros(rows, tokens, H, dtype=torch.bfloat16)
        multi_out = torch.zeros(rows, tokens, MULTI, dtype=torch.bfloat16)
        for row, column in entries:
            position = int(positions[row, column])
            seq = int(kv_rows[row, column])
            # Logical position p - 1 lives at physical slot p.
            stale = position > 0 and (
                float(store.draft_kv[seq, position]) != given[row, column][0]
            )
            token = drafter_token(made[row, column], position + 2)
            if stale:
                token = (token + 2) % V
            hidden[row, column] = _row([token, SHARP])
            multi_out[row, column] = _row(encode(made[row, column]))
        return hidden, multi_out


# ------------------------------------------------- loading the runner from source
class _Phase(enum.Enum):
    PREFILL = 0
    DECODE = 1


def _unused(*_args, **_kwargs):
    raise AssertionError("not part of the path under test")


class _Stager:
    def __init__(self, device) -> None:
        self.target = device

    def device(self, name, values, dtype):
        return torch.as_tensor(np.asarray(values), dtype=dtype)


class _Feedback:
    def __init__(self, token_ids, positions, continuation, draft_ids=None, draft_hidden=None):
        self.token_ids, self.positions, self.continuation = token_ids, positions, continuation
        self.draft_hidden = draft_hidden


class _Completion:
    """Qwen3.5's completion, reduced to what this runner relies on: the emitted
    tokens per row, and each sequence's next drafter seed stored on harvest."""

    def __init__(self, runner, sequence_ids, next_drafts, tokens, counts, feedback, *,
                 rows, next_hidden=None, **_):
        assert next_drafts is None
        self.runner, self.sequence_ids, self.rows = runner, sequence_ids, rows
        self.tokens, self.counts, self.feedback = tokens, counts, feedback
        self.next_hidden = next_hidden

    def result(self):
        if self.next_hidden is not None:
            for row, sequence in enumerate(self.sequence_ids):
                self.runner._draft_hidden[sequence] = self.next_hidden[row]
        counts = self.counts[: self.rows].tolist()
        tokens = self.tokens[: self.rows].tolist()
        return [row[:count] for row, count in zip(tokens, counts, strict=True)]


class _Qwen35Runner:
    """Qwen3.5's ``release``: drop the sequence's drafter state."""

    def release(self, sequence_ids):
        for sequence in sequence_ids:
            self._drafts.pop(sequence, None)
            self._draft_hidden.pop(sequence, None)


class _FakeQsaPromptPart:
    def __init__(self, run, host_positions, rotary) -> None:
        self.run, self.host_positions, self.rotary = run, host_positions, rotary


class _FakeQsaShiftedPromptRun:
    """Mirrors ``qwen4.attention.QsaShiftedPromptRun`` over stubbed ``part.run``."""

    def __init__(self, parts, *, fused: bool = False) -> None:
        if not parts:
            raise ValueError("a shifted QSA prompt run needs at least one part")
        self.parts = parts
        self.fused = bool(fused)
        spans, cursor = [], 0
        for part in parts:
            count = len(part.host_positions)
            spans.append((cursor, cursor + count))
            cursor += count
        self.query_spans = tuple(spans)
        self.queries = cursor

    def run_gated(self, layer, query, gate, index_query, norm_weight, eps):
        assert query.shape[0] == self.queries
        out = torch.empty(
            (self.queries, query.shape[1] * query.shape[2]),
            dtype=query.dtype,
            device=query.device,
        )
        for part, (first, stop) in zip(self.parts, self.query_spans, strict=True):
            out[first:stop] = part.run.decode_gated(
                layer,
                query[first:stop],
                gate[first:stop],
                index_query[first:stop],
                norm_weight,
                eps,
                *part.rotary,
                pdl=False,
                force_splits=1,
            )
        return out


def _fake_sigmoid_gate(output: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
    batch, tokens = output.shape[:2]
    return output.reshape(batch, tokens, -1) * torch.sigmoid(gate.reshape(batch, tokens, -1))


def _module(name, **attributes):
    module = types.ModuleType(name)
    module.__dict__.update(attributes)
    return module


def _package(name):
    return _module(name, __path__=[])


def _load_file(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def runner_module(monkeypatch):
    """``qwen4/cuda.py`` from this checkout, its engine imports replaced for the
    test's duration (the lazy ``gdn_decode`` import included)."""
    fakes = {
        "resin": _module("resin", BatchPhase=_Phase, RunnerConfig=_unused, __path__=[]),
        "resin.backend": _package("resin.backend"),
        "resin.backend.cuda": _package("resin.backend.cuda"),
        "resin.backend.capacity": _module("c", plan_cache_capacity=_unused),
        "resin.backend.cuda.failures": _module(
            "f", GraphInputError=type("GraphInputError", (RuntimeError,), {})
        ),
        "resin.backend.cuda.staging": _module("s", TensorStager=_Stager),
        "resin.backend.sampling": _module("s", SAMPLING_OFFSET_STRIDE=1, token_output=_unused),
        "resin.backend.cuda.graphs": _module(
            "g", CudaGraphMode=_unused, CudaGraphStep=SimpleNamespace, GraphShape=tuple,
            resolve_decode_graph_shapes=_unused,
        ),
        "resin.backend.cuda.runner": _module(
            "r", CudaRunner=object, capture_sampling_inputs=_unused,
            graph_sample=lambda sampler, logits, sampling, step: logits.argmax(-1),
            pad_sampling_inputs=lambda sampler, plan, vocab, padding: {},
        ),
        "resin.backend.cuda.scoring": _module(
            "s", format_output=lambda logits, sampled, plan, prompt_logprobs=None: sampled,
            prompt_scores=_unused, score_completion=lambda logits, acceptance, plan: None,
        ),
        "resin.backend.cuda.slab": _module("s", graph_scratch_parent_count=_unused),
        "resin.backend.speculative": _module("s", SpeculativeStats=_unused),
        "resin_models_cuda": _package("resin_models_cuda"),
        "resin_models_cuda.qwen3_5": _package("resin_models_cuda.qwen3_5"),
        "resin_models_cuda.qwen4": _package("resin_models_cuda.qwen4"),
        "resin_models_cuda.qwen3_5.attention": _module("a", PagedAttentionRuntime=_unused),
        "resin_models_cuda.qwen3_5.cuda": _module(
            "c", Qwen3_5CudaRunner=_Qwen35Runner, _Completion=_Completion, _Feedback=_Feedback
        ),
        "resin_models_cuda.qwen3_5.gdn_decode": _module("g", gdn_commit=toy_gdn_commit),
        "resin_models_cuda.qwen4.attention": _module(
            "a", QsaGeometry=_unused, QsaPromptPart=_FakeQsaPromptPart, QsaPromptRun=_unused,
            QsaShiftedPromptRun=_FakeQsaShiftedPromptRun,
            QsaSparseRun=_unused, eager_decode_wrapper=_unused, sigmoid_gate=_fake_sigmoid_gate,
            graph_buffers=lambda queries, blocks, geometry, workspace: None,
        ),
        "resin_models_cuda.qwen4.cache": _module(
            "c", MTP_GROUP=2, PAGE_TOKENS=128, STATE_GROUP=1, TARGET_GROUP=0, Qwen4CacheArena=_unused,
            Qwen4CacheGeometry=_unused, Qwen4DeviceCache=object, packed_cache=PackedView,
            select_rows=lambda cache, rows: cache.select(rows),
        ),
        "resin_models_cuda.qwen4.checkpoint": _module(
            "c", DEFAULT_MODEL="unused", load_model=_unused, resolve_model_path=_unused
        ),
        "resin_models_cuda.qwen4.conv_prefill": _module(
            "cp", warmup_conv_prefill=_unused
        ),
        "resin_models_cuda.qwen4.pdl": _module("p", decode_pdl=_unused),
        "resin_models_cuda.qwen4.prefill_graphs": _module(
            "p", PrefillLayerGraphs=_unused, activation_reserve_use=_unused,
            region_buffer_bytes=_unused,
        ),
        "resin_models_cuda.qwen4.qsa_decode": _module(
            "q", decode_mode=_unused, split_max_rows=_unused
        ),
        "resin_models_cuda.qwen4.qsa_prefill": _module(
            "qp", prefill_mode=_unused, warmup_qsa_prefill=_unused, warmup_topk_radix=_unused
        ),
    }
    for name, module in fakes.items():
        monkeypatch.setitem(sys.modules, name, module)
    real = (
        ("resin.backend.cuda.completion", _COMPLETION),
        ("resin.backend.cuda.verification", _VERIFICATION),
        ("resin_models_cuda.qwen4.indexing", _QWEN4 / "indexing.py"),
        ("resin_models_cuda.qwen4.packing", _QWEN4 / "packing.py"),
        ("resin_models_cuda.qwen4.cuda", _QWEN4 / "cuda.py"),
    )
    for name, _ in real:  # recorded, so teardown restores whatever was there
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    modules = {name: _load_file(name, path) for name, path in real}
    sys.modules["resin.backend.cuda"].verification = modules["resin.backend.cuda.verification"]
    return modules["resin_models_cuda.qwen4.cuda"]


class Session:
    """One runner as ``Qwen4CudaRunner.__init__`` leaves it, over the toy model, its
    graph step bodies built up front (as at capture) and replayed by running them on
    their static input buffers; plus each sequence's anchor, position and output."""

    def __init__(self, module, k, max_batch, mode) -> None:
        self.module, self.k, self.mode = module, k, mode
        runner = object.__new__(module.Qwen4CudaRunner)
        self.runner, self.cache = runner, ToyCache()
        runner.device = torch.device("cpu")
        runner.config = SimpleNamespace(
            hidden_size=H, hc_hidden_size=MULTI, eos_token_id=EOS, linear_layer_count=1,
            linear_num_value_heads=1, linear_key_head_dim=1, linear_value_head_dim=1,
        )
        runner.cache_geometry = SimpleNamespace(
            conv_state_length=CONV, ngram_context=NGRAM, ple_state_length=PLE,
            include_mtp=bool(k),
        )
        runner.cache_layout = SimpleNamespace(decode_write_extra_tokens=int(bool(k)))
        runner._model = SimpleNamespace(
            language_model=ToyLanguageModel(), mtp=ToyMTP() if k else None, logits=toy_logits
        )
        runner.speculative_draft_tokens = k
        runner.speculative_max_batch = max_batch if k else None
        runner._seed_width = H + MULTI
        runner._pending = torch.zeros(1, max_batch, k, dtype=torch.float64) if k else None
        runner._verify_offsets = torch.arange(k + 1)
        runner._drafts, runner._draft_hidden = {}, {}
        runner.qsa = SimpleNamespace(block=4)
        runner.vocab_size = V
        runner._speculation = None
        runner.runner_config = SimpleNamespace(max_accepted_per_step=k + 1)
        runner._graph_device_caches, runner._graph_attention = {}, {}
        runner._graph_acceptance, runner._graph_logits = {}, {}
        runner._graph_next_hidden, runner._feedback_graph_inputs = {}, {}
        runner._spec_acceptance, runner._spec_logits = {}, {}
        runner._spec_next_seed, runner._spec_feedback_inputs = {}, {}
        runner._graph_rotary = {}
        runner._qsa_split = False
        runner._qsa_split_rows = None
        runner._qsa_prefill_fused = False
        runner._qsa_pdl = False
        runner._continuation = module.CudaContinuation()
        cache = self.cache
        runner._cache = SimpleNamespace(
            graph_cache=lambda batch, width: cache,
            graph_device_inputs=lambda graph_cache: {},
            graph_plan_inputs=lambda graph_cache, cache_plan: {},
            tensorize=lambda cache_plan, staging: cache,
            reset_null=lambda: None,
        )
        runner._sampler = SimpleNamespace(
            empty=lambda batch, device: None,
            graph_inputs=lambda sampling: {},
            sample_block=lambda logits, sampling, start_step: logits.argmax(-1),
        )
        runner._prefill_graphs = lambda: contextlib.nullcontext()
        runner._prefill_layers = SimpleNamespace(run=_unused)
        runner._sample = lambda logits, plan, step=0: logits.argmax(-1)
        runner._sparse = lambda *args, **kwargs: None
        runner._block_rotary = lambda num_blocks: None
        runner._packed_attention = lambda *args, **kwargs: None
        # The deployment's catalogs: ordinary graphs up to the batch limit, drafting
        # graphs up to the drafting limit.
        self.shapes = {
            "decode": ((ROWS_MAX, LENGTH),),
            "speculative": ((max_batch, LENGTH),) if k else (),
        }
        runner._select_cuda_graph = lambda mode, match: next(
            (shape for shape in self.shapes[mode] if match(shape)), None
        )
        steps = {("decode", shape): runner._new_decode_graph_step(shape) for shape in self.shapes["decode"]}
        steps.update(
            {
                ("speculative", shape): runner._new_speculative_graph_step(shape)
                for shape in self.shapes["speculative"]
            }
        )

        def replay(mode, shape, inputs):
            step = steps[mode, shape]
            for name, buffer in step.inputs.items():
                value = inputs[name]
                buffer.copy_(value if isinstance(value, torch.Tensor) else torch.as_tensor(value))
            cache.bind(self.batch, shape[0])
            step.launch()

        runner._run_cuda_graph = replay
        # Every drafting step, counted where it runs (eagerly or in a step body).
        self.drafting_steps = 0
        draft_step = runner._draft_step

        def counted(*args, **kwargs):
            self.drafting_steps += 1
            return draft_step(*args, **kwargs)

        runner._draft_step = counted
        self.anchor, self.position, self.output, self.log = {}, {}, {}, []
        self.batch: list[int] = []

    def prefill(
        self,
        prompts: dict[int, tuple[int, ...]],
        first_chunk: dict[int, int] | None = None,
        cached: dict[int, int] | None = None,
    ):
        """Packed prompt steps over ``prompts`` (sequence -> tokens): one step, or two
        when ``first_chunk`` gives each sequence's first-step length. ``cached``
        (one step only) gives tokens already in the cache (a prefix hit)."""
        sequences = list(prompts)
        assert cached is None or first_chunk is None
        start = cached or dict.fromkeys(sequences, 0)
        chunks = (
            [{s: prompts[s][start[s] :] for s in sequences}]
            if first_chunk is None
            else [
                {s: prompts[s][: first_chunk[s]] for s in sequences},
                {s: prompts[s][first_chunk[s] :] for s in sequences},
            ]
        )
        contexts = dict(start)
        sampled = None
        for chunk in chunks:
            spans, ids, positions, start = [], [], [], 0
            for sequence in sequences:
                tokens = chunk[sequence]
                spans.append((start, start + len(tokens)))
                ids.extend(tokens)
                positions.extend(range(contexts[sequence], contexts[sequence] + len(tokens)))
                start += len(tokens)
            plan = SimpleNamespace(
                phase=self.module.BatchPhase.PREFILL,
                context_lengths=[contexts[s] for s in sequences],
                needs_prompt_logprobs=False,
                sequence_ids=np.array(sequences, dtype=np.int64),
                num_sequences=len(sequences),
            )
            self.batch = sequences
            self.cache.bind(
                sequences,
                len(sequences),
                lease_ends={s: contexts[s] + len(chunk[s]) for s in sequences},
            )
            sampled = self.runner._eager_forward(
                plan, spans, self.cache, torch.tensor(ids), torch.tensor(positions)
            )
            for sequence in sequences:
                contexts[sequence] += len(chunk[sequence])
        for sequence, token in zip(sequences, sampled.tolist(), strict=True):
            self.anchor[sequence] = token
            self.position[sequence] = len(prompts[sequence])
            self.output[sequence] = [token]

    def decode(self, sequences: list[int]) -> bool:
        """One decode step over ``sequences``; returns whether it drafted."""
        before = self.drafting_steps
        plan = SimpleNamespace(
            phase=self.module.BatchPhase.DECODE,
            sequence_ids=np.array(sequences, dtype=np.int64),
            token_ids=np.array([self.anchor[s] for s in sequences], dtype=np.int64),
            positions=np.array([self.position[s] for s in sequences], dtype=np.int64),
            num_sequences=len(sequences),
            needs_logprobs=False,
        )
        self.batch = sequences
        extra = self.runner.cache_layout.decode_write_extra_tokens
        self.cache.bind(
            sequences,
            len(sequences),
            lease_ends={s: self.position[s] + 1 + self.k + extra for s in sequences},
        )  # eager reads, and a graph step's reseed
        if self.mode == "graph":
            cache_plan = SimpleNamespace(
                groups=[SimpleNamespace(block_indptr=np.arange(len(sequences) + 1))]
            )
            emitted = self.runner._graph_forward(plan, cache_plan)
        else:
            emitted = self.runner._eager_forward(
                plan, None, self.cache, torch.tensor(plan.token_ids), torch.tensor(plan.positions)
            )
        if isinstance(emitted, torch.Tensor):  # _ordinary_decode's sampled tokens
            emitted = [[token] for token in emitted.tolist()]
        drafted = self.drafting_steps > before
        for row, sequence in enumerate(sequences):
            assert 1 <= len(emitted[row]) <= self.k + 1
            self.log.append((sequence, self.position[sequence], len(emitted[row]) - 1, drafted))
            self.output[sequence].extend(emitted[row])
            self.position[sequence] += len(emitted[row])
            self.anchor[sequence] = emitted[row][-1]
        return drafted

    def restore_prefix(self, source_seq: int, target_seq: int, cached: int) -> None:
        """Simulate a prefix-cache hit of length ``cached`` from ``source_seq`` to ``target_seq``:
        copies the state atom at ``cached - 1`` (including ``target_hidden_states``) and shares
        shifted ``MTP_GROUP`` physical slots ``0 .. cached - 1`` as read-only."""
        cache = self.cache
        src_slot = source_seq * LENGTH + (cached - 1)
        dst_slot = target_seq * LENGTH + (cached - 1)
        for states in (
            cache.recurrent_states, cache.convolution_states, cache.ngram_context,
            cache.ple_conv_states, cache.target_hidden_states,
        ):
            states[dst_slot] = states[src_slot]
        cache.draft_kv[target_seq, :cached] = cache.draft_kv[source_seq, :cached]
        cache.readonly_prefix[target_seq] = cached

    def release(self, sequences):
        self.runner.release(sequences)


# ------------------------------------------------------------------ the workload
PROMPTS = {
    0: (3, 7, 1, 9, 4, 4, 10, 2, 6),
    1: (5, 0, 8, 2, 11),
    2: (9, 9, 1, 3, 6, 0, 7, 2, 8, 5, 10, 4, 1),
}
FIRST_CHUNK = {0: 4, 1: 1, 2: 8}  # tokens of each prompt in the first prompt step
GENERATE = 24


def _true_sequence(prompt, total):
    """Plain greedy loop: tokens by position and the state after each."""
    tokens, states, state = list(prompt), [], fresh_state()
    for token in tokens:
        state = advance(state, token)
        states.append(state)
    while len(tokens) < total:
        tokens.append(next_token(states[-1]))
        state = advance(state, tokens[-1])
        states.append(state)
    return tokens, states


def _reference(sequence, count=GENERATE):
    prompt = PROMPTS[sequence]
    return _true_sequence(prompt, len(prompt) + count)[0][len(prompt) :]


def _expected_accepted(tokens, states, anchor, k):
    """Drafts kept at the step whose anchor sits at ``anchor``: the chain from the
    true state after the anchor, exact match."""
    state, kept = states[anchor], 0
    for step in range(k):
        predicted = anchor + 1 + step
        draft = drafter_token(state, predicted)
        if draft != tokens[predicted]:
            break
        kept += 1
        state = advance(state, draft)
    return kept


def _run(session, sequences):
    while min(len(session.output[s]) for s in sequences) < GENERATE:
        session.decode(sequences)


# --------------------------------------------------------------------- the tests
@pytest.mark.parametrize("mode", ["eager", "graph"])
@torch.inference_mode()
def test_plain_decode_matches_the_greedy_loop(runner_module, mode):
    session = Session(runner_module, 0, ROWS_MAX, mode)
    session.prefill(PROMPTS, FIRST_CHUNK)
    _run(session, list(PROMPTS))
    for sequence in PROMPTS:
        assert session.output[sequence][:GENERATE] == _reference(sequence)


@pytest.mark.parametrize("mode", ["eager", "graph"])
@pytest.mark.parametrize("k", [1, 2, 3])
@torch.inference_mode()
def test_speculative_decode_matches_plain_decode(runner_module, k, mode):
    session = Session(runner_module, k, 3, mode)
    session.prefill(PROMPTS, FIRST_CHUNK)
    _run(session, list(PROMPTS))
    for sequence in PROMPTS:
        assert session.output[sequence][:GENERATE] == _reference(sequence), sequence
    truth = {s: _true_sequence(PROMPTS[s], LENGTH) for s in PROMPTS}
    wanted = [
        (s, anchor, _expected_accepted(*truth[s], anchor, k), True)
        for s, anchor, _, _ in session.log
    ]
    assert session.log == wanted, "acceptance per step differs from the rule's replay"
    kept = [accepted for _, _, accepted, _ in session.log]
    assert max(kept) == k and min(kept) == 0  # full, partial and no acceptance occur


@pytest.mark.parametrize("mode", ["eager", "graph"])
@torch.inference_mode()
def test_a_sequence_without_a_seed_reseeds_from_its_stored_stream(runner_module, mode):
    """``_initialize_drafts`` (MTP pass on the anchor and the target stream stored
    at P - 1) gives the same seed the previous step's repair pass gave: same acceptance."""
    logs = []
    for drop in (False, True):
        session = Session(runner_module, 2, 3, mode)
        session.prefill(PROMPTS, FIRST_CHUNK)
        session.decode(list(PROMPTS))
        if drop:
            del session.runner._draft_hidden[1]
        _run(session, list(PROMPTS))
        logs.append((dict(session.output), session.log))
    assert logs[0] == logs[1]


@pytest.mark.parametrize("mode", ["eager", "graph"])
@torch.inference_mode()
def test_a_batch_over_the_limit_maintains_mtp_and_resumes_drafting(runner_module, mode):
    """Three rows over a limit of 2 maintain shifted MTP KV and target_hidden_states
    during prefill and ordinary decode; once one leaves, the remaining two fit the
    limit and resume drafting with exact acceptance."""
    session = Session(runner_module, 2, 2, mode)
    session.prefill(PROMPTS, FIRST_CHUNK)
    for _ in range(3):
        assert not session.decode([0, 1, 2])
    assert session.drafting_steps == 0
    session.release([2])
    _run(session, [0, 1])
    assert session.drafting_steps > 0
    for sequence in (0, 1):
        assert session.output[sequence][:GENERATE] == _reference(sequence)
    truth = {s: _true_sequence(PROMPTS[s], LENGTH) for s in (0, 1)}
    drafted_log = [(s, anchor, kept) for s, anchor, kept, drafted in session.log if drafted]
    assert drafted_log == [
        (s, anchor, _expected_accepted(*truth[s], anchor, 2)) for s, anchor, _ in drafted_log
    ]


@pytest.mark.parametrize("mode", ["eager", "graph"])
@torch.inference_mode()
def test_a_drafting_row_resumes_after_sharing_an_ordinary_step(runner_module, mode):
    """Limit 1: sequence 0 drafts alone; once sequence 1 joins (two rows), both
    decode ordinarily while maintaining MTP KV and target_hidden_states; after
    sequence 1 leaves, sequence 0 resumes drafting with exact acceptance."""
    session = Session(runner_module, 3, 1, mode)
    session.prefill({0: PROMPTS[0]})
    for _ in range(3):
        assert session.decode([0])
    session.prefill({1: PROMPTS[1]})
    for _ in range(2):
        assert not session.decode([0, 1])
    session.release([1])
    for _ in range(3):
        assert session.decode([0])
    _run(session, [0])
    truth0 = _true_sequence(PROMPTS[0], LENGTH)
    drafted_log = [(s, anchor, kept) for s, anchor, kept, drafted in session.log if drafted]
    assert drafted_log == [
        (s, anchor, _expected_accepted(*truth0, anchor, 3)) for s, anchor, _ in drafted_log
    ]
    for sequence, generated in session.output.items():
        count = len(generated)
        assert generated == _reference(sequence, count), sequence


@pytest.mark.parametrize("mode", ["eager", "graph"])
@pytest.mark.parametrize("cached", [4, 8])
@torch.inference_mode()
def test_a_prompt_starting_on_a_prefix_hit_drafts_with_exact_acceptance(
    runner_module, mode, cached
):
    """Sequence 3 starts on a prefix-cache hit (including a 1-token uncached suffix
    when cached == 8 on a 9-token prompt): shifted MTP KV and target_hidden_states
    are restored from sequence 0's checkpoint, the suffix writes only physical slots
    >= cached (never touching shared read-only prefix slots), and sequence 3 drafts
    with exact acceptance and tokens matching plain decode."""
    session = Session(runner_module, 3, 1, mode)
    session.prefill({0: PROMPTS[0]}, first_chunk={0: cached})
    session.restore_prefix(0, 3, cached)
    session.prefill({3: PROMPTS[0]}, cached={3: cached})
    before = session.drafting_steps
    _run(session, [3])
    assert session.drafting_steps > before
    assert session.output[3][:GENERATE] == _reference(0)
    truth0 = _true_sequence(PROMPTS[0], LENGTH)
    seq3_log = [(anchor, kept, drafted) for s, anchor, kept, drafted in session.log if s == 3]
    assert seq3_log == [
        (anchor, _expected_accepted(*truth0, anchor, 3), True) for anchor, _, _ in seq3_log
    ]


@pytest.mark.parametrize("mode", ["eager", "graph"])
@torch.inference_mode()
def test_prefix_hit_from_ordinary_decode_checkpoint_drafts_with_exact_acceptance(
    runner_module, mode
):
    """A prefix checkpoint formed after an over-limit prefill and ordinary decode
    steps still holds complete shifted MTP KV and target_hidden_states, so a
    follow-up request resuming at that decode boundary drafts with exact acceptance."""
    session = Session(runner_module, 2, 1, mode)
    session.prefill({0: PROMPTS[0], 1: PROMPTS[1]})
    for _ in range(3):
        assert not session.decode([0, 1])
    # Sequence 0 has processed len(PROMPTS[0]) + 3 tokens through ordinary decode.
    cached = session.position[0]
    prefix_tokens = PROMPTS[0] + tuple(session.output[0][:3])
    followup = prefix_tokens + (4, 1)
    session.restore_prefix(0, 3, cached)
    session.prefill({3: followup}, cached={3: cached})
    before = session.drafting_steps
    _run(session, [3])
    assert session.drafting_steps > before
    truth = _true_sequence(followup, LENGTH)
    assert session.output[3][:GENERATE] == truth[0][len(followup) : len(followup) + GENERATE]
    seq3_log = [(anchor, kept, drafted) for s, anchor, kept, drafted in session.log if s == 3]
    assert seq3_log == [
        (anchor, _expected_accepted(*truth, anchor, 2), True) for anchor, _, _ in seq3_log
    ]


@pytest.mark.parametrize("mode", ["eager", "graph"])
@torch.inference_mode()
def test_single_token_fresh_prompt_drafts_cleanly(runner_module, mode):
    """A 1-token fresh prompt skips _prefill_draft (no pair exists yet) and seeds
    logical position 0 at physical slot 1 on its first decode step via _initialize_drafts."""
    session = Session(runner_module, 2, 1, mode)
    prompt = (7,)
    session.prefill({0: prompt})
    _run(session, [0])
    assert session.drafting_steps > 0
    truth = _true_sequence(prompt, LENGTH)
    assert session.output[0][:GENERATE] == truth[0][1 : 1 + GENERATE]
    log = [(anchor, kept, drafted) for s, anchor, kept, drafted in session.log if s == 0]
    assert log == [(anchor, _expected_accepted(*truth, anchor, 2), True) for anchor, _, _ in log]


@torch.inference_mode()
def test_packed_attention_run_gated_all_sparse_mixed_multi_and_single_rows(
    runner_module, monkeypatch
):
    """An all-sparse packed MTP prefill batch with multi-token rows before single-token rows:
    ``_packed_attention`` places single-token sparse rows before multi-token rows in
    ``parts``/``sparse_tokens``, so ``_PackedAttention.run_gated`` must still gather
    queries/gates/index_queries by ``tokens`` and scatter outputs back by ``tokens``."""
    recorded: list[tuple[int, int, torch.Tensor, torch.Tensor, torch.Tensor]] = []

    class _StubQsaSparseRun:
        def __init__(self, cache, geometry, positions, num_blocks, *, group=0, shift=0, **_):
            assert group == runner_module.MTP_GROUP and shift == 1
            self.cache = cache
            self.positions = positions

        def decode_gated(
            self, layer, query, gate, index_query, norm_weight, eps, *rotary, pdl, force_splits
        ):
            assert layer == 0 and pdl is False and force_splits == 1
            n = query.shape[0]
            assert self.positions.shape == (n,)
            seqs = self.cache.sequences
            per_query_seq = seqs if len(seqs) == n else seqs[:1].expand(n)
            out = torch.empty((n, query.shape[1] * query.shape[2]), dtype=query.dtype)
            for i in range(n):
                seq = int(per_query_seq[i])
                pos = int(self.positions[i])
                recorded.append((seq, pos, query[i].clone(), gate[i].clone(), index_query[i].clone()))
                iq_tag = index_query[i].float().mean()
                val = query[i].float().reshape(-1) * torch.sigmoid(gate[i].float().reshape(-1))
                out[i] = (val + iq_tag * 10.0 + seq * 100.0 + pos * 0.25).to(query.dtype)
            return out

    monkeypatch.setattr(runner_module, "QsaSparseRun", _StubQsaSparseRun)

    runner = object.__new__(runner_module.Qwen4CudaRunner)
    runner.device = torch.device("cpu")
    runner.qsa = SimpleNamespace(block=4, dense_limit=lambda: 10)
    runner._block_rotary = lambda num_blocks: (None, None)
    runner._qsa_eager = None
    runner._qsa_prefill_fused = False
    runner._qsa_pdl = False

    cache = ToyCache()
    # 4 all-sparse rows (all contexts > dense_limit=10): multi, single, multi, single.
    cache.bind([0, 1, 2, 3], 4)
    spans = [(0, 3), (3, 4), (4, 6), (6, 7)]
    contexts = [20, 30, 40, 50]
    positions = torch.tensor([20, 21, 22, 30, 40, 41, 50], dtype=torch.long)
    packing = runner_module.PackedRows(spans, runner.device)

    packed = runner._packed_attention(
        cache, packing, contexts, positions, group=runner_module.MTP_GROUP, shift=1
    )
    assert packed.dense is None
    assert packed.sparse is not None
    # Single-token rows (tokens 3, 6) are ordered ahead of multi-token rows (0, 1, 2, 4, 5).
    assert packed.sparse[0].tolist() == [3, 6, 0, 1, 2, 4, 5]

    g = torch.Generator().manual_seed(17)
    total, heads, dim, idx_heads, idx_dim = 7, 2, 4, 2, 4
    query = torch.randn((1, total, heads, dim), generator=g, dtype=torch.float32)
    gate = torch.randn((1, total, heads, dim), generator=g, dtype=torch.float32)
    index_query = torch.randn((1, total, idx_heads, idx_dim), generator=g, dtype=torch.float32)
    norm_weight = torch.zeros(idx_dim, dtype=torch.float32)

    got = packed.run_gated(0, query, gate, index_query, norm_weight, 1e-6)
    assert got.shape == (1, total, heads * dim)

    # Verify every token was routed to its own row/position cache with its own inputs.
    token_meta = [
        (0, 20), (0, 21), (0, 22), (1, 30), (2, 40), (2, 41), (3, 50)
    ]
    by_seq_pos = {(seq, pos): tok for tok, (seq, pos) in enumerate(token_meta)}
    assert len(recorded) == total
    seen = set()
    for seq, pos, rq, rg, riq in recorded:
        tok = by_seq_pos[seq, pos]
        seen.add(tok)
        torch.testing.assert_close(rq, query[0, tok], rtol=0, atol=0)
        torch.testing.assert_close(rg, gate[0, tok], rtol=0, atol=0)
        torch.testing.assert_close(riq, index_query[0, tok], rtol=0, atol=0)
    assert seen == set(range(total))

    # Verify outputs are scattered back to the original packed token order.
    expected = torch.empty((1, total, heads * dim), dtype=torch.float32)
    for tok, (seq, pos) in enumerate(token_meta):
        iq_tag = index_query[0, tok].mean()
        val = query[0, tok].reshape(-1) * torch.sigmoid(gate[0, tok].reshape(-1))
        expected[0, tok] = val + iq_tag * 10.0 + seq * 100.0 + pos * 0.25
    torch.testing.assert_close(got, expected, rtol=0, atol=0)


@torch.inference_mode()
def test_packed_attention_run_gated_mixed_dense_and_sparse_rows(runner_module, monkeypatch):
    """A packed MTP prefill batch mixing dense heads with both multi-token and single-token
    sparse tails routes every token to the right path and scatters outputs back in order."""

    class _StubDense:
        def __init__(self, expected_tokens: int) -> None:
            self.expected_tokens = expected_tokens

        def run(self, q, layer):
            assert layer == 0 and q.shape[1] == self.expected_tokens
            return q * 2.0 + 1.0

    class _StubQsaSparseRun:
        def __init__(self, cache, geometry, positions, num_blocks, *, group=0, shift=0, **_):
            assert group == runner_module.MTP_GROUP and shift == 1
            self.cache = cache
            self.positions = positions

        def decode_gated(
            self, layer, query, gate, index_query, norm_weight, eps, *rotary, pdl, force_splits
        ):
            n = query.shape[0]
            seqs = self.cache.sequences
            per_query_seq = seqs if len(seqs) == n else seqs[:1].expand(n)
            out = torch.empty((n, query.shape[1] * query.shape[2]), dtype=query.dtype)
            for i in range(n):
                seq = int(per_query_seq[i])
                pos = int(self.positions[i])
                iq_tag = index_query[i].float().mean()
                val = query[i].float().reshape(-1) * torch.sigmoid(gate[i].float().reshape(-1))
                out[i] = (val + iq_tag * 10.0 + seq * 100.0 + pos * 0.25).to(query.dtype)
            return out

    monkeypatch.setattr(runner_module, "QsaSparseRun", _StubQsaSparseRun)

    runner = object.__new__(runner_module.Qwen4CudaRunner)
    runner.device = torch.device("cpu")
    runner.qsa = SimpleNamespace(block=4, dense_limit=lambda: 10)
    runner.softmax_scale = 0.5
    runner._block_rotary = lambda num_blocks: (None, None)
    runner._qsa_eager = None
    runner._qsa_prefill_fused = False
    runner._qsa_pdl = False
    runner._attention = SimpleNamespace(
        prepare=lambda dense_cache, *, tokens, **kwargs: _StubDense(tokens)
    )

    cache = ToyCache()
    cache.bind([0, 1, 2], 3)
    # Row 0: pos 8, 9, 10 (dense) + pos 11 (single-token sparse);
    # Row 1: pos 20, 21 (multi-token sparse);
    # Row 2: pos 30 (single-token sparse).
    spans = [(0, 4), (4, 6), (6, 7)]
    contexts = [8, 20, 30]
    positions = torch.tensor([8, 9, 10, 11, 20, 21, 30], dtype=torch.long)
    packing = runner_module.PackedRows(spans, runner.device)

    packed = runner._packed_attention(
        cache, packing, contexts, positions, group=runner_module.MTP_GROUP, shift=1
    )
    assert packed.dense is not None
    assert packed.dense_tokens.tolist() == [0, 1, 2]
    assert packed.sparse[0].tolist() == [3, 6, 4, 5]

    g = torch.Generator().manual_seed(23)
    total, heads, dim, idx_heads, idx_dim = 7, 2, 4, 2, 4
    query = torch.randn((1, total, heads, dim), generator=g, dtype=torch.float32)
    gate = torch.randn((1, total, heads, dim), generator=g, dtype=torch.float32)
    index_query = torch.randn((1, total, idx_heads, idx_dim), generator=g, dtype=torch.float32)
    norm_weight = torch.zeros(idx_dim, dtype=torch.float32)

    got = packed.run_gated(0, query, gate, index_query, norm_weight, 1e-6)
    expected = torch.empty((1, total, heads * dim), dtype=torch.float32)
    for tok in (0, 1, 2):
        expected[0, tok] = (query[0, tok] * 2.0 + 1.0).reshape(-1) * torch.sigmoid(
            gate[0, tok].reshape(-1)
        )
    for tok, (seq, pos) in ((3, (0, 11)), (4, (1, 20)), (5, (1, 21)), (6, (2, 30))):
        iq_tag = index_query[0, tok].mean()
        val = query[0, tok].reshape(-1) * torch.sigmoid(gate[0, tok].reshape(-1))
        expected[0, tok] = val + iq_tag * 10.0 + seq * 100.0 + pos * 0.25
    torch.testing.assert_close(got, expected, rtol=0, atol=0)


@pytest.mark.parametrize("mode", ["eager", "graph"])
@torch.inference_mode()
def test_rejection_sampling_verification_eager_and_graph(runner_module, monkeypatch, mode):
    """RESIN_SPEC_VERIFY=rejection keeps greedy decode bit-exact and runs lossless rejection
    verification (using draft_logits and target_logits) for unfiltered stochastic rows in both
    eager and captured-graph modes."""
    import resin.backend.cuda.verification as ver_mod

    monkeypatch.setenv("RESIN_SPEC_VERIFY", "rejection")
    verify_calls = []
    real_verify = ver_mod.verify

    def _deterministic_uniforms(seeds, offsets):
        # Deterministic uniforms in (0, 1) on CPU without CUDA Philox.
        return torch.full(offsets.shape, 0.25, dtype=torch.float64, device=offsets.device)

    def _tracked_verify(drafts, draft_logits, targets, target_logits, positions, tensors, **_):
        verify_calls.append((tuple(drafts.shape), tuple(draft_logits.shape), tuple(target_logits.shape)))
        return real_verify(
            drafts, draft_logits, targets, target_logits, positions, tensors, uniforms=_deterministic_uniforms
        )

    monkeypatch.setattr(ver_mod, "verify", _tracked_verify)

    def _make_sampling(batch, stochastic):
        return SimpleNamespace(
            temperatures=torch.ones(batch, dtype=torch.float32),
            top_ps=torch.ones(batch, dtype=torch.float32),
            top_ks=torch.full((batch,), V, dtype=torch.int32),
            seeds=torch.zeros(batch, dtype=torch.int64),
            offsets=torch.zeros(batch, dtype=torch.int64),
            stochastic_mask=torch.full((batch,), stochastic, dtype=torch.bool),
        )

    # 1. Greedy rows under RESIN_SPEC_VERIFY=rejection stay bit-exact to plain decode.
    monkeypatch.setenv("RESIN_SPEC_VERIFY", "exact")
    session = Session(runner_module, 3, 3, mode)
    monkeypatch.setenv("RESIN_SPEC_VERIFY", "rejection")
    session.runner._sampler.empty = lambda batch, device: _make_sampling(batch, False)
    session.runner._sampler.tensors = lambda plan, vocab, device: _make_sampling(plan.num_sequences, False)
    # Rebuild graph step under RESIN_SPEC_VERIFY=rejection
    if mode == "graph":
        step = session.runner._new_speculative_graph_step((3, LENGTH))

        def replay_rej(m, shape, inputs):
            assert m == "speculative"
            for name, buf in step.inputs.items():
                val = inputs[name]
                buf.copy_(val if isinstance(val, torch.Tensor) else torch.as_tensor(val))
            session.cache.bind(session.batch, shape[0])
            step.launch()

        session.runner._run_cuda_graph = replay_rej

    session.prefill(PROMPTS, FIRST_CHUNK)
    _run(session, list(PROMPTS))
    assert len(verify_calls) > 0, f"RESIN_SPEC_VERIFY=rejection did not invoke verification.verify in {mode} mode"
    for sequence in PROMPTS:
        assert session.output[sequence][:GENERATE] == _reference(sequence), sequence
    truth = {s: _true_sequence(PROMPTS[s], LENGTH) for s in PROMPTS}
    wanted = [
        (s, anchor, _expected_accepted(*truth[s], anchor, 3), True)
        for s, anchor, _, _ in session.log
    ]
    assert session.log == wanted

    # 2. Stochastic unfiltered row: draft differs from target argmax, yet p(x)/q(x) > 0.25 -> accepted!
    verify_calls.clear()
    session2 = Session(runner_module, 2, 1, mode)
    session2.runner._sampler.empty = lambda batch, device: _make_sampling(batch, True)
    session2.runner._sampler.tensors = lambda plan, vocab, device: _make_sampling(plan.num_sequences, True)
    # Soften logits so p(draft) / q(draft) > 0.25 even when draft != target argmax (distance 1 in ToyMTP).
    orig_logits = session2.runner._model.logits
    session2.runner._model.logits = lambda hidden: orig_logits(hidden) * 0.1
    if mode == "graph":
        step2 = session2.runner._new_speculative_graph_step((1, LENGTH))

        def replay_stoch(m, shape, inputs):
            assert m == "speculative"
            for name, buf in step2.inputs.items():
                val = inputs[name]
                buf.copy_(val if isinstance(val, torch.Tensor) else torch.as_tensor(val))
            session2.cache.bind(session2.batch, shape[0])
            step2.launch()

        session2.runner._run_cuda_graph = replay_stoch

    session2.prefill({0: PROMPTS[0]})
    # Advance until anchor hits position where WRONG triggers draft != target argmax
    for _ in range(8):
        session2.decode([0])
    assert len(verify_calls) == 8
    # Under exact match, WRONG positions have accepted == 0; with u_accept=0.25 and soft logits,
    # exp(-0.4) > 0.25 so rejection sampling accepts drafts even at WRONG positions!
    assert all(kept == 2 for _, _, kept, _ in session2.log), f"expected rejection acceptance > exact, got {session2.log}"

    # 3. Stochastic rejection + residual replacement sampling (accepted < k) and graph output_ids[:, k:].
    verify_calls.clear()
    reject_uniform = [0.99]

    def _reject_uniforms(seeds, offsets):
        return torch.full(offsets.shape, reject_uniform[0], dtype=torch.float64, device=offsets.device)

    captured_decisions = []

    def _tracked_reject_verify(drafts, draft_logits, targets, target_logits, positions, tensors, **_):
        verify_calls.append((tuple(drafts.shape), tuple(draft_logits.shape), tuple(target_logits.shape)))
        acc = real_verify(
            drafts, draft_logits, targets, target_logits, positions, tensors, uniforms=_reject_uniforms
        )
        captured_decisions.append((int(acc.accepted_drafts[0].item()), acc.tokens[0].clone()))
        return acc

    monkeypatch.setattr(ver_mod, "verify", _tracked_reject_verify)
    session3 = Session(runner_module, 2, 1, mode)
    session3.runner._sampler.empty = lambda batch, device: _make_sampling(batch, True)
    session3.runner._sampler.tensors = lambda plan, vocab, device: _make_sampling(plan.num_sequences, True)
    # Sharp logits: at WRONG positions target argmax != draft so p(draft)/q(draft) << 0.99 -> rejected,
    # and residual mass concentrates on target's argmax token.
    step3 = None
    if mode == "graph":
        step3 = session3.runner._new_speculative_graph_step((1, LENGTH))

        def replay_reject(m, shape, inputs):
            assert m == "speculative"
            for name, buf in step3.inputs.items():
                val = inputs[name]
                buf.copy_(val if isinstance(val, torch.Tensor) else torch.as_tensor(val))
            session3.cache.bind(session3.batch, shape[0])
            step3.launch()

        session3.runner._run_cuda_graph = replay_reject

    session3.prefill({0: PROMPTS[0]})
    saw_rejection = False
    for _ in range(10):
        session3.decode([0])
        kept_last, toks_last = captured_decisions[-1]
        if kept_last < 2:
            saw_rejection = True
            if mode == "graph":
                assert step3 is not None
                # Graph output_ids layout is [drafts(k), acceptance.tokens(k + 1)].
                torch.testing.assert_close(step3.output[0, 2:], toks_last)
                # The replacement token at column kept_last must differ from the rejected draft.
                assert int(step3.output[0, 2 + kept_last].item()) != int(step3.output[0, kept_last].item())
    assert saw_rejection, f"expected at least one stochastic rejection (kept < 2), got {captured_decisions}"


def test_invalid_spec_verify_env_raises(runner_module, monkeypatch):
    import resin.backend.cuda.verification as ver_mod

    monkeypatch.setenv("RESIN_SPEC_VERIFY", "bogus")
    with pytest.raises(ValueError, match="RESIN_SPEC_VERIFY"):
        ver_mod.rule()
    monkeypatch.setenv("RESIN_SPEC_VERIFY_TRITON", "yes")
    with pytest.raises(ValueError, match="RESIN_SPEC_VERIFY_TRITON"):
        ver_mod.triton_enabled()
