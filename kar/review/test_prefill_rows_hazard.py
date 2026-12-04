"""Prefill native-row translation (deepseek_v41/attention.py prefill_native_rows), CPU only. The op test's
"prefill_rows" mode never calls it (it is a 160-row decode-style call), and lane-k has no unit test of it.

* Nonempty histories must translate to exactly the rows the BF16 gather path reads (passes).
* Empty tables must give all -1 (no visible key). On lane-k both raise IndexError: a bounded-replay chunk that ends
  before swa_start has no SWA history rows, and a one-token C2 prefill has capacity // ratio == 0 compressed rows.
  Marked xfail(strict, IndexError): 'xfailed' = the hazard is present; XPASS (a failure) = fixed, drop the mark."""
from types import SimpleNamespace

import pytest
import torch

attention = pytest.importorskip("resin_models_cuda.deepseek_v41.attention")


def _setup(positions, *, swa_start, capacity, selected):
    cache = SimpleNamespace(window_rows=lambda history: history + 1000,
                            compressed_rows=lambda _layer, _ratio, history: history + 2000)
    metadata = SimpleNamespace(positions=positions,
                               valid_token_mask=torch.ones(positions.numel(), dtype=torch.bool))
    runtime = {"indices": selected}
    if swa_start is not None:
        runtime["swa_start"] = swa_start
    return cache, metadata, capacity, runtime


@pytest.mark.parametrize("swa_start", [None, 128, 2000])
def test_nonempty_matches_bf16_gather_layout(swa_start):
    layer = SimpleNamespace(layer_id=20, window_size=128, ratio=1)
    positions = torch.arange(1900, 2048)[None]
    selected = torch.randint(-1, 2048, (1, positions.shape[1], 8), dtype=torch.int32)
    cache, metadata, capacity, runtime = _setup(positions, swa_start=swa_start, capacity=2048, selected=selected)
    window, extra = attention.prefill_native_rows(layer, cache, metadata, capacity, runtime)
    rows, indices = runtime["prefill_layout"]["window"]
    expected = torch.where(indices >= 0, rows.reshape(-1)[indices.clamp_min(0)], -1).int()
    assert torch.equal(window, expected) and (window >= 0).any()
    # causal and window-bounded: row t sees positions max(lower, t - 127) .. t, newest last
    pos = positions[0]
    lower = swa_start or 0
    for t in (0, 50, 147):
        seen = window[0, t][window[0, t] >= 0] - 1000
        start = max(lower, int(pos[t]) - 127)
        assert seen.tolist() == list(range(start, int(pos[t]) + 1))
    assert torch.equal(extra, torch.where(selected >= 0, selected + 2000, -1).int())


@pytest.mark.xfail(strict=True, raises=IndexError, reason="lane-k: empty SWA history table is gathered through index 0")
def test_chunk_before_replay_suffix_has_no_window_history():
    layer = SimpleNamespace(layer_id=20, window_size=128, ratio=1)
    # 7,286-token prompt, swa_start = 7,286 - 140: the first 2,048-token chunk keeps one placeholder query.
    inputs = _setup(torch.tensor([[2047]]), swa_start=7146, capacity=2048,
                    selected=torch.tensor([[[0, 5, -1]]], dtype=torch.int32))
    window, _ = attention.prefill_native_rows(layer, *inputs)
    assert (window == -1).all()


@pytest.mark.xfail(strict=True, raises=IndexError, reason="lane-k: empty compressed table, clamp(0, -1) -> index -1")
def test_one_token_c2_prefill_has_no_compressed_rows():
    layer = SimpleNamespace(layer_id=20, window_size=128, ratio=2)
    inputs = _setup(torch.tensor([[0]]), swa_start=None, capacity=1,
                    selected=torch.tensor([[[-1, -1]]], dtype=torch.int32))
    _, extra = attention.prefill_native_rows(layer, *inputs)
    assert (extra == -1).all()
