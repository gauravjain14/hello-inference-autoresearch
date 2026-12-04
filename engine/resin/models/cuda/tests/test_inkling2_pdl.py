"""RESIN_INKLING_PDL: a dependent chain of Inkling's Triton kernels (norm, short convolution, residual mix, loop-message
blend, FAR_FA attention with the sheared bias and its merge) gives the same bits with programmatic dependent launch as
without, eagerly (three times, so a missing wait would show) and replayed from a CUDA graph."""
import ast
from pathlib import Path

import pytest
import torch

gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")


def test_no_launch_sets_launch_pdl_twice():
    """RESIN_INKLING_PDL's `**pdl_launch()` on a launch that already passes launch_pdl (directly or in another `**`
    mapping) raises "got multiple values for keyword argument 'launch_pdl'" once the switch is on: D-step-3's decode
    graph capture failed so in mix_loop_messages (2026-12-04), which has its own launch_pdl on SM90."""
    import resin_models_cuda.inkling2 as package
    bad = []
    for path in sorted(Path(package.__file__).parent.glob("*.py")):
        for node in ast.walk(ast.parse(path.read_text())):
            if not isinstance(node, ast.Call):
                continue
            spread = [k for k in node.keywords if k.arg is None and isinstance(k.value, ast.Call)
                      and getattr(k.value.func, "id", None) == "pdl_launch"]
            if spread and any(k.arg == "launch_pdl" or (k.arg is None and k not in spread) for k in node.keywords):
                bad.append(f"{path.name}:{node.lineno}")
    assert not bad, f"launches given launch_pdl twice: {bad}"


def _chain(seed=0, rows=4096, width=2304):
    from resin_models_cuda.inkling2 import attention_sm90 as A
    from resin_models_cuda.inkling2 import triton as K
    g = torch.Generator(device="cuda").manual_seed(seed)
    x0 = torch.randn(1, rows, width, generator=g, device="cuda")
    state = torch.randn(1, 3, width, generator=g, device="cuda")
    conv_w = torch.randn(width, 4, generator=g, device="cuda") * 0.3
    query = torch.randn(3, width, generator=g, device="cuda") * 0.05
    norm_w = torch.randn(width, generator=g, device="cuda").to(torch.bfloat16)
    down = (torch.randn(64, 2 * width, generator=g, device="cuda") * 0.02).to(torch.bfloat16)
    gain = (torch.randn(width, 64, generator=g, device="cuda") * 0.05).to(torch.bfloat16)
    forget = (torch.randn(width, 64, generator=g, device="cuda") * 0.05).to(torch.bfloat16)
    pages = 64
    kv = (torch.randn(pages + 3, 2, 128, 8, 128, generator=g, device="cuda")).to(torch.bfloat16)
    table = torch.randperm(pages + 3, generator=g, device="cuda")[:pages].int().view(1, pages)
    rel = (torch.randn(rows, 24, 1024, generator=g, device="cuda") * 0.5).to(torch.bfloat16)
    gate = torch.randn(rows, 24 * 128, generator=g, device="cuda").to(torch.bfloat16)
    sinks = torch.randn(rows, 24, generator=g, device="cuda").to(torch.bfloat16)
    seqused = torch.tensor([pages * 128], dtype=torch.int32, device="cuda")
    cu = torch.tensor([0, rows], dtype=torch.int32, device="cuda")

    def run():
        y1, _ = K.short_convolution(x0, state, conv_w, None)
        mixed = K.block_attention_residual([x0, y1], query, True, None)
        blended = K.mix_loop_message_rows(mixed[0], mixed[1], down, gain, forget)
        normed = K.rms_norm(blended, norm_w, 1e-6, torch.bfloat16)
        q = normed.reshape(rows, 18, 128)[:, :18].repeat(1, 2, 1)[:, :24].contiguous()
        out = A.relative_attention(q, kv[:, 0], kv[:, 1], rel, gate, sinks, page_table=table, seqused_k=seqused,
                                   cu_seqlens_q=cu, max_query_len=rows, softmax_scale=0.1, window_left=None)
        return y1, mixed[2], blended, normed, out
    return run


@gpu
def test_pdl_chain_gives_the_same_bits(monkeypatch):
    from resin_models_cuda.inkling2 import pdl
    if not pdl.HAS_GDC:
        pytest.skip("this Triton has no gdc intrinsics")
    for k, v in (("RESIN_INKLING_FAR_FA", "1"), ("RESIN_INKLING_SHEAR_BIAS", "1"), ("RESIN_INKLING_LOOP_MIX_ROWS", "1")):
        monkeypatch.setenv(k, v)
    run = _chain()
    monkeypatch.setenv(pdl.PDL, "0")
    want = run()
    torch.cuda.synchronize()
    monkeypatch.setenv(pdl.PDL, "1")
    for _ in range(3):
        got = run()
        torch.cuda.synchronize()
        assert all(torch.equal(a, b) for a, b in zip(want, got, strict=True))
    run()  # warm under PDL before capture
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = run()
    for _ in range(3):
        graph.replay()
        torch.cuda.synchronize()
        assert all(torch.equal(a, b) for a, b in zip(want, captured, strict=True))


@gpu
@pytest.mark.parametrize("streams,tokens", [(3, 8), (1, 8), (3, 64)])
def test_pdl_controller_mix_gives_the_same_bits(streams, tokens, monkeypatch):
    """The decode and verify path's loop-message blend (mix_loop_messages, which launches with its own launch_pdl on
    SM90) under RESIN_INKLING_PDL=1: it launches, and gives the same bits, eagerly and replayed from a CUDA graph."""
    from resin_models_cuda.inkling2 import pdl
    from resin_models_cuda.inkling2 import triton as K
    g = torch.Generator(device="cuda").manual_seed(streams * 100 + tokens)
    width, rank = 2304, 64
    dests = tuple(torch.randn(tokens, width, generator=g, device="cuda") for _ in range(streams))
    messages = tuple(torch.randn(tokens, width, generator=g, device="cuda") for _ in range(streams))
    down = (torch.randn(streams, rank, 2 * width, generator=g, device="cuda") * 0.02).to(torch.bfloat16)
    gain = (torch.randn(streams, width, rank, generator=g, device="cuda") * 0.05).to(torch.bfloat16)
    forget = (torch.randn(streams, width, rank, generator=g, device="cuda") * 0.05).to(torch.bfloat16)
    monkeypatch.setenv(pdl.PDL, "0")
    want = K.mix_loop_messages(dests, messages, down, gain, forget)
    torch.cuda.synchronize()
    monkeypatch.setenv(pdl.PDL, "1")
    got = K.mix_loop_messages(dests, messages, down, gain, forget)
    torch.cuda.synchronize()
    assert torch.equal(want, got)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = K.mix_loop_messages(dests, messages, down, gain, forget)
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(want, captured)
