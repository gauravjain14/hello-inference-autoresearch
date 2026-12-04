"""sm90: row-partitioned CP's top-k claim (``cp_partition="rows"``).

Under row-partitioned CP a rank scores only its own segment of a chunk's index
queries, at the chunk's logits width. The selections equal single-rank prefill
only if the top-k of a row does not depend on which other rows share the call.
This checks that directly, with planted equal-score ties, for the selection the
indexer uses (DeepSelect, or the torch fallback when DeepSelect is absent).
"""

from __future__ import annotations

import json
import os

import pytest
import torch

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 9,
    reason="sm90 test",
)
DEVICE = torch.device("cuda", 0)


def record(name, **metrics):
    row = {"test": name, "gpu": torch.cuda.get_device_name(0), **metrics}
    path = os.environ.get("ARC_OPTEST_REPORT")
    if path:
        with open(path, "a") as handle:
            handle.write(json.dumps(row, default=float) + "\n")
    print(json.dumps(row, default=float))


def _scores_with_ties(rows, width, generator):
    """BF16 logits in which many columns share each value, so top-512 must break ties."""
    levels = torch.randn(64, generator=generator, device=DEVICE)
    picks = torch.randint(0, 64, (rows, width), generator=generator, device=DEVICE)
    return levels[picks].bfloat16()


@pytest.mark.parametrize("width,k", [(8192, 512), (65536, 512), (16384, 2048)])
def test_topk_of_a_row_does_not_depend_on_the_other_rows(width, k):
    from resin_models_cuda.deepseek_v41.hopper import _deep_select, topk_indices

    generator = torch.Generator(device=DEVICE).manual_seed(width + k)
    rows = 2048
    scores = _scores_with_ties(rows, width, generator)
    # Causal lengths as in one chunk at the end of a history (C2: one key per two positions).
    end = (width - rows // 2 + torch.arange(rows, device=DEVICE) // 2).clamp(max=width).int()
    whole = topk_indices(scores, k, end)
    mismatched = 0
    for start, stop in ((0, 1), (0, 512), (512, 1024), (1024, 2048), (1536, 2048), (2047, 2048)):
        part = topk_indices(scores[start:stop].contiguous(), k, end[start:stop].contiguous())
        mismatched += int((part != whole[start:stop]).any(-1).sum())
    record("cp_rows_topk_row_independence", width=width, k=k, rows=rows, mismatched_rows=mismatched,
           backend="deep_select" if _deep_select() is not None else "torch")
    assert mismatched == 0


def _bf16_linear(out_features, in_features, *, fp32_output, generator):
    from types import SimpleNamespace

    from resin_models_cuda.deepseek_v41.linear import PreparedLinear

    weight = (torch.randn(out_features, in_features, generator=generator, device=DEVICE) * 0.02).bfloat16()
    return PreparedLinear(SimpleNamespace(weight=weight, scale=None), use_fp32_output=fp32_output)


_ROUNDS_BY_ROW_COUNT = pytest.mark.xfail(
    strict=True,
    reason="DeepGEMM's BF16 GEMM rounds by row count at these shapes (measured: up to 3e-5 and 3e-2); "
    "row-partitioned CP therefore gathers the compressor input and projects the whole chunk",
)


@pytest.mark.parametrize(
    "name,out_features,fp32_output",
    [
        pytest.param("c2_compressor_projection", 1024, True, marks=_ROUNDS_BY_ROW_COUNT),  # [wgate | wkv]
        pytest.param("c1_compressor_wkv", 512, False, marks=_ROUNDS_BY_ROW_COUNT),
        ("index_weights_proj", 32, False),  # runs on a rank's own query rows under CP
    ],
)
def test_bf16_projection_rows_do_not_depend_on_row_count(name, out_features, fp32_output):
    """Which BF16 projections may run on a rank's segment alone: those whose rows match at any M."""
    generator = torch.Generator(device=DEVICE).manual_seed(out_features)
    linear = _bf16_linear(out_features, 5120, fp32_output=fp32_output, generator=generator)
    hidden = torch.randn(2048, 5120, generator=generator, device=DEVICE).bfloat16()
    whole = linear(hidden)
    report = {}
    for rows in (1, 140, 150, 256, 300, 512, 1024):
        for start in (0, rows):
            if start + rows > hidden.shape[0]:
                continue
            part = linear(hidden[start : start + rows].contiguous())
            diff = (part.float() - whole[start : start + rows].float()).abs()
            report[f"{start}+{rows}"] = float(diff.max())
    mismatched = {k: v for k, v in report.items() if v != 0.0}
    record("cp_rows_bf16_projection_m_invariance", projection=name, max_abs_by_slice=report,
           mismatched=len(mismatched))
    assert not mismatched


def test_fp8_block32_projection_rows_do_not_depend_on_row_count():
    from resin_models_cuda.deepseek_v41.hopper import fp8_block32_linear

    generator = torch.Generator(device=DEVICE).manual_seed(7)
    weight = (torch.randn(1792, 5120, generator=generator, device=DEVICE) * 0.02).to(torch.float8_e4m3fn)
    scale = torch.full((1792 // 32, 5120 // 32), 1.0, device=DEVICE).to(torch.float8_e8m0fnu)
    hidden = torch.randn(2048, 5120, generator=generator, device=DEVICE).bfloat16()
    whole = fp8_block32_linear(hidden, weight, scale)
    report = {}
    for rows in (1, 150, 300, 1024):
        part = fp8_block32_linear(hidden[:rows].contiguous(), weight, scale)
        report[str(rows)] = float((part.float() - whole[:rows].float()).abs().max())
    record("cp_rows_fp8_block32_m_invariance", max_abs_by_rows=report)
    assert all(v == 0.0 for v in report.values())


def test_output_projection_rows_do_not_depend_on_row_count():
    """sm90 O-A (cuBLAS BF16 bmm per group) on a rank's segment vs the whole chunk."""
    from types import SimpleNamespace

    from resin_models_cuda.deepseek_v41.hopper import HopperOutputProjection

    generator = torch.Generator(device=DEVICE).manual_seed(11)
    groups, rank, width = 8, 1024, 4096
    weight = (torch.randn(groups * rank, width, generator=generator, device=DEVICE) * 0.02).to(torch.float8_e4m3fn)
    scale = torch.full((groups * rank // 32, width // 32), 1.0, device=DEVICE).to(torch.float8_e8m0fnu)
    projection = HopperOutputProjection(SimpleNamespace(weight=weight, scale=scale), groups, rank)
    values = torch.randn(2048, groups, width, generator=generator, device=DEVICE).bfloat16()
    whole = projection(values.clone())
    report = {}
    for start, rows in ((0, 1), (0, 140), (0, 150), (150, 150), (0, 300), (0, 512), (512, 512), (0, 1024), (1024, 1024)):
        part = projection(values[start : start + rows].clone())
        report[f"{start}+{rows}"] = float((part.float() - whole[start : start + rows].float()).abs().max())
    record("cp_rows_output_projection_m_invariance", max_abs_by_slice=report)
    assert all(v == 0.0 for v in report.values())
