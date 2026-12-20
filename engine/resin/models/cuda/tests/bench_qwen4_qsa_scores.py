"""Check and time Qwen4's fused decode QSA block scores on one GPU (no engine build).

At the decode graph width (40,960 tokens = 10,240 blocks) and the benchmark's real
context (~2,300 tokens), for batch 1, 8 and 16: the per-token path (the
``attention.block_keys`` ops + ``select_blocks`` scoring + top-k) against
``index_page_rows`` + ``block_scores`` + ``select_from_scores``. Reports score
differences and selected-block agreement, then times 10 layers (one decode step's
full-attention layers) of each path captured in a CUDA graph. Writes JSON to ``--out``.

    python tests/bench_qwen4_qsa_scores.py --out results/qsa.json
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import sys
from pathlib import Path

import torch

_PATH = Path(__file__).resolve().parents[1] / "resin_models_cuda" / "qwen4" / "qsa_scores.py"
_SPEC = importlib.util.spec_from_file_location("qwen4_qsa_scores_bench", _PATH)
ops = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = ops
_SPEC.loader.exec_module(ops)

PAGE, BLOCK, EPS = 128, 4, 1e-6
HEADS, DIM, ROTARY, TOP = 4, 128, 64, 512
WIDTH, CONTEXT, LAYERS = 40960, 2300, 10
ROWS_PER_UNIT = 2048


class _Cache:
    def __init__(self, table, index_rows):
        self.table, self.index_rows = table, index_rows

    def index_key_rows(self, layer, positions):
        pages = torch.gather(self.table, 1, torch.div(positions, PAGE, rounding_mode="floor"))
        return pages * ROWS_PER_UNIT + layer * PAGE + positions % PAGE


def _old_path(cache, layer, queries, positions, weight, cos, sin):
    rows = queries.shape[0]
    num_blocks = cos.shape[0]
    tokens = torch.arange(num_blocks * BLOCK, device=queries.device).expand(rows, -1)
    raw = cache.index_rows[cache.index_key_rows(layer, tokens)]
    pooled = raw.view(rows, num_blocks, BLOCK, -1).float().mean(2).to(raw.dtype)
    x = pooled.float()
    normed = (x * torch.rsqrt(x.square().mean(-1, keepdim=True) + EPS) * (1.0 + weight.float())).to(
        pooled.dtype
    )
    head, rest = normed[..., :ROTARY], normed[..., ROTARY:]
    first, second = head.chunk(2, dim=-1)
    keys = torch.cat((head * cos + torch.cat((-second, first), dim=-1) * sin, rest), dim=-1)
    scores = torch.relu(torch.bmm(queries.float(), keys.float().transpose(1, 2))).sum(1)
    scores = scores * (1.0 / math.sqrt(DIM))
    complete = torch.div(positions + 1, BLOCK, rounding_mode="floor")
    scores = torch.where(torch.arange(num_blocks, device=queries.device) < complete[:, None], scores, float("-inf"))
    return scores, torch.topk(scores, TOP, dim=-1).indices


def _new_path(cache, layer, queries, positions, weight, cos, sin, page_rows=None):
    if page_rows is None:
        page_rows = ops.index_page_rows(cache, queries.shape[0], cos.shape[0], BLOCK)
    scores = ops.block_scores(
        cache.index_rows, page_rows, layer, queries, positions, weight, EPS, cos, sin, BLOCK
    )
    return scores, ops.select_from_scores(scores, positions, BLOCK, TOP)[0]


def _time_graph(body, repeats=20):
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        body()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        body()
    for _ in range(3):
        graph.replay()
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(repeats):
        graph.replay()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) / repeats


def run(rows: int) -> dict:
    generator = torch.Generator().manual_seed(rows)
    num_blocks = WIDTH // BLOCK
    pages = WIDTH // PAGE
    table = torch.randperm(rows * pages, generator=generator).view(rows, pages).cuda()
    index_rows = torch.randn(rows * pages * ROWS_PER_UNIT, DIM, generator=generator).to("cuda", torch.bfloat16)
    cache = _Cache(table, index_rows)
    queries = torch.randn(rows, HEADS, DIM, generator=generator).to("cuda", torch.bfloat16)
    positions = (CONTEXT + torch.randint(0, 256, (rows,), generator=generator)).cuda()
    weight = (torch.randn(DIM, generator=generator) * 0.1).to("cuda", torch.bfloat16)
    inv = 1.0 / (1e7 ** (torch.arange(0, ROTARY, 2).float() / ROTARY))
    angles = (torch.arange(num_blocks) * BLOCK).float()[:, None] * inv
    angles = torch.cat((angles, angles), dim=-1)
    cos, sin = angles.cos().to("cuda", torch.bfloat16), angles.sin().to("cuda", torch.bfloat16)
    args = (cache, 1, queries, positions, weight, cos, sin)

    old_scores, old_selected = _old_path(*args)
    new_scores, new_selected = _new_path(*args)
    finite = torch.isfinite(old_scores)
    complete = torch.div(positions + 1, BLOCK, rounding_mode="floor").clamp(max=TOP)
    agree = []
    for row in range(rows):
        count = int(complete[row])
        a = set(old_selected[row, :count].tolist())
        b = set(new_selected[row, :count].tolist())
        agree.append(len(a & b) / max(1, count))

    def old_step():
        for layer in range(LAYERS):
            _old_path(cache, layer, queries, positions, weight, cos, sin)

    def new_step():
        page_rows = ops.index_page_rows(cache, rows, num_blocks, BLOCK)
        for layer in range(LAYERS):
            _new_path(cache, layer, queries, positions, weight, cos, sin, page_rows)

    return {
        "rows": rows,
        "inf_masks_equal": bool(torch.equal(torch.isinf(old_scores), torch.isinf(new_scores))),
        "score_max_abs": float((old_scores[finite] - new_scores[finite]).abs().max()),
        "score_max": float(old_scores[finite].abs().max()),
        "scores_bit_equal_frac": float((old_scores[finite] == new_scores[finite]).float().mean()),
        "selected_agreement_min": min(agree),
        "old_10_layers_ms": _time_graph(old_step),
        "new_10_layers_ms": _time_graph(new_step),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    results = {
        "device": torch.cuda.get_device_name(),
        "width": WIDTH,
        "context": CONTEXT,
        "cases": [run(rows) for rows in (1, 8, 16)],
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=1))
    print(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
