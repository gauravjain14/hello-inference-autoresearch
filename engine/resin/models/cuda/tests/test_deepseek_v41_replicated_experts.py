"""replicated_experts: rows every expert rank holds, each rank's own experts, one all-reduce (two Gloo processes)."""

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from resin_models_cuda.deepseek_v41.experts import replicated_experts

EXPERTS, RANKS, DIM = 8, 2, 16


def _moe(hidden, indices, weights, start, stop):
    """Reference routed sum over the experts [start, stop): expert e maps x to (e + 1) * x."""
    out = torch.zeros(hidden.shape, dtype=torch.float32)
    for k in range(indices.shape[1]):
        owned = (indices[:, k] >= start) & (indices[:, k] < stop)
        scale = torch.where(owned, (indices[:, k] + 1).float() * weights[:, k], 0.0)
        out += scale[:, None] * hidden.float()
    return out


def _inputs():
    generator = torch.Generator().manual_seed(3)
    hidden = torch.randn(6, DIM, generator=generator)
    indices = torch.stack([torch.randperm(EXPERTS, generator=generator)[:3] for _ in range(6)]).int()
    return hidden, indices, torch.rand(6, 3, generator=generator)


def _worker(rank, path, results):
    dist.init_process_group("gloo", init_method=f"file://{path}", rank=rank, world_size=RANKS)
    hidden, indices, weights = _inputs()
    share = EXPERTS // RANKS

    def local(x, ids, w):
        return _moe(x, ids, w, rank * share, (rank + 1) * share)

    outs = []
    for valid in (None, torch.tensor(4), torch.tensor(0)):
        outs.append(replicated_experts(local, hidden, indices, weights, num_experts=EXPERTS, valid_rows=valid, group=None))
    empty = replicated_experts(local, hidden[:0], indices[:0], weights[:0], num_experts=EXPERTS,
                               valid_rows=torch.tensor(0), group=None)
    results.put((rank, [out.numpy() for out in outs], tuple(empty.shape), bool((indices == _inputs()[1]).all())))
    dist.destroy_process_group()


def test_two_ranks_add_up_to_the_whole_layer(tmp_path):
    context = mp.get_context("spawn")
    results = context.Queue()
    ranks = [context.Process(target=_worker, args=(rank, tmp_path / "store", results)) for rank in range(RANKS)]
    for process in ranks:
        process.start()
    got = sorted(results.get(timeout=120) for _ in ranks)
    for process in ranks:
        process.join(30)
        assert process.exitcode == 0
    hidden, indices, weights = _inputs()
    whole = _moe(hidden, indices, weights, 0, EXPERTS)
    for _, outs, empty, untouched in got:
        assert empty == (0, DIM) and untouched
        for out, valid in zip(outs, (6, 4, 0), strict=True):
            torch.testing.assert_close(torch.from_numpy(out[:valid]), whole[:valid])
            assert not out[valid:].any()  # padding rows reach no expert
    assert all((a == b).all() for a, b in zip(got[0][1], got[1][1], strict=True))  # the same bits on both ranks
