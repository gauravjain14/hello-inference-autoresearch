"""Teacher-forced reference pass with the checkpoint's own `inference/model.py` in reference precision (fidelity gate
part 2). One process per GPU (TP over the checkpoint's own Column/RowParallel layers, experts sharded by rank,
Engram rows sharded by rank), kernels from `ckpt_ref/kernel.py` (FP64 accumulation, the checkpoint's quantization
points), every all-reduce summed in FP64 and rounded once.

rank_main(rank, world, port, cfg_json) writes <out_dir>/ref_row<i>.npz per sequence:
  top_ids [n, K] int32, top_lps [n, K] float32 (reference log-softmax, rank order), lse [n] float64,
  at_ids [n, J] / at_lps [n, J]: the reference's logprobs on caller-supplied ids (vLLM's top-64), tokens [n].
Positions are next-token distributions: row t scores token t+1 (as prompt_logprobs[t+1] does in vLLM).
"""
from __future__ import annotations

import json
import os
import sys
import time


def _patch_collectives():
    """all_reduce in FP64 with one final rounding: the reference must not depend on NCCL's BF16 summation order."""
    import torch
    import torch.distributed as dist

    original = dist.all_reduce

    def all_reduce(tensor, op=dist.ReduceOp.SUM, group=None, async_op=False):
        if tensor.dtype in (torch.bfloat16, torch.float16, torch.float32) and op == dist.ReduceOp.SUM:
            wide = tensor.double()
            original(wide, op=op, group=group)
            tensor.copy_(wide)
            return None
        return original(tensor, op=op, group=group, async_op=async_op)

    dist.all_reduce = all_reduce


def _target_name(name: str) -> tuple[str, int | None] | None:
    """convert.py's renaming; returns (new name, shard dim or None) or None to skip."""
    mapping = {"embed": ("embed", 0), "wq_b": ("wq_b", 0), "wo_a": ("wo_a", 0), "wo_b": ("wo_b", 1),
               "head": ("head", 0), "attn_sink": ("attn_sink", 0), "weights_proj": ("weights_proj", 0)}
    if name.startswith("model."):
        name = name[len("model."):]
    if name.startswith("vision.") or name.startswith("aligner.") or name.startswith("mtp."):
        return None  # teacher-forced main-model scoring never reads them
    name = name.replace("self_attn", "attn").replace("mlp", "ffn")
    name = name.replace("weight_scale_inv", "scale").replace("e_score_correction_bias", "bias")
    if any(x in name for x in ["hc", "attn_sink", "tie2eid", "tid2eid", "ape", "image_"]):
        key = name.split(".")[-1]
    else:
        key = name.split(".")[-2]
    new_key, dim = mapping.get(key, (key, None))
    return name.replace(key, new_key), dim


def load_rank_weights(model, ckpt: str, rank: int, world: int, n_experts: int) -> dict:
    import torch
    from safetensors import safe_open

    index = json.load(open(f"{ckpt}/model.safetensors.index.json"))["weight_map"]
    params = dict(model.named_parameters())
    by_file: dict[str, list[str]] = {}
    for source, file in index.items():
        by_file.setdefault(file, []).append(source)
    loaded, skipped, t0 = 0, 0, time.time()
    pending_wo_a = {}
    for file, names in sorted(by_file.items()):
        with safe_open(f"{ckpt}/{file}", framework="pt", device="cpu") as f:
            for source in names:
                target = _target_name(source)
                if target is None:
                    skipped += 1
                    continue
                name, dim = target
                if "experts" in name and "shared_experts" not in name:
                    idx = int(name.split(".")[-3])
                    local = n_experts // world
                    if not rank * local <= idx < (rank + 1) * local:
                        continue
                    t = f.get_tensor(source)
                elif ".engram.embed." in name:
                    sl = f.get_slice(source)
                    rows = sl.get_shape()[0]
                    shard = (rows + world - 1) // world
                    t = sl[rank * shard: min((rank + 1) * shard, rows)]
                    if t.shape[0] < shard:
                        pad = t.new_full((shard - t.shape[0], t.shape[1]), 1 if name.endswith(".scale") else 0)
                        t = torch.cat([t, pad])
                elif dim is not None:
                    sl = f.get_slice(source)
                    shape = sl.get_shape()
                    shard = shape[dim] // world
                    index_ = [slice(None)] * len(shape)
                    index_[dim] = slice(rank * shard, (rank + 1) * shard)
                    t = sl[tuple(index_)]
                else:
                    t = f.get_tensor(source)
                if name.endswith("wo_a.weight") or name.endswith("wo_a.scale"):
                    pending_wo_a[name] = t
                    continue
                if "experts" in name and t.dtype == torch.int8:
                    t = t.view(torch.float4_e2m1fn_x2)
                _assign(params, name, t)
                loaded += 1
    for name in [n for n in pending_wo_a if n.endswith("wo_a.weight")]:
        weight, scale = pending_wo_a[name], pending_wo_a[name.replace("weight", "scale")]
        ob, ib = weight.size(0) // scale.size(0), weight.size(1) // scale.size(1)
        w = (weight.unflatten(0, (-1, ob)).unflatten(-1, (-1, ib)).float() * scale[:, None, :, None].float())
        _assign(params, name, w.flatten(2, 3).flatten(0, 1).bfloat16())  # convert.py: wo_a dequantized to BF16
        loaded += 1
    return {"loaded": loaded, "skipped_vision_mtp": skipped, "seconds": round(time.time() - t0, 1)}


def _assign(params: dict, name: str, t) -> None:
    p = params.get(name)
    if p is None:
        raise KeyError(f"no parameter {name}")
    if tuple(p.shape) != tuple(t.shape):
        raise ValueError(f"{name}: checkpoint {tuple(t.shape)} vs model {tuple(p.shape)}")
    torch = __import__("torch")
    with torch.no_grad():
        if p.dtype == t.dtype and p.element_size() == 1:  # FP8 / FP4x2 / E8M0 / int8: raw bytes
            p.data.view(torch.uint8).copy_(t.view(torch.uint8).to(p.device))
        else:
            p.data.copy_(t.to(p.device))  # float params (FP32 head, BF16 norms) convert in copy_


def _engram_to_host(M, model) -> None:
    """Keep each rank's Engram table shard in host memory; lookups gather rows on the CPU (exact, same math)."""
    import torch

    for module in model.modules():
        if not isinstance(module, M.ParallelEngramEmbedding):
            continue
        module.weight = torch.nn.Parameter(torch.empty(module.weight.shape, dtype=module.weight.dtype), requires_grad=False)
        module.scale = torch.nn.Parameter(torch.empty(module.scale.shape, dtype=module.scale.dtype), requires_grad=False)

        def forward(indices, _m=module):
            device = indices.device
            mask = (indices < _m.vocab_start_idx) | (indices >= _m.vocab_end_idx)
            local = (indices - _m.vocab_start_idx).masked_fill(mask, 0).cpu()
            flat = local.reshape(-1)  # gather raw bytes on the host (no float8 CPU kernels needed)
            values = _m.weight.data.view(torch.uint8).index_select(0, flat).to(device).view(_m.weight.dtype)
            scales = _m.scale.data.view(torch.uint8).index_select(0, flat).to(device).view(_m.scale.dtype)
            values = values.view(*local.shape, -1)
            scales = scales.view(*local.shape, -1)
            values = values.float().unflatten(-1, (-1, _m.block_size)) * scales.float().unsqueeze(-1)
            values = values.flatten(-2).to(torch.bfloat16).masked_fill(mask.unsqueeze(-1), 0)
            if M.world_size > 1:
                __import__("torch.distributed").distributed.all_reduce(values)
            return values

        module.forward = forward


def rank_main(rank: int, world: int, port: int, cfg_json: str) -> None:
    import numpy as np
    import torch
    import torch.distributed as dist

    cfg = json.loads(cfg_json)
    os.environ["ARC_CKPT_INFERENCE"] = cfg["inference_dir"]
    sys.path[:0] = [os.path.dirname(__file__), cfg["inference_dir"]]
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=world)
    _patch_collectives()
    status = {"rank": rank}

    def save(**kw):
        status.update(kw)
        with open(f"{cfg['out_dir']}/ref_rank{rank}_status.json", "w") as handle:
            json.dump(status, handle, indent=1, default=str)

    try:
        import model as M  # the checkpoint's inference/model.py, importing our `kernel`

        torch.set_default_dtype(torch.bfloat16)
        args = M.ModelArgs(**json.load(open(f"{cfg['inference_dir']}/config.json")))
        args.max_batch_size, args.max_seq_len = 1, cfg["max_seq_len"]
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(cfg["model_path"])
        t0 = time.time()
        with torch.device("cuda"):
            model = M.Transformer(args, tokenizer)
        save(build_s=round(time.time() - t0, 1), mem_gb=torch.cuda.memory_allocated() / 1e9)
        _engram_to_host(M, model)  # 2 x ~25 GB of FP8 hash-table rows per rank: look them up on the host
        torch.cuda.empty_cache()
        save(load=load_rank_weights(model, cfg["model_path"], rank, world, args.n_routed_experts),
             mem_after_load_gb=torch.cuda.memory_allocated() / 1e9)
        head_forward = model.head.forward
        model.head.forward = lambda x, full_logits=False: head_forward(x, full_logits=True)
        rows = json.load(open(cfg["rows_file"]))
        k = cfg.get("k", 1024)
        done = []
        for row in rows:
            ids = torch.tensor(row["ids"], dtype=torch.long, device="cuda")[None]
            t1 = time.time()
            with torch.inference_mode():
                _, logits, _ = model(ids, 0)
            if rank == 0:
                lp = torch.log_softmax(logits[0].double(), -1)        # [n, V], row t scores token t+1
                top = lp.topk(k, dim=-1)
                at = torch.tensor(row.get("at_ids") or [[0]], dtype=torch.long, device="cuda")
                at_lps = lp.gather(-1, at.clamp(min=0)).masked_fill(at < 0, float("-inf")) if row.get("at_ids") else None
                np.savez_compressed(f"{cfg['out_dir']}/ref_row{row['index']}.npz",
                                    top_ids=top.indices.int().cpu().numpy(), top_lps=top.values.float().cpu().numpy(),
                                    lse=torch.logsumexp(logits[0].double(), -1).cpu().numpy(),
                                    at_lps=None if at_lps is None else at_lps.float().cpu().numpy(),
                                    tokens=np.asarray(row["ids"], dtype=np.int32))
            done.append({"index": row["index"], "n": len(row["ids"]), "s": round(time.time() - t1, 1)})
            save(rows=done)
        save(done=True)
    except BaseException as error:  # noqa: BLE001
        import traceback

        save(error=f"{type(error).__name__}: {error}", traceback=traceback.format_exc())
        raise
    finally:
        os._exit(0)
