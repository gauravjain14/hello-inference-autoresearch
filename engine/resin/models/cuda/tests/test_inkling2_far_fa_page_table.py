"""FAR_FA's page table at the very start of mapped memory: FlashAttention-4 must not fault.

The far-check (2026-12-04) and the multi-engine repro crashed in their fourth engine with a Warp MMU Fault in
FlashAttentionForwardSm90 (cuda-gdb on the GPU core dump). FA4's SM90 forward reads `page_table[b, n_block_max - 1]`
before its first K load, also for a query tile that sees no key (causal, n_block_max <= 0): entries before request 0's
row, so before the table. That read lands on whatever precedes the table; it faults only when the table starts a mapped
region and the memory before it is unmapped, which allocation order decides (a CUDA-graph pool segment, a fourth engine
in one process). Here the table is put there on purpose: inside a reserved virtual range whose first granule is left
unmapped (CUDA's virtual memory API), so the read before it always faults.

Each case runs in its own process, since a fault leaves the CUDA context unusable:
- FA4 handed that table directly faults (shows the hazard this file guards; if FA4 stops reading before the table, this
  test fails and the guard in far_flash can go);
- far_flash, which hands FA4 the table behind a guard of page-0 entries, does not fault and gives the same bits as with
  an ordinary table.
"""

import json
import os
import subprocess
import sys
import textwrap

import pytest
import torch

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 9,
    reason="FAR_FA's far part is FlashAttention-4's SM90 kernel",
)

CHILD = textwrap.dedent(
    """
    import json, sys
    import torch
    from cuda.bindings import driver as cu
    from resin_models_cuda.inkling2 import attention_sm90 as A

    mode = sys.argv[1]
    torch.cuda.init()
    torch.zeros(1, device="cuda")

    def ok(result):
        err = result[0]
        assert err == cu.CUresult.CUDA_SUCCESS, err
        return result[1] if len(result) > 1 else None

    class Region:
        def __init__(self, ptr, shape):
            self.__cuda_array_interface__ = {"shape": shape, "typestr": "<i4", "data": (ptr, False), "version": 3,
                                             "strides": None}

    def table_after_a_hole(table):
        # [unmapped granule][mapped granules: the table at their first byte]
        prop = cu.CUmemAllocationProp()
        prop.type = cu.CUmemAllocationType.CU_MEM_ALLOCATION_TYPE_PINNED
        prop.location.type = cu.CUmemLocationType.CU_MEM_LOCATION_TYPE_DEVICE
        prop.location.id = torch.cuda.current_device()
        granule = ok(cu.cuMemGetAllocationGranularity(
            prop, cu.CUmemAllocationGranularity_flags.CU_MEM_ALLOC_GRANULARITY_MINIMUM))
        size = -(-table.numel() * 4 // granule) * granule
        base = int(ok(cu.cuMemAddressReserve(granule + size, granule, 0, 0)))
        handle = ok(cu.cuMemCreate(size, prop, 0))
        ok(cu.cuMemMap(base + granule, size, 0, handle, 0))
        access = cu.CUmemAccessDesc()
        access.location = prop.location
        access.flags = cu.CUmemAccess_flags.CU_MEM_ACCESS_FLAGS_PROT_READWRITE
        ok(cu.cuMemSetAccess(base + granule, size, [access], 1))
        placed = torch.as_tensor(Region(base + granule, tuple(table.shape)), device="cuda")
        placed.copy_(table)
        assert placed.data_ptr() == base + granule
        return placed

    # A first 8,192-token chunk at the model's shapes: rows below the extent see no far key, so FA4's first query
    # tiles have n_block_max <= 0.
    g = torch.Generator(device="cuda").manual_seed(7)
    heads, kv_heads, dim, page, context, extent = 24, 8, 128, 128, 8192, 1024
    pages = context // page
    storage = (torch.randn(pages + 3, 2, page, kv_heads, dim, generator=g, device="cuda")).to(torch.bfloat16)
    keys, values = storage.unbind(1)
    q = torch.randn(context, heads, dim, generator=g, device="cuda").to(torch.bfloat16)
    table = torch.randperm(pages + 3, generator=g, device="cuda")[:pages].int().view(1, pages)
    common = dict(seqused_k=torch.full((1,), context, dtype=torch.int32, device="cuda"),
                  cu_seqlens_q=torch.tensor([0, context], dtype=torch.int32, device="cuda"), max_query_len=context,
                  softmax_scale=0.1, extent=extent)
    want_out, want_lse = A.far_flash(q, keys, values, page_table=table, **common)
    torch.cuda.synchronize()
    placed = table_after_a_hole(table)
    torch.cuda.synchronize()
    if mode == "unguarded":
        A.guarded_page_table = lambda page_table, max_query_len: page_table  # FA4 gets the placed table itself
    out, lse = A.far_flash(q, keys, values, page_table=placed, **common)
    torch.cuda.synchronize()
    print("RESULT " + json.dumps({"mode": mode, "same_out": bool(torch.equal(out, want_out)),
                                  "same_lse": bool(torch.equal(lse, want_lse))}), flush=True)
    """
)


def _child(mode: str) -> tuple[int, str, dict | None]:
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(p for p in sys.path if p)}
    proc = subprocess.run([sys.executable, "-c", CHILD, mode], capture_output=True, text=True, timeout=900, env=env)
    text = proc.stdout + proc.stderr
    result = next((json.loads(line[7:]) for line in proc.stdout.splitlines() if line.startswith("RESULT ")), None)
    return proc.returncode, text, result


def test_fa4_reads_before_the_page_table():
    code, text, result = _child("unguarded")
    print("FAR_FA_PAGE_TABLE unguarded", json.dumps({"returncode": code, "result": result}), flush=True)
    assert code != 0 and result is None, (
        "FlashAttention-4 no longer reads before the page table: far_flash's guard can go\n" + text[-3000:]
    )
    assert "illegal memory access" in text or "CUDA_ERROR_ILLEGAL_ADDRESS" in text, text[-3000:]


def test_far_flash_guards_the_page_table():
    code, text, result = _child("guarded")
    print("FAR_FA_PAGE_TABLE guarded", json.dumps({"returncode": code, "result": result}), flush=True)
    assert code == 0 and result is not None, text[-3000:]
    assert result["same_out"] and result["same_lse"], result
