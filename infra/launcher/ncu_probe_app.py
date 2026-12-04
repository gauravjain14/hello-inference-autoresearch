"""Modal app arc-ncu-probe: can ncu measure one kernel's bytes and FLOPs in a process that holds most of the GPU's memory,
as an engine does? (Profile phase, 2026-12-03: inside the engine, ncu's kernel replay failed to save the memory for
replay with the engine holding 85% of 141 GB.)

    python -m infra.launcher.ncu_probe_app metrics        # CPU: the metric names this ncu knows for H100/H200 (gh100)
    python -m infra.launcher.ncu_probe_app probe          # 1x H200: the cases in CASES, each one ncu run

Each case runs one small program under ncu: it holds `hold_gb` of GPU memory (allocated and written), then runs a
known kernel (a BF16 matmul, a copy) a few times; ncu measures the chosen launch. Saved per case: ncu's exit code, its
output and log, the passes it took, and the metrics it read. The known kernels' bytes and FLOPs are computed, so the
measured values can be checked.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys

import modal

from infra.launcher import resin_app as R

app = modal.App("arc-ncu-probe")

# Bytes and FLOPs, without the multi-pass sections. Checked against `metrics` output before the GPU run.
SINGLE = ["gpu__time_duration.sum", "dram__bytes_read.sum", "dram__bytes_write.sum",
          "sm__ops_path_tensor_src_bf16_dst_fp32.sum", "sm__ops_path_tensor_src_fp8.sum",
          "smsp__sass_thread_inst_executed_op_ffma_pred_on.sum"]
# (name, GB held, ncu arguments). "sections" is what D-ncu-2 asked inside the engine.
SECTIONS = ["--section", "SpeedOfLight", "--section", "MemoryWorkloadAnalysis"]
CASES = [("small-sections", 8, SECTIONS), ("big-sections", 120, SECTIONS),
         ("big-single", 120, ["--metrics", ",".join(SINGLE)]),
         ("big-sections-nosave", 120, SECTIONS + ["--replay-mode", "application", "--app-replay-match", "grid"])]
# Run 2 (2026-12-03): which metric sets take one pass, so nothing is backed up for replay
CASES_2 = [("small-sections", 8, SECTIONS), ("big-sections", 120, SECTIONS), ("big-single", 120, ["--metrics", ",".join(SINGLE)]),
           ("big-dram", 120, ["--metrics", "gpu__time_duration.sum,dram__bytes_read.sum,dram__bytes_write.sum"]),
           ("big-tensor", 120, ["--metrics", "sm__ops_path_tensor_src_bf16_dst_fp32.sum,sm__ops_path_tensor_src_fp8.sum,"
                                             "smsp__sass_thread_inst_executed_op_ffma_pred_on.sum"])]

PROGRAM = r'''
import sys, torch
hold_gb = float(sys.argv[1])
held = torch.empty(int(hold_gb * 2**30), dtype=torch.uint8, device="cuda"); held.fill_(1)  # written, so resident
a = torch.randn(4096, 8192, device="cuda", dtype=torch.bfloat16); b = torch.randn(8192, 8192, device="cuda", dtype=torch.bfloat16)
x = torch.randn(256 * 2**20, device="cuda", dtype=torch.float32)  # 1 GiB
for _ in range(3):
    c = a @ b            # 2 * 4096 * 8192 * 8192 FLOPs; reads 64 + 128 MiB, writes 64 MiB
    y = x.clone()        # reads and writes 1 GiB
torch.cuda.synchronize()
print("free_gb", torch.cuda.mem_get_info()[0] / 1e9, "held_gb", hold_gb, flush=True)
'''


# Run 3: the matmul and the copy only (run 2's filter also caught the fill of the held memory)
KNOWN = "regex:nvjet|gemm|xmma|cutlass|direct_copy"
DRAM = ["--metrics", "gpu__time_duration.sum,dram__bytes_read.sum,dram__bytes_write.sum"]
TENSOR = ["--metrics", "sm__ops_path_tensor_src_bf16_dst_fp32.sum,sm__ops_path_tensor_src_fp8.sum,"
                       "smsp__sass_thread_inst_executed_op_ffma_pred_on.sum"]
CASES_3 = [("known-dram", 8, DRAM), ("known-tensor", 8, TENSOR),
           ("big-dram-tensor-inst", 120, ["--metrics", "gpu__time_duration.sum,dram__bytes_read.sum,dram__bytes_write.sum,"
                                                       "sm__inst_executed_pipe_tensor_op_gmma.sum,"
                                                       "sm__inst_executed_pipe_tensor_op_hmma.sum"])]
CASES_LOWMEM = [("big-tensor-host64", 120, TENSOR)]
CASES_PEER = [("peer-tensor", 4, TENSOR), ("peer-dram", 4, DRAM)]

# Two processes, one GPU each, map each other's memory the way the engine's MoE all-to-all does (resin
# backend/cuda/shared_workspace.py: FlashInfer SymmDeviceMemory, no multicast), then copy 1 GiB three times.
PEER = r"""
import os, sys, torch, torch.distributed as dist, torch.multiprocessing as mp

def main(rank, world, gb):
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT="29533")
    torch.cuda.set_device(rank)
    dist.init_process_group("gloo", rank=rank, world_size=world)
    from flashinfer.comm.mnnvl import SymmDeviceMemory, TorchDistBackend
    mem = SymmDeviceMemory(int(gb * 2**30), world, rank, rank, comm_backend_for_handle_transfer=TorchDistBackend(group=dist.group.WORLD),
                           enable_multicast=False, allocate_signal_pads=False)
    x = torch.randn(256 * 2**20, device="cuda", dtype=torch.float32)
    for _ in range(3):
        y = x.clone()
    torch.cuda.synchronize()
    dist.barrier()
    print("rank", rank, "peer memory mapped at", hex(int(mem.uc_base_ptr)), "size", mem.allocation_size, flush=True)
    dist.barrier()
    dist.destroy_process_group()

if __name__ == "__main__":
    mp.spawn(main, args=(2, float(sys.argv[1])), nprocs=2)
"""


def _sh(cmd, timeout=900):
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    return p.returncode, (p.stdout + p.stderr)


@app.function(image=R.image, cpu=2, memory=4096, timeout=600)
def metrics() -> dict:
    rc, out = _sh(["ncu", "--query-metrics", "--chip", "gh100"], 300)
    want = ("dram__bytes", "gpu__time_duration", "sm__ops_path_tensor", "sm__inst_executed_pipe_tensor",
            "smsp__sass_thread_inst_executed_op_ffma", "smsp__sass_thread_inst_executed_op_fadd",
            "smsp__sass_thread_inst_executed_op_fmul", "nvlrx__bytes", "nvltx__bytes", "lts__t_bytes")
    lines = [ln for ln in out.splitlines() if ln.split() and ln.split()[0].startswith(want)]
    return {"rc": rc, "lines": lines, "single_known": {m: any(ln.split()[0] == m.rsplit(".", 1)[0] for ln in lines)
                                                       for m in SINGLE}}


def _cases(cases, program: str, kernels: str, devices: list[str]) -> list[dict]:
    open("/tmp/prog.py", "w").write(program)
    out = []
    for name, hold, extra in cases:
        log = f"/tmp/ncu_{name}.log"
        for f in os.listdir("/tmp"):
            if f.startswith("nsight-compute-"):
                os.remove(os.path.join("/tmp", f))
        cmd = ["ncu", "--clock-control", "none", "--target-processes", "all", *devices, "--kernel-name-base", "demangled",
               "--kernel-name", kernels,
               "--launch-skip", "2", "--launch-count", "2", "--csv", "--page", "raw", "--print-units", "base",
               "--log-file", log, *extra, sys.executable, "/tmp/prog.py", str(hold)]
        try:
            rc, text = _sh(cmd, 600)
        except subprocess.TimeoutExpired:
            rc, text = "timeout after 600 s", ""
        ncu_logs = {f: open(os.path.join("/tmp", f), errors="replace").read()[-6000:] for f in os.listdir("/tmp")
                    if f.startswith("nsight-compute-")}
        # whole outputs (run 1 kept only the last 6,000 characters and lost the CSV's header)
        out.append({"case": name, "hold_gb": hold, "args": extra, "kernels": kernels, "rc": rc, "stdout": text,
                    "log": open(log, errors="replace").read() if os.path.exists(log) else None, "ncu_logs": ncu_logs})
    return out


@app.function(image=R.image, gpu="H200", cpu=8, memory=(262144, 786432), timeout=1500)
def probe(cases: list | None = None, kernels: str = "regex:gemm|cutlass|nvjet|copy|elementwise") -> list[dict]:
    return _cases(cases or CASES, PROGRAM, kernels, [])


@app.function(image=R.image, gpu="H200", cpu=8, memory=(16384, 65536), timeout=1500)
def probe_lowmem(cases: list | None = None) -> list[dict]:
    """The host-memory suspect: the same 120 GB on the GPU, the container's memory capped at 64 GB."""
    return _cases(cases or CASES_LOWMEM, PROGRAM, KNOWN, [])


@app.function(image=R.image, gpu="H200:2", cpu=16, memory=(262144, 786432), timeout=1500)
def probe_peer(cases: list | None = None) -> list[dict]:
    """The peer-memory suspect: GPU 0's process has GPU 1's memory mapped, as in the engine; ncu on GPU 0 only."""
    return _cases(cases or CASES_PEER, PEER, "regex:direct_copy", ["--devices", "0"])


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "metrics"
    with modal.enable_output(), app.run():
        if what == "metrics":
            res = metrics.remote()
        elif what == "probe3a":  # run 3, 1 GPU: the known kernels, then the host-memory cap
            res = probe.remote(CASES_3, KNOWN) + probe_lowmem.remote()
        elif what == "probe3b":  # run 3, 2 GPUs: peer-mapped memory
            res = probe_peer.remote()
        else:
            res = probe.remote(CASES_2 if what == "probe2" else None)
    print(json.dumps(res, indent=1))
