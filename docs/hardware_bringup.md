# Hardware bring-up: measured floors, arch-capability check, no guessed constants

Lane G3, design note (2026-12-02). Branch `lane-g3-hardware`.

## Problem

Today a run trusts datasheet peaks and a few guesses. The time-accounting floors divide bytes by datasheet HBM
bandwidth. Collectives use a hand-written NVLink table, and any GPU not in it gets 64 GB/s. The MoE floor assumes
experts are 90% of the weights. Missing config values default to hidden 4096 and 32 layers. Spend prices any unknown
GPU at the H200 rate. The engine refuses a model on any GPU except the one its preset names (gpt-oss: SM90 only;
gpt-oss-20b on B200 is refused). A run on new hardware either stops or reports gaps against the wrong numbers.

## 1. Bring-up phase: measure the GPUs, store the numbers as findings

- **The probe** is `infra/hwprobe.py`. It is plain torch with no Modal imports, so it runs on any CUDA or ROCm torch
  and on CPU for tests. It measures:
  - HBM bandwidth: the faster of a device copy (bytes read plus written) and a read-only sum, timed with events,
    best of N. A decode step mostly reads, and a floor must stay a lower bound.
  - Dense GEMM throughput for BF16, FP8 (`torch._scaled_mm`, CC ≥ 8.9) and FP4 (`_scaled_mm` with block scales,
    CC ≥ 10.0). A dtype the hardware lacks is recorded as `unsupported: arch`. One the torch build can't run is
    recorded as `unsupported: stack`. Neither becomes a number.
  - All-reduce and all-to-all bus bandwidth over NCCL/RCCL across every GPU of the deployment, using the nccl-tests
    bus-bandwidth convention.
  - Device facts: name, compute capability, SM count, memory, driver, torch and CUDA versions.
- **Running it:** `infra/launcher/hwprobe_app.py` runs the probe on Modal, in a slim image with the torch release the
  engine pins (`engine/resin/uv.lock`). A failed probe falls back to the labelled datasheet; the run goes on. The phase calls
  it through `infra.launcher.job hwprobe`, so the lease, budget watchdog and app-name billing work as for every other
  job. It takes about 5 minutes of GPU time.
- **The phase** is `hardware`, between `weights` and `reference`, so the CPU-only weights fetch still finishes on
  a GPU type with no backend. It first looks in the KB for a measured profile
  with the same GPU type and count. If one exists it reuses it and spends nothing. If not, it runs the probe and
  writes one KB `measurement` finding per quantity. Each finding is scoped `{hardware, arch}`, holds the numbers in
  `structured.hw`, and has two pieces of evidence: the artifact `runs/<id>/artifacts/hwprobe/hwprobe.json` and the
  ledger record. Dry runs record a labelled sample in their ledger, never in the KB. A GPU with no backend (AMD,
  NVL72) halts with `no_backend`, as today.
- **`arc/hwprofile.py`** resolves each quantity and records where it came from: `measured` (KB finding id and date),
  else `datasheet` (the planner catalog, labelled "datasheet peak, not measured"), else `unknown`. Time accounting
  takes this profile. Every floor's `basis` names its source, for example "4.21 TB/s measured (finding …)".

## 2. Arch-capability check in the engine, replacing `validate_gpu`'s fixed list

- `deploy/models.py` gets a per-family kernel table. For each op it lists the native kernel, the architecture
  families that kernel exists on (sm90, sm100, …), and an optional stand-in.
- `kernel_plan(spec, gpu)` returns `{arch, native, standins, missing}`.
- `validate_gpu` accepts:
  - the preset's GPU and its qualified alternates, as today;
  - any GPU whose architecture has, for every op, either a native kernel or a stand-in.

  It still refuses a GPU whose qualification is recorded as failed (inkling2-mini on Hopper). It refuses an op with
  neither kernel nor stand-in, and the refusal names the op. Families without a table keep today's rule.
- gpt-oss on SM100:
  - Runs FA4 attention natively. The pinned flash-attn-4 has SM100 kernels with sinks and a sliding window.
  - Runs the FlashInfer tinygemm router, QuACK norms and the Triton top-4 natively, because they all build for SM100.
  - Uses a labelled stand-in, `resin_models_cuda/gpt_oss/standin.py`, in place of FlashInfer's SM90-only
    mixed-input MXFP4 MoE. The stand-in keeps the MXFP4 bytes resident and dequantizes them to BF16 per expert. It
    runs dense over the local experts, so it is graph-safe. It is correct but slow: an estimated 20-30 ms per decode
    step for 20b on B200 (not measured).

  It compiles into its own per-architecture kernel-cache namespace (`jit_cache.kernel_cache_env`). The Resin job sets
  the arch from the container's own GPU (`infra/launcher/resin_app.py`).
- The registry (`resin_runner`) lists the stand-ins. The orchestrator records each one as an open lever in the
  kernels lane (for example "native MXFP4 MoE for this arch (on SM100: FlashInfer trtllm-gen
  trtllm_fp4_block_scale_moe)"). Time accounting measures how much each one costs.

## 3. Guessed constants removed, or derived and labelled

| Guess | Replacement |
|---|---|
| `accounting.NVLINK_GBS` and the 64 GB/s default | Measured all-reduce bus bandwidth. Fallback: the catalog's scale-up bandwidth, labelled. The fallback stays scale-up even across domains, because a hierarchical all-reduce sends only a 1/domain share over the NIC, so this keeps the floor a lower bound. If neither number exists, the collectives floor is 0 and labelled "floor 0 (a lower bound)". |
| MoE share 0.9 (`accounting`, `feasibility.active_bytes_per_token`) | Routed-expert bytes and active parameters from `arc.planner.model.from_config`, which reads config shapes and per-group precision. If the config is unreadable, the share is 1, a lower bound on time, and labelled as such. |
| hidden 4096, 32 layers | Read from the config. If missing, the collectives floor is unknown (0, labelled). |
| `spend.py` falling back to the H200 price | An unknown price is `unknown`. Leased time is then not estimated, and the rule says why. |
| `infra/h200/floors.py` HBM and BF16 constants | Taken from a probe result (`--probe hwprobe.json`). The datasheet value is the labelled fallback. Its estimated active-parameter count is labelled as an estimate. |

## Verification plan (needs the lead's word for GPU time; nothing has run on a GPU)

Run every command from `/home/gaurav/Work/Compilers/autoresearch-claude-g3`. The Modal app names are `arc-run-dev-*`
and `resin-bench`.

1. **Probe, 1×B200 (about 5 min, about $0.70).**
   `ARC_JOB_GPU=B200:1 /home/gaurav/anaconda3/bin/modal run infra/launcher/hwprobe_app.py --out runs/hwprobe-b200x1.json`

   Pass:
   - HBM is between 0.80 and 0.95 of 8 TB/s.
   - BF16 is between 0.6 and 0.9 of 2.25 PF.
   - FP8 is supported.
   - FP4 is supported, or it is a `stack` gap with the error recorded.
   - `collectives` is null.
2. **Probe, 8×H200 (about 5 min, about $3.30).** Use `ARC_JOB_GPU=H200:8` and `--out runs/hwprobe-h200x8.json`.

   Pass:
   - FP4 is `arch`-unsupported.
   - All-reduce bus bandwidth is between 0.6 and 0.9 of 450 GB/s.
   - All-to-all is reported.
3. **Stand-in unit tests on B200, on the engine's product image.**
   `/home/gaurav/anaconda3/bin/python -m infra.launcher.resin_gpu_tests --label g3-standin --gpu B200 models/cuda/tests/test_gpt_oss_standin_gpu.py models/cuda/tests/test_gpt_oss_standin.py`
4. **gpt-oss-20b on 1×B200, end to end through Resin's own bench.** The preset was refused on B200 before this lane.
   `cd engine/resin && uv run scripts/bench.py --model gpt-oss-20b --backend modal --gpu B200 --phases prefill,decode --output bench/gpt-oss-20b-b200.jsonl`

   Pass:
   - The model loads.
   - FA4 compiles for sm_100a, with sinks and paged KV.
   - The decode graphs capture.
   - The startup warning names `torch_mxfp4_bf16_standin`.
5. **A launcher run, 1×B200, gpt-oss-20b.** POST `/runs` with
   `{"model": "openai/gpt-oss-20b", "hardware": {"gpu": "B200", "count": 1}, "workload": {"conc": [1, 8]}}`.

   Pass:
   - The `hardware` phase stores six `hw/b200/...` findings.
   - The accounting rows' `basis` cites "measured (KB hw/b200/hbm_tbs ...)".
   - The MoE stand-in appears as an open kernels-lane lever.
   - The fidelity gate decides whether the engine is accepted; no qualification record exists for B200.
6. **The same run on 1×H200.** Pass: the accepted H200 numbers do not move (no stand-in, native path unchanged), and
   the floors now cite the measured H200 numbers.
