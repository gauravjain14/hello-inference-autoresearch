# Routed experts on H200: Inkling-2-Mini and DeepSeek-V4.1-Flash (2026-12-04)

The lead's ask (2026-12-04 about 02:00, from the owner's "more aggressive: fusion, megakernels, PDL"): the experts,
the largest block besides attention on both models. Roofline, what limits Humming at these shapes, the exact levers
ranked, the top one built behind a flag, tested and measured. Prediction first (this section is committed before the
GPU job runs).

## What runs now

**Inkling-2-Mini** (hidden 2,304, 128 experts, top 8, expert width 1,152; 24 layers visited 48 times per step; NVFP4
weights in 44 visits, MXFP8 in 4; model_config.json of run inkling-2-mini-h200x1-1203-120912). Ours and vLLM run the
same chain (`resin_models_cuda/inkling2/expert_humming.py`, written after vLLM's `models/inkling2/nvidia/moe.py`):
`moe_align_block_size`, Humming's indexed w13 GEMM (BF16 activations, BF16 out with gate and up interleaved), a
Triton capped SwiGLU times the route weight, Humming's w2 GEMM, a Triton FP32 combine.

vLLM's 8,192-token prompt step at 16k depth (`runs/profile-inkling2-mini-h200x1-1203/jobs/S-step-vllm-1.result.json`,
the 24,576-token request minus the 16,384-token one), per step:

| kernel | ms | calls | per call |
|---|---|---|---|
| Humming w13, NVFP4 (`Shape<0,2304,2304>, Shape<88,256,64>`, BF16 x E2M1) | 63.1 | 44 | 1,435 us |
| Humming w2, NVFP4 | 34.3 | 44 | 780 us |
| Humming w13 / w2, MXFP8 weights | 5.6 / 3.2 | 4 / 4 | 1,410 / 793 us |
| `_swiglu_kernel` | 17.1 | 48 | 355 us |
| `_combine_kernel` | 4.0 | 48 | 84 us |
| align and sort | 1.8 | 96 | |
| all experts | 129.1 of the step's 341.8 busy (38%) | | |

**DeepSeek-V4.1-Flash** (one EP4 rank: 96 of 384 experts, top 6; w13 [4,608, 5,120], w2 [5,120, 2,304]; lane KM's
note `docs/lane_km_moe_hopper.md` on branch lane-km-moe): Humming W4A8, MXFP4 weights widened to FP8 in registers, FP8
activations with one FP32 scale per 128, FP8 wgmma; the clamped SwiGLU and the FP8 cast of w2's input in Humming's
`process_input`; `moe_fused_mul_sum` combines. Lane KM measured (1x H200, deterministic tiles) 1,094 us per layer per
rank at about 3,800 node tokens (the c16 prompt-step mean; 2.9x its floor) and 1,832 us at 8,192 (4.2x).

## Roofline for this math

| | Inkling, 8,192 tokens, one step (48 visits) | DeepSeek, one rank, one layer, 4,096 node tokens |
|---|---|---|
| multiply-adds x 2 | 5.01e13 (65,536 routes x (2,304 x 2,304 + 1,152 x 2,304) x 2 x 48) | 4.35e11 (6,144 routes) |
| at BF16 dense peak (989 TFLOPS) | 50.6 ms | |
| at FP8 dense peak (1,979 TFLOPS) | 25.3 ms | 220 us |
| expert weights read once | 29.4 GB, 6.1 ms at 4.8 TB/s | 1.75 GB, 365 us |
| measured | 106.2 ms of GEMMs (vLLM): 47% of BF16 peak | 1,094 us at ~3,800 tokens (lane KM) |

Inkling at 8,192 tokens is compute-bound eight times over (512 routes per expert). DeepSeek's rank at 4,096 node tokens
is at the ridge (64 routes per expert): weights and FP8 math both about 0.2-0.4 ms.

**FP8 is not an exact lever for Inkling.** Its activations are BF16 (vLLM and ours; `FloatingPointType<16,8,7>` in the
template): an FP8 mainloop needs them cast to FP8, which drops bits. NVFP4's scales cannot be folded either: an E2M1
value times its E4M3 block scale can need five significant bits (1.5 x 1.125 = 1.6875, binary 1.1011) where E4M3
holds four, and a scale per 16 values of K cannot be applied after a k32 FP8 instruction. So for
Inkling it is a numerics change and goes through the score gate. DeepSeek already runs it: its activations are FP8 by
the model's design and MXFP4's power-of-two scale per 32 matches k32.

## What limits Humming at Inkling's shape (code; the microbench below measures it)

1. **The instruction shape.** On SM90 Humming swaps the operands (`humming/config/mma.py:500-531`): the dequantized
   weights sit in registers as wgmma's A (64 output features per instruction), the routes' BF16 rows come from shared
   memory as wgmma's B with N = 88 tokens (`Shape<88,256,64>`). The register budget sets 88: two m64n88 FP32
   accumulators per warpgroup (88 registers per thread) plus the dequantized fragments. Humming's own cost model counts
   32 cycles of overhead per register-operand wgmma (`mma.py:205`) against 44 cycles of tensor math for m64n88k16: at
   most 58% of peak if the overhead is not hidden, which is where it measures (47%).
2. **Not the FP4 unpacking.** MXFP8 weights at the same shape cost the same per call as NVFP4 (w13 1,410 against
   1,435 us; w2 793 against 780): the BF16 mainloop sets the time, not the dequantization width.
3. **Not the grouped scheduler.** About 6,900 tiles per GEMM (128 experts x ~6 M blocks x 9 N blocks), 52 waves: the
   tail is under 2%. PDL is **off** for Humming on SM90 (corrected 2026-12-04; this line said it was on, citing
   `humming/tune/base.py:414`). That line is `DeviceHeuristics.get_config`, which `Sm90Heuristics.get_config`
   (`tune/sm90.py:290`) overrides without a `use_pdl` key, so `TuningConfig.use_pdl` keeps its default False
   (evaluated for Inkling's w13 at 8 to 70,000 rows); our tuning table entries carry no `use_pdl` either. The kernel
   is compiled without `griddepcontrol` (none of the 233 cached sm_90 Humming cubins has ACQBULK, runs/pdl-sass-1204)
   and the launcher sets the PDL attribute from the same compiled `USE_PDL` (`csrc/launcher/launcher.cpp:244`): Humming
   launches are plainly stream-ordered. Section "PDL in the expert chains" below has the audit.
4. **The passes around it.** The SwiGLU pass moves 453 MB per visit (302 read, 151 written) in 355 us: 1.3 TB/s, a
   third of what the bus carries. Its program is one route's 256 columns, read as two strided BF16 loads, 327,680
   programs per call.

## The exact levers, ranked by gain per hour (Inkling at 8,192 tokens unless noted; hours planned, not measured)

Exact: the same products in FP32, each output's K order unchanged, checked bit for bit against the current kernel.

| # | lever | gain per step | DeepSeek | hours | state |
|---|---|---|---|---|---|
| 1 | paired activation pass: (gate, up) read as one 32-bit word, 8 routes per program (`RESIN_KF_INKLING_ACTIVATE=1`) | -9 to -12 ms (355 to 120-160 us per call) | its SwiGLU is inside Humming's FP8 cast; measured here for comparison | 1.5 | built |
| 2 | Humming's M block per shape (lane KM's sweep: bit-identical configs only) | measured below (larger token blocks) | lane KM's estimate: 2.9x to about 2x the floor at prompt steps | 3 | sweep built on lane-km-moe, never run |
| 3 | capped SwiGLU x route weight in w13's epilogue (rounded to BF16 first, so the same bits) | a further -5 to -7 ms (the pass that is left after #1, and half of w13's output write) | clamped SwiGLU + FP8 per 128 in w13's epilogue (one 128-column group per 256-wide tile) | 10 | Humming epilogue fork |
| 4 | shared-memory mainloop: a producer warpgroup dequantizes into shared memory, wgmma with 128-256 tokens per instruction | -25 to -35 ms (47% to 65-75% of BF16 peak) | the same for FP8 at 4,096-8,192 tokens | 30+ | design |
| 5 | combine in w2's epilogue | -3.5 ms | | 4 | atomics change the order: not the same bits; an ordered version needs a per-token gather |
| 6 | PDL around Humming: `use_pdl` in the tuning entries (Humming then waits at its first tile and triggers right after), `gdc_wait` + `launch_pdl` on the activation and combine passes | about -1 ms (not measured) | the same for process_input and the mul-sum pass | 2 | a pass launched with the attribute must wait: Humming triggers early |
| - | FP8 activations for Inkling | -40 to -50 ms | (already FP8) | | not exact: score gate |

#1 is built first: it is the only one under two hours, exact by construction, and it measures what a pass at the
bus's rate leaves for #3.

## Prediction for the microbench (written before it runs)

`kar/bench/moe_experts_job.py` runs `kar/bench/moe_experts_bench.py` on one H200 in the engine image, launch class.
Random weights in the checkpoint formats, uniform routing (real routing is more skewed: fewer experts busy at a time).

| number | predicted | wrong if |
|---|---|---|
| current activation, 65,536 routes (8,192 x top 8) | 250-380 us | under 200 |
| paired activation, same routes | 115-160 us | over 200 |
| paired activation: same bits, and the whole expert chain the same bits | yes, yes | either differs |
| Humming w13 / w2 at 8,192 tokens, NVFP4 | 1,300-1,500 / 700-850 us | outside |
| expert GEMMs, TFLOPS | 440-520 | |
| wgmma ceiling, BF16 register operand, 88 tokens per instruction | 50-62% of 989 | over 70% |
| wgmma ceiling, BF16, 256 tokens per instruction | 75-90% | under 65% |
| Humming w13 with 128 or 176 tokens per block, if it compiles | 5-15% faster, same bits | slower, or other bits |
| DeepSeek rank, 4,096 node tokens, w13 + w2 | 700-1,100 us | outside |

## Measured (1x H200, 2026-12-04 02:36, job ap via kar/bench/moe_experts_job.py, launch class)

Result: `runs/moe-experts-1204/bench-1204.json` in main's checkout (`runs/moe-experts/bench-1204.json` on this branch).
torch 2.15.0+cu132, Triton 3.9.0, humming-kernels 0.1.19. The 7 paired-activation GPU tests passed in the same container.

| number | predicted | measured | verdict |
|---|---|---|---|
| current activation, 65,536 routes | 250-380 us | 262.0 us (1.73 TB/s) | hit |
| paired activation, same routes | 115-160 us | 159.4 us (2.84 TB/s); MXFP8 layers 168.8 | hit, at the edge |
| paired activation: same bits; whole chain same bits | yes, yes | yes, yes (NVFP4 and MXFP8, 8,192 and 2,048 tokens) | hit |
| Humming w13 / w2, 8,192 tokens, NVFP4 | 1,300-1,500 / 700-850 us | 1,462 / 822 us | hit |
| expert GEMMs | 440-520 TFLOPS | 457 | hit |
| wgmma ceiling (tops_bench) | 50-62% / 75-90% | not measured: every shape raised NotImplementedError | miss (no number) |
| Humming w13 at 128 / 176 tokens per block | 5-15% faster, same bits | 128: -2.5%; 176: -14.1% (1,452 to 1,247 us, 479 to 558 TFLOPS); same bits | hit |
| Humming w2 at 128 / 176 | | 128: -7.3%; 176: -12.0% (807 to 710 us); same bits | |
| blocks of 192 and 256 tokens | | do not launch (cuFuncSetAttribute: invalid value) | |
| DeepSeek rank, 4,096 node tokens, w13 + w2 | 700-1,100 us | 612 + 330 = 942 us (474 / 440 TFLOPS FP8) | hit |
| DeepSeek rank, 8,192 node tokens | | 1,053 + 580 = 1,633 us | |
| FP32 reference, Inkling chain at 2,048 tokens | within one BF16 step | relative L2 5.0e-4, largest error 0.625 of 235 | hit |

What it says:
- **The instruction shape is the limit.** 176 tokens per block instead of Humming's 88 makes w13 14% faster with the
  same bits; 64 makes it 20% slower. 192 and 256 do not launch on this kernel's layout. Larger token tiles need the
  shared-memory mainloop (#4).
- **#1 is smaller than predicted.** Our pass was already 262 us, not vLLM's 355, so the paired pass saves 103 us per
  call: 4.9 ms per 8,192-token step, not 9-12. On the whole expert chain at 8,192 tokens the gain did not show
  (2,712 us without, 2,718 with; 2,048 tokens: 1,000 against 980). The validation job times the chain in rounds.
- **#2 is real at the step's own size.** At 8,192 tokens (65,536 routes, Humming's last tuning range, above 62,848
  routes) block 176 saves 205 + 97 us per NVFP4 visit, 13.3 ms per step over 44 visits, with the same bits.

### On the whole expert chain (validation, 1x H200, 2026-12-04 ~03:05)

`kar/bench/moe_experts_bench.py --validate` (result `runs/moe-experts-1204/validate-176.json` in main's checkout):
Inkling2Experts forward (align, w13, activation, w2, combine), the four arms in 6 rounds of 10 timed calls each, median
of the round medians; outputs compared bit for bit with the heuristic arm.

| tokens | heuristic | block 176 table | paired activation | both | same bits |
|---|---|---|---|---|---|
| 8,192 | 2,882 us | 2,526 (-12.4%) | 2,785 (-3.4%) | 2,438 (-15.4%) | all four |
| 2,048 | 1,009 | 1,010 (the table's range does not reach it) | 989 (-2.0%) | 988 | all four |

Per 8,192-token step: the table about -15.7 ms (44 NVFP4 visits; the 4 MXFP8 visits keep the heuristic), the paired
pass about -4.7 ms (48 visits), together about -20 ms. The earlier single-block timing of the chain (2,712 against
2,718) was clock drift between back-to-back blocks; the rounds remove it.

Both are on lane-v2-merge, default off: `RESIN_KF_INKLING_ACTIVATE=1` and
`ARC_MOE_TUNING_TABLE=inkling2_h200_humming-0.1.19.json` (the table ships in `resin_models_cuda/tuning/`). KB:
`inkling2/h200/humming-block-m-176-prefill`, `inkling2/h200/paired-route-activation`.

## PDL in the expert chains (audit 2026-12-04, the lead after the SASS scan in runs/pdl-sass-1204)

The race to look for: a kernel launched with the PDL attribute that does not wait (no ACQBULK) after a predecessor that
triggers early (PREEXIT before its last writes). Findings, from the source at lane-v2-comm and the scan:

- **Inkling on H200** (setting release-farfa-fsl-tier): SM90 runs only the Humming backend
  (`inkling2/expert_arithmetic.py:51`). Its chain is moe_align (`_align_small` or the larger path), Humming w13,
  `_activate_route_pairs`, Humming w2, `_combine_routes`. **No launch carries the attribute.** Humming is off (above),
  and the three Triton passes are launched without `launch_pdl` (`RESIN_INKLING_PDL` is not set, and these passes don't
  read it anyway).
- **DeepSeek on H200** (setting frozen-1203, `ARC_HOPPER_MOE=vllm`): the chain is `_router_chunk_logits`,
  `_router_select`, torch ops, `_count_local_routes`, `_plan_expert_blocks`, `_scatter_local_routes`,
  `_per_token_group_quant_fp8_ue8m0`, Humming w13, Humming process_input, Humming w2, `_moe_fused_mul_sum_kernel`, then
  the all-reduce. The shared expert's `_swiglu` runs on a second stream. **No launch carries the attribute with
  `RESIN_M_PDL` unset (default 0).**
  - With `RESIN_M_PDL=1` (the A/B's arm 1), the router kernels and `_swiglu` launch with it. Each waits before reading
    its predecessor's data; only weights and biases are loaded before the wait. Every other kernel in the chain stays
    plainly ordered.
  - `_router_select` and `_swiglu` do trigger early, but their dependents are plain launches or kernels that wait.
  - process_input also waits only when the compiled `use_pdl` is set. It never is on SM90: `should_use_pdl_for_input`
    is False below SM120.
- **Blackwell paths** (`cute_grouped_nvfp4.routed_swap_matmul` with `use_pdl=True`, `expert_native.cu` `Launch(..., pdl)`,
  `_combine_scaled` with `launch_pdl`): these do not run on H200. Statically, every launch waits:
  - `quantize_routed` and `swiglu_quantize_routed` wait, then trigger.
  - The matmul's non-TMA warps wait at once. Its TMA warp loads only weights and weight scales, and reads the routing
    schedule written two kernels earlier, before the wait. That is complete because its predecessor waited before
    triggering.
  - `_combine_scaled` waits, then triggers.

**No race in either model's expert chain.** On H200 the attribute is absent from the expert chains, not "harmless but
useless". arc/tests/test_engine_pdl_waits.py now fails if any engine kernel launched with PDL (Triton, CUDA or CuTe)
lacks a wait.

Outside the expert chains, also Blackwell-only: the FA4 bias kernel (`inkling2/fa4_bias_kernel.py:1233`) loads Q, K
and the page table before its wait, and split-KV CTAs with no bias block skip the wait. It is correct only if the
bias-producing predecessor waits before it triggers and Q, K and the page table were written earlier. To be checked on
a B200 before that path ships.

