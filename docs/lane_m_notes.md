# Lane M notes: structure of the decode step (sm90, DeepSeek-V4.1-Flash)

Lane M owns everything between and around lane K's four kernels (K1 sparse attention, K2 FP4 indexer, K3 block-32
FP8 GEMM, K4 MoE grouped GEMM): HC transitions, router, glue chains, overlap, PDL, host overhead, and the megakernel
prototype. Call signatures of K1-K4 stay as they are; interface changes are proposed here first.

## Measurement

* Dev loop: `python -m infra.h200.lane_m bench1 [--flags RESIN_M_...=1,...]` - truncated real checkpoint on 1x H200:
  layers 0-3 (dense SWA, Engram, C2 source, C2 consumer = the typical layer shape) + the three DSpark stages,
  DSpark K=3, batch 1, 2,565-token prompt. Reports: device time per graph replay, DSpark phase split (event nodes
  inside the graph), kernel timeline from CUPTI (count, busy, gaps), graph-node census, engine wall time per step,
  plus three greedy smoke prompts for parity between flag settings (`infra/h200/lane_m_compare.py`).
* Confirmation: `python -m infra.h200.lane_m bench4 [--rows ...]` - full model, 4x H200, ADP4/EP4, the same bench on
  every rank plus the teacher-forced parity pass against the vLLM oracle.
* Every run appends to the `lane_m` ledger stream (`runs/dsv41-h200/ledger/lane_m.jsonl`, canonical home).
* Gap note: CUPTI shows one 0.7-0.8 ms stall at the first profiled replay; it is absent from unprofiled replays
  (replay time = busy time), so `gap_us_lt100` excludes stalls over 100 us.

## Baseline (stage-1 stand-ins, commit f92324f, run 20261201-221913-b1)

Truncated model, batch 1, 1x H200: **7.25 ms per replay = draft 2.67 + verify 4.10 + commit/sampling 0.47 ms**.
1,070 kernels + 39 memcpy + 12 memset nodes; busy 7.26 ms; true inter-kernel gaps ~0.1-0.2 ms (median gap 0.1 us).
The cost is not idle gaps but ~1,000 tiny kernels: median kernel 1.47 us, 992 events under 5 us (1.76 ms).
Engine wall time per decode step 7.34 ms (host fully hidden on 1 GPU).

Device time by kernel family (all phases):

| Family | us | share | owner |
| --- | --- | --- | --- |
| TileLang reference block-32 `fp8_gemm` (47 calls) | 3,179 | 44% | lane K (K3) |
| FlashInfer W4A16 CUTLASS MoE + its helper kernels | ~1,200 | 17% | lane K (K4) |
| BF16 vocab heads (cuBLAS, FP32 out, 2 per step) | ~600 | 8% | lane M |
| HC, router, RoPE, index math, SwiGLU, act_quant, casts, sampling | ~2,200 | 30% | lane M (act_quant: K3) |

One verify layer (layer 3, ~130 kernels, ~1.0 ms on 1 GPU): Q-A+KV GEMM 69 us, Q-B 26 us, O-B 114 us, shared expert
W1/W3/W2 69 + 69 + 33 us, routed MoE ~230 us, sparse attention 19 us, O-A BF16 bmm 20 us; glue: HC ~74 us,
router ~50 us, RoPE chains ~40 us, attention index math ~20 us, MoE input prep ~13 us, SwiGLU ~8 us.

## For lane K (K3 is the single largest item)

* The TileLang `fp8_gemm` runs far below bandwidth at decode M: Q-A+KV (N=1,792, K=5,120, 9.2 MB) takes 69 us
  (133 GB/s), each shared-expert projection (N=2,304, 11.8 MB) 69 us, O-B 114 us, DSpark `main_proj` 210 us.
  Wide-N projections are fine (Q-B, 47 MB in 26 us = 1.8 TB/s). Low-N / long-K shapes need split-K or stream-K.
  On the full model this is ~6.7 GEMMs x ~70 us per layer x 40 layers, i.e. most of the 45 ms step.
* Lane M merges the shared expert's W1 and W3 into one N=4,608 projection (flag `RESIN_M_FUSED_SHARED`), same
  `fp8_block32_linear` call, concatenated weight/scale rows (bit-identical per output column). Please keep merged
  projections in mind for the K3 tile choice (N = 1,792, 4,608, 36,864).

## Changes (all behind flags in `resin_models_cuda/deepseek_v41/lane_m.py`, default off until confirmed)

| Flag | What | Numerics |
| --- | --- | --- |
| `RESIN_M_FUSED_HC` | shifted-HC transition: expand + FP32 prenorm mixes + Sinkhorn + collapse + RMSNorm in 2 Triton kernels (replaces ~13 launches per transition; the 4-stream residual is read once and written once) | FP32 prenorm instead of TF32: 1000x closer to an FP64 reference than the stage-1 chain (fresh: 3e-7 vs 3e-4) |
| `RESIN_M_FUSED_GATE` | router: split-K GEMV + sqrt-softplus + bias top-k + normalize + scale in 2 kernels (stage-1: ~13 launches and an FP32 copy of the 384x5120 weight every call) | top-k indices equal to torch and FP64 on every test row; weights within 1e-7 |
| `RESIN_M_SHARED_OVERLAP` | shared expert on a side stream in decode graphs (captured fork/join), concurrent with router + routed MoE + EP | bit-identical |
| `RESIN_M_FUSED_SHARED` | shared expert W1+W3 as one projection + fused SwiGLU | GEMM bit-identical; SwiGLU within 1 BF16 ulp |
| `RESIN_M_FUSED_MOE_PREP` | routed-MoE prologue (clone + block-32 fake quant + id remap) in 1 launch | bit-identical to `act_quant` |
| `RESIN_M_FUSED_ATTN_GLUE` | Q copy+RoPE, index build, gathers into one KV buffer (no cat), inverse RoPE | bit-identical |
| `RESIN_M_PDL` | lane M kernels launch with programmatic stream serialization; weights/indices load before `griddepcontrol.wait` | bit-identical |

## Fidelity gate (PLAN.md, KL k3 < 1e-5 vs vLLM): accumulation precision and per-op error of every lane M kernel

Op tests: `engine/resin/models/cuda/tests/test_lane_m_gpu.py` (1x H200). "vs current" = against the stage-1 sm90
path the kernel replaces; "vs FP64" = an FP64 implementation of the checkpoint's `inference/model.py` math.

| Kernel | Accumulation | vs current path (max / mean abs) | vs FP64 |
| --- | --- | --- | --- |
| HC transition (expand, prenorm mixes, Sinkhorn, collapse, RMSNorm) | FP32 throughout (prenorm dot and sum of squares in FP32 FMA, fixed split order; the stage-1 path uses a TF32 GEMM here) | pre/post/comb: 1e-3 / 1e-4 (that is the stage-1 TF32 error); value and residual: 1-ulp BF16 flips on <0.01% of elements (mean 3e-8) | pre/post/comb 3e-7 to 1.6e-6 from the same BF16 residual (stage-1: 2e-4 to 1e-3); residual within one BF16 rounding plus FP32 sum-of-terms error |
| Router (GEMV + sqrt-softplus + bias top-k + normalize) | FP32 IEEE FMA, fixed split-K order (no tensor cores, no TF32) | top-k ids identical on every test row (1-128 rows, 384/6 and 128/3); weights max 1.8e-7 | ids identical to FP64; weights within 1.3e-7 |
| MoE input prep (clone + block-32 fake quant + id remap) | n/a (bit-exact) | 0 / 0 | |
| RoPE copy, inverse RoPE | FP32, no FMA contraction (matches the torch chain's separate roundings) | 0 / 0 | |
| Sparse-attention index build | integer | 0 / 0 | |
| SwiGLU (shared expert) | FP32, accurate exp, no contraction | 0 / 0 on all test rows | |
| Merged shared W1|W3, merged DSpark commit KV | same TileLang block-32 GEMM per output column | expected 0 (smoke parity checks it) | |
| Shared-expert overlap, PDL | scheduling only | 0 / 0 | |

No lane M change adds a quantization step. The block-32 fake quantization before the routed MoE is the stage-1
stand-in's own step (the checkpoint feeds FP8 activations to the expert GEMM), reproduced bit-for-bit.

## Concurrency finding: shared-expert overlap vs the router

Measured (op test `gate_concurrency`, 1x H200, 4 rows): the shared expert's TileLang block-32 GEMMs alone 57 us,
router alone 27 us, both forked in one graph 112 us, i.e. worse than serial. In the model the router stretched from
27 to 133 us under overlap. The TileLang GEMM runs few long CTAs (18-40), and SM co-residency slows both sides. The
overlap still won overall in m1 (verify 4.10 -> 3.84 ms with HC + router fusion), but its value depends on K3: a
split-K/stream-K K3 that fills the GPU for a few us changes the trade-off. Lane M re-measures the overlap flag each
time K3 changes.

## Proposals for lane K (interfaces unchanged until agreed)

1. **PDL in K1-K4.** Launch with `cudaLaunchAttributeProgrammaticStreamSerialization` and call
   `griddepcontrol.wait` after the weight/TMA-descriptor prologue (and `griddepcontrol.launch_dependents` once the
   last read of predecessor data is issued). Stream capture turns the incoming edge into a programmatic edge; lane M
   kernels already do both, so the chain K3 -> HC -> K3 overlaps prologues in both directions.
2. **Prequantized inputs for K3 on sm90.** `PreparedLinear` already accepts `(fp8 values, UE8M0 scales)` pairs on
   sm100; on sm90 it rejects them. If K3 accepts the pair, lane M can emit the block-32 cast from the producer
   kernel (HC transition B for Q-A+KV and the shared expert, SwiGLU for W2, Q-norm for Q-B) and drop ~5 of the ~8
   `act_quant` launches per layer, bit-identically.

## Winner-pass items assigned to lane M (lead, 2026-12-01): ranking

`docs/time_accounting.md` (main tree) has floors but no measurements yet; this ranking uses the floors, the current
mesh and lane M's own traces, and is redone when lane A's timeline lands.

1. **Fused low-latency NVLink all-reduce + residual (HC expand) + norm** (winner pass L5). Under today's ADP4/EP4
   mesh the decode step has *no* all-reduce: its collectives are the FlashInfer NVLink MoE all-to-all pair per MoE
   layer (~86 per step) plus the token broadcasts. The item becomes the largest of the three as soon as lane K's
   expert-TP (TP-MoE, L7) layout lands: every MoE layer then ends in an FP32 all-reduce whose consumer is exactly
   lane M's HC transition kernel A (expand -> prenorm -> collapse -> RMSNorm). Plan: a one-shot push all-reduce on
   torch SymmetricMemory with lamport flags (no barrier, graph-replay-safe buffer rotation), fused into
   `_hc_transition_a_rows` as its prologue (each CTA reduces its BLOCK_D columns from the 4 peers' partials in FP32,
   fixed rank order, then runs the transition); NVLS `multimem.ld_reduce` as a variant if `cuMulticastCreate` works in
   the Modal container. Winner-pass estimate: ~1.2-1.6 ms per c1 step. First step: microbenchmark NCCL vs one-shot vs
   NVLS at 60 KB / 1 MB / 10 MB on 4x H200, and KL-check the reduction order.
2. **Host path** (L8): incremental tokenization/templating per session for 142k-token multi-turn prompts (cache ids
   per message-prefix hash in the proxy/front end, verify equality with full tokenization on all 393 AgentX
   sessions), overlap scheduling, full graphs with no eager fallback. Moves TTFT (0.45 s mean today, ~60-140 ms of it
   Python tokenization) and mid-c ITL. Lane M's 1x bench shows decode host work fully hidden at batch 1 (engine step
   6.56 ms vs replay 6.51 ms); the 4x driver votes are measured by lane A's timeline.
3. **MoE communication/compute two-batch overlap**: the winner pass argues against TBO in weight-bound decode (each
   micro-batch re-streams the experts); keep it for large prefill or mixed steps only, after 1 and 2.

## Results so far (truncated model, 1x H200, batch 1, DSpark K=3; ledger stream `lane_m`)

Same harness state for every row (three smoke prompts, then the 2,565-token bench request; random tokens, so natural
acceptance is ~0 and every step is one draft + one 4-row verify). "busy" = union of kernel time in a profiled replay.

| Run | Flags | replay ms | draft / verify / commit | busy ms | kernels | graph nodes |
| --- | --- | --- | --- | --- | --- | --- |
| 20261201-224034 (base) | none | 7.64 | 2.82 / 4.32 / 0.49 | 7.27 | 1,070 | 1,125 |
| 20261201-223234 (m1) | HC, router, shared overlap (no smoke; first-gen kernels) | 6.79 | 2.46 / 3.84 / 0.49 | 6.60 | 827 | 878 |
| 20261201-225821 (m2b) | all fusions, first-gen router/HC kernels, PDL off | 6.51 | 2.40 / 3.76 / 0.34 | 6.36 | 465 | 489 |
| 20261201-230144 (m3b) | all fusions, GEMV router/HC, PDL on | **5.29** | **1.85 / 3.08 / 0.35** | **5.15** | 465 | 489 |
| 20261201-234035 (m2c) | same as m3b, PDL off | 5.28 | 1.86 / 3.06 / 0.35 | 5.11 | 465 | 489 |
| 20261201-231710 (exact) | bit-exact group only (overlap, merged shared + SwiGLU, MoE prep, attention glue, merged DSpark KV, PDL) | 5.78 | 2.05 / 3.38 / 0.34 | 5.62 | 708 | 736 |

Parity on the truncated model (three greedy smoke prompts, 24 tokens each, prompt logprobs): the bit-exact group is
identical to baseline (every id equal, every logprob delta exactly 0.0). m2c and m3b are identical to each other (PDL
changes nothing; the fused kernels are deterministic across containers). With the HC and router fusions on, greedy
tokens diverge from baseline after 1-7 tokens on these random-token prompts, as stage 1 saw for any FP-level change
(this model's top-6-of-384 routing amplifies 1e-6 differences; vLLM vs vLLM differs by 0.18-0.37 mean |dlogprob|);
the HC change moves the mixes 1000x closer to the FP64 reference, and the end-to-end KL vs vLLM is lane A's gate.
PDL: no measurable effect while only lane M's kernels participate (their predecessors never trigger early, and true
inter-kernel gaps are ~0.2 ms per step); it needs K1-K4/TileLang participation.

Per call in m3b: router 5.1 + 3.3 us (stage-1 ~50 us; first-gen fused 133 us under shared-expert overlap), HC
transition 5.7 + 5.7 us (stage-1 ~37 us), MoE prep 3 us (~13), RoPE 1.8 us per call (~20 per chain).
Remaining time by owner in m3b: K3 `fp8_gemm` 2.63 ms (51% of busy), K4 CUTLASS MoE 1.32 ms + helpers ~0.2 ms,
vocab heads 0.67 ms, everything lane M owns ~0.6 ms.

## Open levers (lane M), with status

* Arithmetic (within the KL gate): fold the HC RMSNorm weight and rstd into one multiply (done implicitly); exp2-based
  Sinkhorn/softmax and sigmoid (error ~1e-7 relative, below the BF16 residual rounding; measure KL); router keeps exact
  softplus/sqrt (discrete top-6 agreement matters more than 1 us). Rotary tables are precomputed (`cos_sin`).
* Dequant-then-quant pairs: the routed-MoE fake quant feeding a W4A16 kernel that dequantizes FP4 to BF16 (K4);
  `act_quant` after producers (proposal 2 above).
* DSpark Markov loop: 3 x (embed + 129,280x256 head GEMM + full-vocab add + single-CTA argmax, 27 us) per step ->
  one fused head-GEMV + add + split argmax kernel per stage (~105 us per step on the 1x bench). Draft-only; no
  effect on target logprobs.
* Host / runtime: hidden at batch 1 on 1 GPU (engine step 5.35 ms vs replay 5.29 ms). The 4x driver votes and
  scheduler time are measured in bench4 and lane A's timeline; rewrite the step driver if they show on the path.
* Persistent megakernel decode: after K3/K4 land (today 70% of busy time is inside K3/K4 library kernels).

## Hand-off state (2026-12-02 ~01:00 PST)

Defaults on this branch: `RESIN_M_FUSED_HC`, `RESIN_M_FUSED_GATE`, `RESIN_M_SHARED_OVERLAP`, `RESIN_M_FUSED_SHARED`,
`RESIN_M_FUSED_MOE_PREP`, `RESIN_M_FUSED_ATTN_GLUE`, `RESIN_M_MERGED_MTP_KV` = 1; `RESIN_M_PDL`,
`RESIN_M_FUSED_MARKOV` = 0. Setting any of them to 0 restores the stage-1 path for that piece. Prefill is touched
only by the bit-identical MoE prep and merged shared W1|W3 (prompt logprobs equal to baseline in the smoke).

Not yet run: the 4x H200 confirmation. Lane A's AgentX sweep held the 4-GPU window for over an hour, so it is left to
the integration gate. Commands (lane M's own harness, which adds per-phase step times and the parity pass):

    python -m infra.h200.lane_m bench4 --rows all --note "lane M defaults + parity"
    python -m infra.h200.lane_m bench4 --flags RESIN_M_FUSED_HC=0,RESIN_M_FUSED_GATE=0,RESIN_M_SHARED_OVERLAP=0,RESIN_M_FUSED_SHARED=0,RESIN_M_FUSED_MOE_PREP=0,RESIN_M_FUSED_ATTN_GLUE=0,RESIN_M_MERGED_MTP_KV=0 --note baseline

Untested on 4x: the shared-expert side stream next to the FlashInfer NVLink all-to-all, and the MoE prep on
dispatched rows. If either fails, turn off `RESIN_M_SHARED_OVERLAP` / `RESIN_M_FUSED_MOE_PREP` and report.

Merge with `main` (checked with `git merge-tree`): one conflict, in `infra/h200/arc_v41_harness.py::make_runner`;
keep both sides: `swa_replay_tokens=cfg.swa_replay_tokens, profile_graph_phases=cfg.profile_phases or
bool(cfg.timeline)`.
