# v2 on DeepSeek-V4.1-Flash, 4x H200: the app's kernel loop on a real engine

Written 2026-12-03 (about 14:30 PST) by the v2 agent, before any GPU job of this stage. Worktree `autoresearch-claude-v2`,
branch `lane-v2`, from main at 66ffa96. `docs/researcher_spec.md` wins over this file.

The stage: "everything is known. Now begin the optimizations. Generally individual kernels are optimized first ... absolute
zero waste on the gpu." The app does the work: its kernel loop (`arc/kernel_loop.py`) picks the kernels, writes the tasks,
runs kar, checks, gates and merges. I only make the loop able to run here; every such fix is an intervention in the run's
ledger (stream `control`, kind `operator_intervention`, fields who, at, commit, what, why).

Setting: `frozen-1203` (gate passed), `infra/launcher/deepseek_v41.json`, layout CP4 x EP4, chunk 4,096, 5 draft tokens,
`ARC_HOPPER_FP8_GEMM=native`, `ARC_HOPPER_MOE=vllm`, `ARC_HOPPER_INDEXER=vllm`.

## 1. What is known (the inputs to v2)

### v1: where one decode step goes (measured)

Profile phase job B-1, scenario D1: 1 user, 512-token prompt, chunk 4,096, overlap on. File
`autoresearch-claude-profile/runs/profile-dsv41-h200x4-1203/profile/B-1/D1.json` (branch `lane-profile-phase` at 989d03d,
not merged). Step 14.37 ms (median of 40); GPU busy 13.84 ms; gaps between kernels 0.55 ms; 1,822 kernels per step on each
GPU; the 4 GPUs agree within 1%.

| group (GPU 0) | ms per step | calls per step | hottest GPU kernels (per call) | engine op |
|---|---|---|---|---|
| dense block-32 FP8 projections | 5.24 | 262 | `_block32_gemm_kernel` 260 x 19.5 us; `_block32_streamk_kernel` 2 x 72.8 us | `sm90/k3_fp8_gemm.py` `Fp8Block32Gemm.__call__` (linear.py:145, hopper.py:595) |
| MoE experts (Humming) | 2.34 | 86 | `humming<...4608,5120...>` 43 x 34.9 us (w13); `humming<...5120,2304...>` 43 x 15.5 us (w2) | `vllm_moe.py` (ARC_HOPPER_MOE=vllm) |
| sparse attention | 1.77 | 81 | `_k1_main` 43 x 38.0 us; `_k1_combine` 38 x 3.7 us | `sm90/k1_sparse_mla.py` (K1) |
| all-reduce (NCCL) | 1.31 | 45 | `AllReduce_Sum_f32_RING_LL` 43 x 39.6 us (fixture; 24.5 us median in-graph in v0.5's check) | `experts.py` replicated_experts, cp_moe_reduce |
| hyper-connections | 1.28 | 172 | `_hc_transition_a_rows` 86 x 9.2 us; `_hc_transition_b` 86 x 5.8 us | `lane_m.py` |
| MoE routing and bookkeeping | 1.16 | 344 | `_router_chunk_logits` 7.4 us, `_router_select` 4.8 us, `_moe_fused_mul_sum_kernel` 3.9 us, ... (43 each) | `router.py`, `vllm_moe.py`, `humming_moe.py` |
| other matmuls (cuBLAS) | 0.78 | 35 | `nvjet_sm90_tss_128x8...` 7 x 98.7 us (vocabulary heads) | lm head, Markov heads |
| small glue | 0.71 | 516 | fills, compares, where, casts, `_swiglu` | many |
| long-history search (indexer) | 0.31 | 77 | `_mask_candidates_kernel`, top-k, `sm90_fp8_paged_mqa_logits` | `vllm_indexer.py` |
| sampling, norms + KV writes, copies, other, Engram | 0.66 | | | |

The per-kernel names and per-call times are from the profile branch's own D1 rank-0 recording,
`arc/tests/fixtures/profile/deepseek_v41_d1_rank0.json.gz` (79 steps, another capture of the same scenario: its group
totals are within 0.2 ms of B-1 except NCCL, 1.71 vs 1.31 ms). B-1's own per-rank recordings are on the results volume
(`/results/profile/profile-dsv41-h200x4-1203/B-1/prof_0_rank{0..3}.json.gz`), not in the checkout.

One label in v1 is wrong: the group "dense multiplies (TileLang block32)" is not TileLang. frozen-1203 sets
`ARC_HOPPER_FP8_GEMM=native`, and `_block32_gemm_kernel` is the Triton kernel at `sm90/k3_fp8_gemm.py:194` (lane K3's
work). The numbers are right; the name misleads anyone looking for a TileLang kernel to replace.

### v0.5: the bound (calculated)

`runs/deepseek-v4-1-flash-h200x4-1203-124154/artifacts/parallelism.json`, row `h200x4/CP4 x EP4`, `decode_short/1`: each
GPU reads 15.91 GB per step, so 3.649 ms at the measured 4.36 TB/s read rate; messages 1.716 ms (measured probe times);
projected 5.365 ms. v1's ranking against it: memory groups 10.40 ms measured vs 3.649 limit (6.75 lost), groups with no
limit 4.31 ms lost, network 1.42 vs 0.028 (1.40 lost).

### Per-op floors I worked out (calculated, from the checkpoint's shapes; the tracer's shapes replace them)

Dense projections, FP8 weights, one byte per value, read once per step on every GPU (CP4 copies them):

| projection (N x K) | MB | floor at 4.36 TB/s, us | lane K3's isolated M=6 time, us (measured, 1x H200, L2 flushed) |
|---|---|---|---|
| Q-A + KV 1792 x 5120 | 9.18 | 2.1 | 13.3 |
| Q-B 32768 x 1280 | 41.9 | 9.6 | 25.0 |
| O-A 8 x 1024 x 4096 | 33.6 | 7.7 | 23.4 |
| O-B 5120 x 8192 | 41.9 | 9.6 | 31.7 |
| shared w13 4608 x 5120 | 23.6 | 5.4 | 21.5 |
| shared w2 5120 x 2304 | 11.8 | 2.7 | 15.4 |
| per layer | 162.0 | 37.2 | 130.3 |

Source of the measured column: `autoresearch-claude-lane-k3c/docs/handoff/lane-k3.md` (raw `kar/results/k3_engine_r6.json`).
In the engine each layer's six calls take about 8.5, 19.5, 19.5, 23, 32 and 14 us (fixture above; which call is which
projection is not known until the tracer names them). Over 40 layers, 8 index layers (Q-B grows by 4096 x 1280) and the
two Engram wkv projections (25,600 x 6,144, 157 MB each: these are the 2 stream-K calls), the dense floor is about 1.57 ms
per step; the 3 draft layers are not counted. Measured 5.24 ms. About 3.6 ms of the step is above this floor: the largest
single gap in the step.

## 2. How the app's kernel loop chooses and runs a task (as the code is on main)

Off by default (`spec.kernel_loop.enabled`, `arc/kernel_spec.py`). The orchestrator's loop phase calls `KernelLoop.turn()`
once per round (`arc/orchestrator.py:2825`), and a run does not end while `more()` is true (`orchestrator.py:3028`).

1. **Profile** (`kernel_loop.py:298`). Takes the orchestrator's latest engine measurement (`baseline()`: the engine
   phase's result, or the last integration) when it is of the integration head; else measures again (`remeasure`, an
   engine job). `build_profile` (`:101`) reads `res.step.regimes[].kernels` (the engine job's torch-profiler table per
   regime), `res.trace.sites` (the tracer: shapes, calls, recorded calls) and `res.kernels_bound`. Without a trace each
   GPU kernel name is a site of its own, which can be ranked but not tasked.
2. **Floors** (`kernel_tasks.py:66`). Per traced shape: bytes / the probed DRAM rate (L2 at the L2 rate), or flops / the
   pipe's probed peak, plus one launch. Rates come from a 1-GPU probe box (`arc/kernel_probe.py`); a spec-sheet floor may
   rank but never close a gap.
3. **Rank** (`:401`). Seconds lost per served hour = weight of the regime x 3,600 x (measured - floor) / step wall.
   Only families gemm, moe, attention, sampling, collective and fused regions get kernel tasks; elementwise and other go
   to `kernel_structural.propose` as levers. Gaps end only with numbers (`closing_numbers`, `:51`).
4. **Site map** (`:557`). If no hot site has traced shapes, a `ksites` agent writes `arc_kernels/sites.json` (which engine
   function launches which GPU kernel), committed into the integration branch; the next turn measures with the tracer on.
5. **Choose** (`kernel_groups.choose`, `decider.kernel_order`): up to `max_open` (2) sites, one op, a fusion, a megakernel
   or a split, by value x odds.
6. **Task** (`write_task`, `:694`; `kernel_tasks.write`). A kar task folder generated by the stack: shapes and weights from
   the trace, inputs (the engine's own recorded calls when under 16 MB, else random in the traced ranges), tolerance by
   the output dtype (BF16: atol 2e-3, rtol 1/64), floors per shape from the probe, rules (FP32 accumulation wherever the
   reference does). `reference.py` is written by a `ktask` agent and accepted only if it reproduces the engine's recorded
   outputs in a 1-GPU box (`check_reference`, `kernel_check.py --golden`). Baseline: the best kernel merged so far, else
   the reference.
7. **kar** (`make`, `:913`): a request on the kar stream; the orchestrator starts kar's driver through
   `arc/kar_spool/launch.py orchestrate --data-only` in its sandbox, with `agents_per_task` (3) Claude agents and
   `kar_minutes` (60); kar's GPU work comes back as 1-GPU job requests.
8. **Gate** (`gate`, `:944`): `kernel_check.py` in a 1-GPU box (scored and nearby shapes, new data in the same buffers,
   7 planted faults that must all be rejected); then the kernel wired behind its slot (`arc_kernels/<site>/kernel.py` +
   `slot.json`, bound by `infra/launcher/kernel_slots.py` before the engine is built), and the orchestrator's gate: an
   engine job on that commit (fidelity, GSM8K, review), judged by `kernel_loop.judge` (`:1022`): the site's own time
   before and after at fixed regime weights, at least 2% and twice the A/A noise of untouched sites; the new kernel must
   be in `kernels_bound`.
9. **Merge** (`:1064`) through `integrate`; measure again; roll back if the engine got worse.

## 3. What v2 on DeepSeek needs that the loop does not have

Each item: what stops the loop on this engine, and the fix. Every fix is an intervention, recorded in the run's ledger.

| # | what stops it | where | the fix |
|---|---|---|---|
| 1 | **The phases before the loop.** A full run reaches `loop` only after `calibration` (vLLM on the fixed benchmark: 8 loads x 3,600 s, one fresh server each) and `engine` (the same 8 loads on Resin), then `winner` (lane agents). That is about 16 h of 4 GPUs (about $320) before the first kernel task, and the lanes would change the engine beside the loop. | `arc/spec.py:60` PHASES, `orchestrator.py:3565` | A run stage `v2` (like lane-v0's `stage: "v0"`, branch `lane-v0`, not merged; same field, one more value): phases feasibility, weights, reference, engine, loop, report. Its engine phase is a diagnostic job: start, fidelity, GSM8K 1,319, the step profile, no benchmark load. Lanes and the decider off; only the kernel loop changes the engine. The fixed benchmark runs as its own job at the end of the stage, never per gate (a kernel gate is a kernel test, not a benchmark). |
| 2 | **The v1 records are not what the loop reads.** It reads the engine job's own step table; the v1 ranking (groups against the v0.5 bound) and its per-kernel recordings are files of the profile phase. | `kernel_loop.py:298`, `:101` | `spec.kernel_loop.profile_from`: the profile phase's record folder (D1-D4 json, per-rank recordings, the v0.5 file it was limited against). The loop's first profile is built from it: regimes from the D scenarios (D1 = `decode b1`, D2 = `decode b1 @100k`, D3/D4 = `decode b32`...), per-kernel us per step from the rank-0 recording, weights from the v1 ranking. The sum of the per-site floors is checked against v0.5's 15.91 GB per step (a disagreement over 10% is written down, not hidden). |
| 3 | **"Is this profile of this engine" compares whole-repository trees.** The v1 profile ran on `lane-profile-phase`, whose tree differs from main's in `arc/` and `infra/` only; the loop would call it stale and re-measure. | `kernel_loop.py:305`, `tree` `:315` | Compare what the engine runs: the `engine/` subtree, `arc_kernels/`, `arc_engine.json`, and the named setting's line. |
| 4 | **Ops that are methods of objects holding weights.** The hot dense op is `Fp8Block32Gemm.__call__(self, x)`; its weights and scales are attributes of `self`, not arguments. The tracer records only tensor arguments; the binder replaces an attribute with a function of the same arguments; the reference brief allows only plain tensor functions. Without this the largest gap cannot be tasked. (`docs/kernel_loop.md` lists it as "only designed".) | `infra/launcher/kernel_trace.py:133`, `kernel_slots.py:58`, `arc/briefs/ktask.md` | A site may name `"self": ["weight", "scale"]`: the tracer records those attributes as inputs after the arguments, the binder calls `kernel_fn(*args, *self_tensors)`, the task's inputs and reference take them in that order. Weights are recorded once per call form (they do not change between calls). |
| 5 | **Recordings cap.** Recorded calls over 64 MB are skipped and over 16 MB do not travel with the task. Q-B and O-B weights are 42 MB each, Engram wkv 157 MB. | `kernel_trace.py:27`, `kernel_tasks.py:156` | Keep the 64 MB cap for golden checks; raise the travel cap to 64 MB for weight-carrying sites, or carry the weights once per call form instead of per recorded call. Measured in the first tracer run. |
| 6 | **Four ranks.** The hook runs in every rank's process; every rank's tracer writes the same `trace/golden_*.npz` names, and only rank 0's step table exists. | `kernel_slots.py:90`, `resin_worker.py:415` | Trace and record on the lead rank only; the other ranks bind kernels and count calls (the binder must run everywhere, the tracer need not). |
| 7 | **The gate's engine job runs the workload's loads.** For this run's workload (the fixed benchmark) that is 8 x 3,600 s per gate. | `orchestrator.py:1417` `engine_job` | In stage v2 the gate's engine job runs start, fidelity, GSM8K and the step profile, with no load (`conc: []`). Its decision is the site's time in the step profile, the decode step on the same scenario, and GSM8K. |
| 8 | **The step scenario.** The engine job's decode regime uses the first GSM8K prompt (about 100-200 tokens); v1's D1 is a 512-token prompt. | `resin_worker.py:620` | The step profile takes the prompt length from the stage (512 for D1), so before and after are the same scenario as v1. |
| 9 | **The quality rule.** The gate compares with the run's reference phase result. GSM8K must stay within 0.5 points below vLLM's 1,275 of 1,319 (so at least 1,269 right; 1,268.4 is the line), one run. No DeepSeek reference has ever run through the app's reference job (no run has a `reference` phase_done for this model). | `orchestrator.py:986` | Run the app's reference job once (vLLM v0.33.0, 4x H200, oracle + GSM8K 1,319). If it reproduces 1,275 within its noise, the gate uses it; if it cannot run, that is the first fix. |
| 10 | **kar through the orchestrator has never run for real.** No real run's ledger has a `kar_verdict`; lane K ran kar by hand. | `orchestrator.py:2671` `run_kar`, `arc/kar_spool/` | Found out on the first task; each fix recorded. |
| 11 | **The kernel loop has never run on a GPU at all** (`docs/kernel_loop.md`, "What still needs a GPU"). The probe, check box, tracer and binder are untested on hardware. | | The cheapest proof first: `infra/launcher/kernel_smoke.py` on 1x H200 (about 3 min). |

## 4. Kernels that already exist for these ops (starting points; the spec says to use them)

| op | in frozen-1203 now | other existing kernels and earlier work |
|---|---|---|
| dense block-32 FP8 projections | K3 Triton `Fp8Block32Gemm` (swap-AB, fused activation cast, split-K / stream-K, PDL hooks) | TileLang `fp8_gemm` (the checkpoint's, `ARC_HOPPER_FP8_GEMM=tilelang`); sgl-project DeepGEMM block-32 fork (`native_sgl`, isolated build); lane K3's warp-specialized WGMMA kernel for 33-1,024 rows (`lane-k3-ws`, not merged); kar task `kar/tasks/K3_fp8_gemm` with its stand-in; `kar/bench/k3_launch_cost.py` (written, never run) |
| MoE experts (FP4) | Humming through `vllm_moe.py` | kar task `kar/tasks/K4_moe`; lanes `lane-km-moe`, `lane-i-moe-sm90`, `lane-i-moe-humming-dsv41` |
| sparse attention | K1 Triton `_k1_main` / `_k1_combine` | kar task `kar/tasks/K1_sparse_mla` (K1-r5 queued, never run) |
| indexer | vLLM v0.33.0's Hopper indexer (`ARC_HOPPER_INDEXER=vllm`) | kar task `kar/tasks/K2_indexer` (K2-r2: 2.0% of SOL); `lane-ki-indexer` |
| hyper-connections | lane M's `_hc_transition_a_rows` / `_b` | `lane-kf-fusion` |
| MoE routing | `router.py`, `humming_moe.py` bookkeeping | `lane-m-router` |
| all-reduce | NCCL ring LL, FP32, 122,880 bytes, 43 per step | none in the engine (no one-shot or NVLink-buffer all-reduce) |
| vocabulary heads | cuBLAS BF16 | lane K3 handoff item 2: FP8 draft head through K3 (248 us vs 314-321 us, measured) |

## 5. My prediction for the first task (written before the run)

**Which:** the dense block-32 FP8 projections, site `Fp8Block32Gemm.__call__`, approach `kernel` (one op), baseline the
K3 Triton kernel now in the engine. Reason: the largest lost time against its floor (about 3.6 ms of 14.37 ms per step,
calculated above; the loop's rank uses seconds lost per hour, which orders the same way with one regime). The loop's second
open task (`max_open` 2): sparse attention (`_k1_main`), about 1.6 ms above a floor of a few launches at 512 tokens.

**Expected:** the dense group on GPU 0 from 5.24 ms to about 2.9 ms per step (2.3 ms saved; band 1.5 to 3.2 ms), and the
decode step on D1 from 14.37 ms to about 12.1 to 12.9 ms. Tri Dao's version of this kernel at M = 6: weight streaming at
the HBM rate (TMA bulk loads, 4-6 stages, a producer warp, every SM busy through split-K), FP8 WGMMA with swap-AB and
per-32 promotion, the activation cast in the prologue, and PDL with the next projection's weights prefetched into L2
before `griddepcontrol.wait`, so the per-launch ramp is hidden. Lianmin Zheng's version of the system: 260 projection
launches per step, each with its own ramp, is the next question after the kernel (chain or fuse projections per layer),
and the 43 NCCL all-reduces (1.31 ms) want a one-shot NVLink all-reduce (about 0.3 ms at the probe's rates; not measured).

**This prediction is wrong if any of these holds:**
1. the tracer's shapes give a byte floor for this site above 2.5 ms per step (my shape table is wrong);
2. ncu on `_block32_gemm_kernel` (the profiler agent's D-ncu run) shows at least 75% of 4.36 TB/s DRAM read on the 42 MB
   projections: then the loss is the per-launch ramp, and the right first task is a fused or chained form, not a faster
   single call;
3. kar's best candidate, measured in the engine on D1, saves under 0.5 ms per step.

## 6. Order of work and GPU plan (estimates, not measurements; $4.99 per H200-hour)

GPU jobs only through `arc.gpu_lease`; no 4-GPU job while another agent's 4-GPU job is waiting.

| # | what | GPUs, time, cost |
|---|---|---|
| 0 | CPU: fixes 1-8, a dry run of the v2 DeepSeek spec through the orchestrator with the mock engine, focused tests | none |
| 1 | `kernel_smoke` (probe + check box with a right and a wrong BF16 kernel) | 1, 5 min, $0.5 |
| 2 | the run: feasibility, weights (cached), reference (vLLM, GSM8K 1,319) | 4, about 1 h, $20 |
| 3 | engine phase: diagnostic job (fidelity, GSM8K, step profile on D1) | 4, about 40 min, $13 |
| 4 | loop: probe; site map agent; engine job with the tracer | 1 + 4, about 45 min, $15 |
| 5 | first task: reference check box, kar (60 min, 3 agents, 1-GPU jobs), check box, gate, merge and re-measure | 1 + 4 + 4, about 3 h, $40-60 |
| 6 | the fixed benchmark on the merged engine (its own job; never shown next to a kernel test) | 4, 8 loads x 1 h, $160+ (lead's call) |

What I report for each kernel the loop tries: before (measured), after (measured), the floor, kept or undone, the decode
step before and after on D1, and GSM8K (one run). Anything not measured says so.

## 7. Stage v0 first, in the same run (the lead, 2026-12-03 about 14:35)

The owner's stage order: v0's metrics are measured before v2 starts. The run measures them in its engine phase, after the
reference phase (so the reference runs once), then the kernel loop starts (spec field `v0_loads`, `docs/v2_deepseek_spec.json`).
What runs: the product's engine job on the run's standard AgentX workload (the fixed benchmark's harness, trace and 3,600 s,
the harness's official warm-up), 16 users, a fresh server, frozen-1203 with speculative decoding off (draft_tokens 0) and
prefix caching on (the lead's decision on main 66ffa96: with it off the harness's warm-up could not finish), no GSM8K in
that job (the kernel-test job right after it runs GSM8K 1,319 with real drafts). Labelled "v0 metrics" in the `benchmark`
stream and never shown next to the fixed benchmark.

### Prediction (written 2026-12-03 about 14:40, before the run; low confidence)

Basis, all measured on frozen-1203, 4x H200: one decode step with 1 user takes 14.37 ms with 5 drafts (v1, B-1 D1); with 32
users 59.1 ms (D3); with 16 users and real drafts 42.4 ms (proof B); a 4,096-token prompt chunk 150 ms (proof B). AgentX
at 16 users in short mode with drafts forced to 3.51 accepted tokens per step: 14,626 tokens/s per GPU, p90 interactivity
46.2 tokens/s per user, p90 TTFT 2.13 s, 506 requests in 1,200 s (hand launcher, not this job). Without drafts each step
decodes 16 rows instead of 96, so I expect a step of about 18 to 30 ms (the weights dominate at this size), one token per
user per step, and prompt chunks between decode turns (decode turns 4:1).

| number | prediction |
|---|---|
| total tokens/s per GPU | 6,000 to 18,000 |
| output tokens/s per GPU | 100 to 400 |
| TTFT p50 / p90 | 0.5 to 3 s / 2 to 12 s |
| ITL p50 / p90 | 18 to 35 ms / 35 to 150 ms |
| interactivity p50 | 25 to 50 tokens/s per user |
| prefix cache hit rate | 80 to 97% |
| acceptance length | none (speculative decoding off) |
| requests finished in the hour | 600 to 2,000 |
| requests failed | at most 2% |

Wrong if the engine reports drafts on or prefix caching off, if the start fails, or if any number falls outside its range.

### Calculated prediction (the lead's request, written 2026-12-03 about 15:00, before the engine phase)

A closed loop of 16 users: each user thinks for T, then sends one request that takes L = TTFT + (OSL - 1) x ITL. Without
drafts each decode step gives every decoding request one token, so ITL is the step time at the number of requests decoding
(n_d), stretched by the share of time the GPUs spend on prompt chunks (f_p).

    C   = T + L                                   one user's cycle
    n_d = 16 x (OSL - 1) x ITL / C                requests decoding (Little's law)
    ITL = step(n_d) / (1 - f_p)                   step(r) = 14.37 + (r - 6) x (59.13 - 14.37) / (192 - 6) ms
    f_p = (16 / C) x (U / 4,096) x 0.150 s        prompt-chunk time per second, U = uncached prompt tokens per request
    requests per hour = 16 x 3,600 / C
    output tokens/s per GPU = requests per hour x OSL / 3,600 / 4
    total tokens/s per GPU  = requests per hour x (ISL + OSL) / 3,600 / 4

| input | value | measured or assumed |
|---|---|---|
| ISL, OSL (means per request) | 151,935, 975.9 | measured: vLLM's official c16 records (`data/calib/20261201-214625-agentx-c16/profile_export.jsonl`, 2,516 profiled requests); assumed the same for us (the harness replays the trace's lengths, stop tokens ignored) |
| T, think time per cycle | 17.22 s | measured: vLLM's cycle 16 x 3,603 s / 2,516 = 22.91 s minus its mean request time 5.69 s (the same file); assumed engine-independent (the trace's think times) |
| step(r) at r rows | 14.37 ms at 6 rows, 59.13 ms at 192 rows | measured: v1 B-1 D1 and D3 (1 and 32 users, 5 drafts, overlap on); assumed linear in rows, and the draft model's share NOT removed (so this step is high for v0, which runs no drafter) |
| prompt chunk | 150 ms per 4,096 tokens | measured: proof B (4,096 tokens, short context, 150.5 ms); assumed the same at 150 k context (long-context chunks are slower, so f_p is low) |
| uncached share of the prompt | 4.8% (U = 7,293) | assumed: vLLM's measured 95.2% hit rate in its short-mode c16 run; ours not measured |
| TTFT | 0.3 s | calculated: U / 4,096 x 150 ms + one step; queueing not modelled |
| check | the formula on vLLM's own inputs (C = 22.91 s) gives 2,516 requests and 26,717 total tok/s/GPU; measured 26,696 | measured |

Solved by iteration (ITL 14 ms, 16.9, 16.9 ms): L = 16.8 s, C = 34.0 s, n_d = 7.8, step = 14.8 ms, f_p = 0.126.

| number | calculated |
|---|---|
| ITL p50 | 14.8 ms (step(n_d); most tokens wait on no prompt chunk) |
| ITL mean | 16.9 ms |
| requests in the hour | 1,690 |
| output tokens/s per GPU | 115 |
| total tokens/s per GPU | 18,000 |
| requests in flight | 7.9 (vLLM: 3.97) |
| TTFT p50 | 0.3 s (a floor: queueing and long-context chunk cost are not in it) |

Which way each assumption pushes: the no-drafter step is lower than the interpolated one (ITL lower, more requests, more
tokens/s); long-context chunks are slower than 150 ms (TTFT and ITL mean higher); a lower prefix hit rate than vLLM's
raises f_p and TTFT. After the run each line is marked hit or miss, with the measured value.

## 8. The run and what the app needed (state at 2026-12-03 15:45, read from the run's ledger)

Run `deepseek-v4-1-flash-h200x4-1203-143750` (ARC_HOME = this worktree; launcher on :8471; GPU lease file and operator
cap shared with main; its KB a snapshot copy of main's). Started through the launcher's `/v1/runs` from
`docs/v2_deepseek_spec.json`. It replaced `…-143048`, stopped before its first GPU job when v0 was added to the stage.

What ran so far, measured:

| step | where | result |
|---|---|---|
| kernel smoke (probe + check box) | 1x H200, `runs/kernel-smoke-v2-1/smoke.json` | probe DRAM 4,356.7 GB/s, launch 0.92 us; right kernel passed, wrong rejected, 7 of 7 planted faults rejected |
| the loop's probe inside the run | 1x H200, kloop `probe` | DRAM 4,365.9 GB/s, launch 0.9195 us |
| v1 ranking (P0) | kloop `profile` P0, source v1 | accepted as the same engine; first: `_block32_gemm_kernel` 325.6 s/h, `_k1_main` 278.8, humming w13 277.3, NCCL all-reduce 233.0 |
| site map (agent `ktask-sites-1`, 6 min, before any 4-GPU job) | kloop `site_map` | 6 ops + 3 regions, 98% of the lost time; `Fp8Block32Gemm.__call__` with self `weight, scale` |
| reference job | waiting for 4 GPUs at lane priority | not run yet |

Interventions recorded in the run's control stream: 18 (who, at, commit, what, why), plus `operator_note` corrections
of typed times. Grouped:

1. Stage and spec: stage v2 (1), a named engine setting (2), v0 metrics first (7), the replacement run (8), job caps and
   no-load costing (6).
2. The v1 records and the loop: profile_from and engine identity (3).
3. The tracer and binder on a multi-GPU, CUDA-graph engine: method sites with self tensors (4), lead-only tracing (5),
   recorded calls from real replayed calls only (9), FP8 as raw bytes (11), sampled tensor descriptions (14), large
   weights by content on the arc-kstore volume (15), prepared weight layouts and recorded-only scoring (16).
4. Jobs: benchmarks without profiler or tracer (10), the reference served with DeepSeek's own recipe arguments (17), the
   step profile's requests lasting through the profiled window (18).
5. Orchestrator restarts to load code (10, 12, 13, 16), all while the reference job waited for its lease, and the fix
   for the restart that blocked (13): a job stopped in its lease wait is recorded as never started.

Checked on CPU or a cheap GPU job instead of during the run: the reference image's tokenizer has DeepSeek's chat template
(transformers 5.20.2, a CPU Modal job); kar's driver path (`infra/launcher/kar_smoke.py`): the driver starts in its
sandbox with `--data-only`, sends its GPU work through the run's spool, and the orchestrator runs it on H200 boxes with
signed verdicts (result below when it ends).

### Checks of the kar path and the first task's form (2026-12-03, before the run's GPU jobs)

| check | result |
|---|---|
| kar smoke 2 (`infra/launcher/kar_smoke.py --cmd init`, 15:35-15:50) | kar's driver started in its sandbox with `--data-only`; 5 GPU jobs went through the run's spool and ran on H200 boxes with signed ok verdicts; kar's init accepted the reference ("reference accept ok"); then its 15 minutes ran out: each box job started about 110 s after the last (the 1-GPU scratch run waits for each box's end to be confirmed before the next) |
| kar smoke 3 | the scratch orchestrator crashed reading the shared GPU lease log while the disk was full (a cut line); fixed for every reader (main 7e4a07f) |
| CPU rehearsal of a dense block-32 FP8 site (scratchpad `densesim/sim.py`) | tracer on an object op with self `weight, scale`: the FP8 weight recorded by content (store), the scale inline; the loop's code wrote the task (`own` 2, entry `arc_entry`); the loop's check with a plain-torch reference: right on 3 shapes, 3 recorded engine calls reproduced, 7 of 7 planted faults rejected |
| the reference image's tokenizer (a Modal CPU job) | DeepSeek-V4.1's chat template present (transformers 5.20.2), so the reference's GSM8K prompts build |

## 9. Prompt reading in the loop's ranking (the lead's ask; code committed before the engine phase)

Why: AgentX prompts are about 130k tokens, so prompt reading sets TTFT and stalls every reply; our cold prompt reading was
measured 7.0x slower than vLLM's on 17 AgentX prompts (main's `docs/time_accounting.md`, row 1). The first ranking (P0,
stage v1's records) had decode windows only (D1, D3), so no prompt-reading kernel could be picked.

What the app now does (stage v2 only; nothing changes for other stages):

| piece | where | what |
|---|---|---|
| P scenarios in the kernel-test job | `infra/launcher/resin_worker.py` `read_history`, `prefill_at_depth`; spec `kernel_loop.step_prefill_depths` (default [122,880]) | after the decode windows: one 4,096-token chunk at shallow depth (the existing prefill window) and one at 122,880 tokens of history: the history is read once outside the window, then three chunks are read against it (compile, timed, profiled). Real text (the GSM8K prompts one after another), not one prompt repeated, so MoE routing is as text routes. The engine's own `cached_tokens` says whether only the chunk was computed; a window that computed more is an error, not a number. Kernel tables keep 40 rows in both prompt windows. |
| tracer windows | `kernel_slots.hook`, `kernel_trace.Tracer.result` | the chunk at depth is a regime of its own (`prefill 4096 tok @122k`), with its own call counts and shapes |
| traffic weights | `Orchestrator.v2_traffic`, `KernelLoop.share_from` | before the first round: prompt reading's share of the GPUs' time at the v0 point = (input tok/s per GPU x GPUs x (1 - prefix-cache hit rate)) x mean(chunk time per token over the two depths); the share is split between the two prompt regimes by their measured times. Assumed and recorded with the inputs: uncached tokens spread evenly over depth 0 to 122,880 and a chunk's time linear in depth. No v0 point or no hit rate: the loop's default weights, with why. |
| kernels no site names | `build_profile`, `KernelLoop.unmapped`, `map_sites` | with a trace, a GPU kernel that no site of the map counts is ranked as a site of its own (family from its name, "unknown" when the name says nothing; elementwise left to the fusion levers), not tasked. When one of them loses at least as much as the round's last pick would, the loop asks a site-map agent about the kernels no accepted map was asked about, adds its entries to the engine's map (keeping the old ones), and measures again with the tracer before choosing. |
| compute-bound floors | `kernel_tasks.gemm_flops`, `site_floor` | a matrix multiply's traced shapes count 2 x M x N x K on the FP8 pipe (FP8 weights) or BF16, so a 4,096-row projection's floor is its math, not its bytes; decode floors stay the weights' bytes |

Expected path in this run (estimates): reference (1x 4-GPU job) -> engine phase: v0 metrics at 16 users, then the
kernel-test job with D1, D3, the shallow chunk and the chunk at 122,880 -> loop: traffic split recorded, P1 from the engine
job; if prompt kernels outside the 9-op map rank high, a site-map agent and one more kernel-test job before round 1.

### Prediction for the prompt windows (written before the engine phase's kernel-test job; low confidence)

Basis: a 4,096-token chunk at short context took 150.5 ms on frozen-1203 (proof B, measured). The sparse attention reads a
fixed top-k of rows per query, so its cost grows little with depth; the indexer scores every compressed row of history,
so it grows linearly (8 index layers; calculated about 2 TFLOP per layer at 122,880 tokens with 4x compression, split over
4 GPUs by CP4: a few ms per chunk). The v0 point is not measured yet; the calculated one (section 7): 18,000 total and
115 output tokens/s per GPU, and an assumed 95.2% hit rate (vLLM's).

| number | prediction |
|---|---|
| shallow chunk (4,096 tokens, real text) | 140 to 220 ms |
| chunk at 122,880 tokens of history | 160 to 400 ms |
| tokens computed in the timed request | 4,096 (the prefix cache holds the history) |
| prompt reading's share of the GPUs' time at the v0 point | 8 to 30% |
| largest prompt-window kernels | the dense FP8 projections at 4,096 rows and the MoE experts, then sparse attention and the indexer |

Wrong if: the chunk at depth takes over 400 ms (something re-reads the history every chunk: the K1 prefill re-gather in
`docs/time_accounting.md` row 1), the timed request computes more than 4,096 tokens, or an attention or indexer kernel is
the largest one in the shallow chunk.

## 10. The app's DeepSeek reference against the quality basis: why GSM8K reads 0.9591, not 0.9666

Run `deepseek-v4-1-flash-h200x4-1203-143750`'s reference job (vLLM 0.33.0, 4x H200, phase_done at 19:30:38) scored GSM8K
0.9591 (about 1,265 of 1,319; 29 answers stopped by length). The quality basis of frozen-1203 is vLLM's 1,275 of 1,319
(0.9666; `runs/bench-1203/dsv41-vllm-1203-042004.json`, graded in `runs/bench-1203/graded-dsv41-1203-051659.json`,
main repo). Read from the two runs' records on the CPU (the reference's `artifacts/reference/gsm8k.json`: per-question
correctness and the last 600 characters of each answer; the basis's graded rows: per-question correctness, finish reason
and answer tokens):

| | app reference (run 143750) | quality basis (bench, frozen-1203 gate) |
|---|---|---|
| prompts | zero-shot, the question plus "Give your final answer as a number after '####'" (`infra/launcher/gsm8k.py`), 103 tokens on average | lm-eval's 1,319 five-shot chat prompts (`infra/bench/render.py` `gsm8k_lmeval`) |
| chat template | the checkpoint's, its default: the model reasons first (1,291 of 1,319 answers end their reasoning with `</think>`) | the engine's own rendering, no reasoning (the server's default); answers 90 tokens at the median, 243 at p99 |
| sampling | greedy (temperature 0) | greedy (temperature 0) |
| answer-length limit | 2,048 tokens (`REFERENCE_DEFAULTS`) | 16,384 tokens (`LIMITS["dsv41"]["gsm8k"]`) |
| stopped by length | 29 (24 never reached their '####' line) | 1 |
| right | 1,265 (0.9591) | 1,275 (0.9666) |

Where they differ: 28 questions right only in the basis, 18 right only in the app's reference. 17 of the 28 are answers the
app's reference cut off before its '####' line (ids 87, 182, 255, 301, 425, 494, 552, 611, 924, 953, 1035, 1052, 1074,
1094, 1119, 1176, 1303). So the 2,048-token limit alone accounts for more than the 10-question gap; the other 11 against
18 come from the two setups' different prompts and reasoning mode (not one more cause found in the records). Calculated,
not measured: had those 17 been answered right, the app's reference would read about 1,282.

Fix (lane-v2-merge, after this run's reference): the reference job asks for the model's own answer-length limit
(`infra/launcher/gsm8k.py` `MODEL_MAX_TOKENS`, the quality benchmark's limits: DeepSeek-V4.1-Flash 16,384, Inkling-2-Mini
8,192; `Fidelity.gsm8k_max_tokens` overrides it), and the limit is part of the reference's reuse key, so a reference answered
under another limit is never reused as if it were the same measurement. Candidates read the limit from the reference's
`gsm8k.json`, so both sides keep the same limit. This run's reference keeps 2,048, and its kernel gates compare Resin with
it on the same prompts and limit. The lead's rule (2026-12-03): until a reference at the model's own limit exists, every
DeepSeek quality gate compares against the stricter of the two (0.9666).

## 11. Stage v0's metrics in run 143750, against the predictions of section 7

Measured: job `v0-c16` (2026-12-03 19:30:56 to 20:51:11, 80.2 min), official AgentX at 16 users for 3,600 s, frozen-1203
with speculative decoding off and prefix caching on, 4x H200; ledger `benchmark` `v0_point`.

| number | measured | predicted range | calculated | verdict |
|---|---|---|---|---|
| total tokens/s per GPU | 13,014.6 | 6,000 to 18,000 | 18,000 | range hit; calculation 28% high |
| output tokens/s per GPU | 101.7 | 100 to 400 | 115 | range hit (at its edge); calculation 13% high |
| TTFT p50 / p90 | 0.485 / 1.542 s | 0.5-3 / 2-12 s | 0.3 s (a floor) | both below their ranges: miss |
| ITL p50 / p90 | 20.6 / 32.1 ms | 18-35 / 35-150 ms | 14.8 ms (p50) | p50 hit, p90 below its range: miss; calculation 28% low |
| interactivity p50 / p90 | 48.59 / 31.18 tokens/s per user | p50 25 to 50 | | hit |
| requests finished / failed | 1,421 / 0 | 600 to 2,000 / at most 2% | 1,690 | hit; calculation 19% high |
| prefix-cache hit rate | 93.4% | 80 to 97% | 95.2% (assumed) | hit |

What the misses say: the calculated model's step at 6-8 users was too fast (its D1/D3 interpolation, with drafts, does not
hold without them: ITL p50 20.6 ms measured against 14.8 calculated), so fewer requests finished; and the TTFT ranges
were too pessimistic for a 93% prefix hit rate.

## 12. Ours against vLLM at 16 users on the fixed benchmark, from the records both loads left (no GPU)

The lead's ask (2026-12-04 about 01:25): what the sched lane did for Inkling, for DeepSeek, so run 143750's ranking can
use it. One load each; no GPU run for this section.

**Files.** Ours: frozen-1203, fixed benchmark at 16 users, 2026-12-03 17:26:52 to 18:52:47 (main's
`runs/fixedbench-deepseek-v4-1-flash-h200x4-1203/ledger/benchmark.jsonl`, `load_done` resin 16), files in
`autoresearch-claude-fbrun/runs/fixedbench-deepseek-v4-1-flash-h200x4-1203/artifacts/resin-fixed-resin-frozen-1203-c16/c16/aiperf_artifacts/`
(`server_metrics_export.csv`, `profile_export.jsonl`). vLLM v0.33.0@sha256:d825baf9: its official 16-user load of
2026-12-01, `data/calib/20261201-214625-agentx-c16/` in main's checkout. That folder held only the request records;
its `server_metrics_export.csv`, `server.log` and `meta.json` were on the results volume all along
(`vllm_ref/20261201-214625-agentx-c16/`) and are copied next to them now. Its serve arguments (`server.log` line 10) are
the fixed benchmark's (`jobs/fixed-vllm-c16/params.json`, `ref_serve_args`); the 2026-12-03 fixed load of vLLM lost its
files (No space left on device, `jobs/fixed-vllm-c16/job.log`) and its summary line read 26,702 tok/s per GPU against
this load's 26,696. Every number below comes from `docs/v2_deepseek_c16_accounting.py` (output:
`runs/fixedbench-deepseek-v4-1-flash-h200x4-1203/analysis/accounting_c16_terms_1204.json` in main's checkout) or, for the
client-side split, the lead's `analysis/time_accounting_c16_ours_frozen1203_vs_vllm.json` (`arc/time_accounting.py`).

### The terms, per hour of benchmark

| term | ours | vLLM | field (ours; vLLM) |
|---|---|---|---|
| requests finished | 2,071 | 2,516 | `resin:num_requests`; `vllm:request_success` |
| prompt tokens | 262,611,882 | 382,268,739 | `resin:prompt_tokens`; `vllm:prompt_tokens` |
| prefix hit rate | 0.9374 | 0.9739 | `resin:cached_tokens{device}` / prompt; `vllm:prompt_tokens_cached` / prompt |
| content hit rate (aiperf, an upper bound) | 0.9705 | 0.9762 | `theoretical_prefix_cache_hit`, profile_export_aiperf.json |
| uncached prompt tokens computed | 16,447,593 (7,945 per request) | 9,975,747 (3,965 per request) | `resin:realtime_tokens{prefill_compute}`; `vllm:prompt_tokens_by_source{local_compute}` |
| GPU seconds reading prompts | 680.3 (4,963 steps of 137.1 ms) | not exported | `resin:forward_execution_seconds{prefill}` (largest rank), `resin:cuda_graph_passes{prefill}` |
| prompt tokens per GPU-second | 6,045 (24,179 tok/s on 4 GPUs) | not measured; at least 3,101 if all 804.1 s of its requests' prefill time were prompt work | ; `vllm:request_prefill_time_seconds` sum |
| GPU seconds decoding | 2,514.4 (99,226 steps of 25.3 ms, 5.55 rows each) | not exported; 209,431 steps of every kind, 17.2 ms of wall time each, 3.34 rows each | `forward_execution_seconds{decode}`, `cuda_graph_passes{decode}`, `spec_verify_rows`; `vllm:iteration_tokens_total` count, `spec_decode_num_drafts` |
| tokens decoded | 1,933,878 | 2,455,256 | `realtime_tokens{decode}`; `vllm:generation_tokens` |
| acceptance length | 3.511 | 3.510 | 1 + `spec_accepted_tokens` / `spec_verify_rows`; 1 + `spec_decode_num_accepted_tokens` / `spec_decode_num_drafts` |
| GPU busy (prompt + decode) | 3,194.7 s (88.4%) | not exported | `forward_execution_seconds` |
| host time between forwards, with work waiting | 358.1 s (9.9%) | not exported | window - busy - idle |
| no request in flight | 61.9 s (61.0 from the records) | 199.0 s (records) | `resin:scheduler_idle_seconds`; request start/end |
| queue before the engine | 186.9 s (90 ms per request), plus 65.5 s in the frontend | 179.0 s (71 ms) | `resin:queue_time_seconds`, `http_queue_time_seconds`; `vllm:request_queue_time_seconds` |
| request-seconds in flight (sum of latency) | 26,627 s (12.86 s per request) | 14,299 s (5.68 s) | `resin:http_request_latency_seconds`; `vllm:e2e_request_latency_seconds` |
| of which before the first token | 2,173 s (1.049 s) | 1,140 s (0.453 s) | `http_time_to_first_token_seconds`; `vllm:time_to_first_token_seconds` |
| of which the reply after it | 24,457 s (12.66 ms per token) | 13,156 s (5.36 ms per token) | `inter_token_latency_seconds`; `vllm:request_decode_time_seconds` |

Acceptance is forced on both (ours `synthetic_al` 3.51 in the setting; vLLM `rejection_sample_method: synthetic`,
`synthetic_acceptance_length: 3.51`, `server.log` line 10) and measures 3.511 against 3.510.

### Which term explains the 0.68x

Tokens per hour 0.68x = requests 0.82x (2,063 against 2,514 per hour) x tokens per request 0.84x (127,736 against
152,911: vLLM's users got further into their sessions, whose later turns are longer). Both follow from how long a
request takes, 12.86 s against 5.68 s: 7.17 s per request, 14,857 request-seconds per hour at our 2,071 requests.

| part of the 7.17 s | ours | vLLM | share |
|---|---|---|---|
| reply after the first token, decode steps at the same number of replies | | | 65% |
| the same, from our larger batch (6.78 replies decoding on average against 3.65) | | | 12% |
| reply stopped while a prompt step runs | 2.07 ms per token | 0.90 | 15% |
| before the first token | 1.049 s | 0.453 s | 8% (queue +0.02 s of it) |
| acceptance | 3.511 | 3.510 | 0 |

The reply is 91.7% of the gap (12.66 against 5.36 ms per token); the client's chunk gaps split it 84% steady decode
steps (10.59 against 4.46 ms per token) and 16% stops behind prompt steps. At the same number of replies decoding,
our step (p50 chunk gap) is 1.48x vLLM's at 1, 1.46x at 2, 1.51x at 3-4, 1.54x at 5-8 and 2.18x at 9-16; our mix of
batches at vLLM's step per batch would be 17.7 ms against our 31.8 (vLLM at its own mix: 15.0), so step speed is 84%
of the steady part and the batch 16% (p50-weighted). The batch is itself a result of the slow step: replies that take
longer overlap more.

**The term: our decode step at the same batch.** Prompt work enters through the stops and the first token, and
there we compute 1.65x vLLM's uncached tokens on 0.82x its requests.

### Where our turns resume (request records; each turn against its conversation's previous one)

| | turns per hour | prompt tokens computed | prompt steps (tokens / 4,096, rounded up) |
|---|---|---|---|
| first turn of a conversation in the window | 109 | 3,199,832 | 845 |
| resumed exactly at the previous prompt's last full chunk boundary (its resume point + 4,096 k) | 1,073 | | |
| within one chunk of that boundary | 751 | | |
| at the previous prompt's end or past it | 28 | | |
| more than a chunk below that boundary | 109 | 3,690,986 | 955 |
| all continuing turns | 1,961 | 13,245,970 | 4,228 |

So the prefix cache keeps a prompt's last chunk end, not its end: the 1,073 turns at the boundary re-read 2,181,120
tokens between it and the previous prompt's end (rounded down to 128; every cached count in this load is a multiple of
128). The 109 below it fell back further (24 to nothing, 9 to a multiple of the 131,072-token checkpoint interval, the
38 to the previous turn's own resume point, 38 elsewhere), a median 2.1 s after their previous turn ended. This is the
mechanism `docs/inkling_prefix_reuse.md` found for window layouts (DeepSeek's kind; second CPU run): a request keeps only
its newest snapshot, chunk ends inside a prompt give way, and a reply's snapshots remove the prompt's. Resuming every
continuing turn at its previous prompt's end would take them from 13,245,970 tokens in 4,228 steps to 6,443,282 in
2,872: 1,356 fewer prompt steps, 27% of the load's 4,963, 186 GPU-seconds an hour at 137.1 ms each.

vLLM caches every full 64-token block (block size 64, `server.log` line 305) and keeps it until LRU eviction needs it
(`v1/core/block_pool.py:230` cache_full_blocks, `:769` _maybe_evict_cached_block); a window group hits where the
blocks covering its window are cached (`SlidingWindowMLASpec`, `v1/attention/backends/mla/sparse_swa.py:128`, handled by
the sliding-window cache-hit rule, `v1/core/single_type_kv_cache_manager.py:969-1042`). Its pool holds 20,002,865
tokens (`server.log` line 470), averages 3.5% in use and made 0 preemptions. Ours averaged 99.4% in use
(`resin:token_usage`) with 1,707 evictions; the window groups hold 8,624 of 11,435 slabs (75%) for 0.56M tokens each,
the full-history group 2,738 slabs for 5.48M tokens (`resin:cache_group_slabs`, `cache_group_tokens`). Why the window
groups hold that much per cached entry (3,746 window tokens per entry against a 128-token window) is not established.

### The lossless levers, ranked by gap closed per planned hour

Gap closed = request-seconds an hour removed / 14,857; in tok/s per GPU, times 8,490 (the two loads, linear in mean
request time). Decode rows hold the batch fixed (first order), so they are low: a faster step also shrinks the batch
(the 12% row). Prompt rows: each prompt-step second removed frees 6.87 request-seconds (the 5.87 replies it stops,
3,995 request-seconds over 680.3 GPU-seconds, plus its own first token). Decode-step times are run 143750's profile P1
(commit ff7ab766, `ledger/kloop.jsonl`), weighted by the five decode windows' traffic shares: its decode-weighted step is
26.7 ms against the 25.3 ms the load measured per decode step. Hours are planned, not measured.

| # | lever | ours now | what vLLM runs on H200 (v0.33.0 image) | gap closed | hours | per hour |
|---|---|---|---|---|---|---|
| 1 | turn overlap: decode steps prepared ahead while a prompt waits (setting frozen-1203-a, built, gate waiting) | | no counterpart; its replies run inside prompt steps (row 7) | 13.8% (+6.45% tok/s per GPU measured, 15,570 against 14,626, DeepSeek 16 users 1,200 s, one run; not the fixed benchmark) | 2.5 (gate + one load) | 5.5% |
| 2 | FP8 projections to their floor (run 143750's task 1) | 8,274 us per step; 12.2 ms at 11-12 replies, where 66-72 rows pass the swap-AB kernel's 64 and the weights are widened to BF16 for cuBLAS (`sm90/k3_fp8_gemm.py:25-29, 409, 422`); floor 2,762 | `HummingMxfp8LinearKernel` (`model_executor/kernels/linear/mxfp8/humming.py:21`), on a quarter of wq_b, wo_a, wo_b | 20.4% (5.51 ms per step) | 8 | 2.6% |
| 3 | keep each prompt's boundary (main: resin-core 5360272c, 7e2422c6, merged 2405c7e5) | 109 turns resume below the boundary: 955 steps | blocks stay cached until evicted (above) | 4.3% at most (955 to 273 steps, 93.5 GPU-s; some are pool evictions) | 3 (DeepSeek load + gate) | 1.4% |
| 4 | hyper-connections, one fused post + pre kernel per sublayer | `_hc_transition_a` + `_b`: 3,014 us per step; floor about 0.06 ms (24 x 20,480 FP32 mixing weights per call, 86 calls; calculated) | `mhc_shifted_post_pre` (`models/deepseek_v41/nvidia/ops/mhc.py:191`; TileLang, `model_executor/kernels/mhc/tilelang.py:61`), called at `nvidia/model.py:602, 636`; its fused all-reduce and side stream are SM100 only (`ops/mhc.py:44-56`) | 10.9% (2.95 ms) | 8 | 1.4% |
| 5 | router logits and select | 1,342 us per step | cute-DSL `ll_bf16` router GEMM (`model_executor/warmup/kernel_warmup.py:82-86`); its time not measured | at most 5.0% | 4 | 1.2% |
| 6 | MoE all-reduce and routing glue around the experts | 2,310 us per step (region 7,622 - experts 5,312), NCCL ring LL | custom all-reduce (`distributed/device_communicators/custom_all_reduce.py:546`, MNNVL Lamport kernel `:594`), FlashInfer first in dispatch (`cuda_communicator.py:296-337`); its time not measured | at most 8.6% | 8 | 1.1% |
| 7 | mixed steps: a prompt chunk and the replies in one step | stops 2.07 ms per token | one token budget per step (`v1/core/sched/scheduler.py:719-722`), running requests first (`:795`), new prompts in what is left (`:1062`) | 15.2% to vLLM's 0.90 (less after rows 1, 3, 8, which shrink the same stops) | 40 (`docs/ds_turn_overlap.md`: days) | 0.38% |
| 8 | a snapshot at the prompt's end inside its last step (new, window layouts) | 1,824 turns resume at or near the last chunk boundary | 64-token blocks (above) | 4.3% (674 steps, 92.4 GPU-s) | 12 | 0.36% |
| 9 | dense projections split 4 ways at decode, beyond row 2 | each GPU reads 7.54 GB of projection weights per step (P1 shapes) | TP4: fused wq_a/wkv whole, wq_b and wo_a split by columns, wo_b by rows (`models/deepseek_v41/attention.py:371-405`); 2.78 GB per GPU | 2.6% (at row 2's floor: 2,762 to 1,019 us, plus one more all-reduce per layer, 43 x 24.5 us); 15.4% without row 2 | 40 | 0.06% |

Rows 2, 4, 5 and 6 at their bounds take the decode-weighted step from 26.7 to 14.6 ms, inside vLLM's 13.6-17.3 ms at
3-8 replies (p50 chunk gaps). Rows 1, 3, 7 and 8 act on the same stops, so their sum over-counts.

### For run 143750's ranking

- P1 ranks the projections first (661.5 s/h) and they are the largest decode term here too; the forms with 66-72 rows
  (windows b11 at 106k and b10 at 165k, 0.226 of the decode weight) cost 12.2 ms against 6.0-7.1 at 4-6 replies.
- Two P1 floors over-state a gap. `moe_replicated_allreduce` (931.4 s/h) has a floor of 31.8 us: the region's own
  tensors only, while 5.3 of its 7.6 ms per step are its experts reading their weights inside it; its excess over
  the all-reduce is about 2.3 ms per step (row 6). `humming_routed_experts`' floor, 17,679 us, is above its measured
  10,101 us (flagged `floor_above_measured`), so the experts have no usable floor; why is not established.
- The hyper-connection kernels (P1 family "unknown", 358.4 + 59.2 s/h) are row 4's 10.9%.

### Missing measurements

1. vLLM's GPU time by phase, its idle and host time: v0.33.0's `/metrics` has no forward-time counter, so its prompt
   tokens per GPU-second and decode GPU-seconds are not measured (bounds only, above).
2. vLLM's kernels on this load (no profile of its DeepSeek path on H200): rows 4-6 are bounds from our side.
3. Our step records for this load: it ran before the 19:22 capture change (7a2051d3), so decode steps by shape and the
   busy share come from the client's chunk gaps and the server's counters.
4. Our evictions by cause: the 109 turns below the boundary mix pool pressure and a newer snapshot replacing an older
   one; the records do not separate them.
5. Our prompt step time by size in this load: 137.1 ms is the mean of 4,963 steps; rows 3 and 8 use it per step removed.
6. vLLM's own fixed-benchmark load of 2026-12-03: its files are lost; the 2026-12-01 load of the same image and
   arguments stands in.

In the KB (shared store, 2026-12-04): `dsv41/h200x4/agentx-c16/gap-to-vllm-accounting` (the split and the ranked levers,
machine-readable in `structured`) and `dsv41/h200x4/agentx-c16/prefix-resumes-at-last-chunk-boundary`.

## 13. Prompt reading waits on other ranks: per-rank skew (the lead's ask, 2026-12-04 ~04:10)

Run 143750's P1 and P2 kernel tables (rank 0 only) show the same compute kernels within 0.5% on the same engine tree
(ff7ab766 and 2cda36c1 differ only in arc_kernels/sites.json), and 40-60 ms of every 4,096-token chunk (138.8-158.5 ms)
in TensorRT-LLM's MoE all-to-all, `moeA2ADispatch` + `moeA2ASanitizeExpertIds` (18-31 ms each), plus 12-14 ms in
`moeA2ACombine` and 5-7 ms in NCCL AllGather. On rank 0 these kernels include waiting for the other ranks. No recorded
profile has all four ranks of a prompt step (profile B-1 is decode only; T-1A failed), so one job records them:
`kar/bench/P-skew.params.json` (= main's `runs/profile-dsv41-h200x4-1203/jobs/P-skew.json`): job B, P2 only, one
184,320-token benchmark prompt read in 4,096-token chunks on frozen-1203, three one-step windows (about 46k, 92k and
138k of history), the torch profiler on every rank; `infra.launcher.saved_job`, 4 GPUs, lane class.

What it separates, per window and per MoE layer: each rank's arrival at the dispatch (its compute since the previous
collective) and the dispatch's time after the last rank arrives.

| hypothesis | what the four traces show if it holds | prediction (written before the run) |
|---|---|---|
| H1: context parallelism's row split gives ranks unequal work before the MoE (cp_partition rows: rank r reads rows r x 1,024 to r x 1,024 + 1,023 of the chunk) | arrival order follows rank index; the spread sits in attention, indexer and hyper-connection kernels; it shrinks with depth (1,024 rows against tens of thousands of history keys) | the spread is under 0.1 ms per layer at 92k and 138k: H1 is not the cause at depth |
| H2: expert-load imbalance across the 4 expert ranks (96 experts each) | Humming expert GEMM time differs by rank by 10% or more; the waiting moves to the combine | the busiest rank's expert time is 1.1-1.4x the least busy's, worth 3-8 ms of the chunk |
| H3: the all-to-all itself (no arrival skew: every rank spends about the same time in dispatch + sanitize after the last arrival) | all four ranks show 35-55 ms of dispatch + sanitize with arrivals within 0.1 ms | this one: most of the 40-60 ms is the transport's own time, not waiting |

Wrong if: arrival spread above 0.3 ms per layer summed over the layers explains more than half of rank 0's
dispatch + sanitize time (then the cause is skew, H1 or H2, not the transport).

**Withdrawn, 2026-12-04 05:56:21.** The P-skew job was refused at 04:56:39 because the checkout had uncommitted files.
It was re-queued from a clean worktree at 05:29:53, then withdrawn before it got GPUs. The fresh DeepSeek run's first
engine job supersedes it: it records every rank in each regime's comm window (prompt chunks at depth included) with the
comm accounting, at launch class. The cause for decode was answered from profile B-1's per-rank recordings instead:
94-98% of the all-reduce skew is the Humming expert GEMMs, and the slowest rank changes from layer to layer (KB
dsv41/h200x4/decode/allreduce-skew-is-expert-imbalance). The prompt-step answer comes from that run's first profile.


## 14. Dense projections above 64 rows: cast once, FP8 MMA (prediction written 2026-12-04 ~10:10, before any GPU run)

**The cliff.** Profile B-1 (frozen-1203, 100k context, rank 0, 40 steps per window):
- At 1 user (6 rows), the dense projections take 5.85 ms per decode step: the swap-AB block-32 FP8 kernel, 4.98 ms over 254 calls.
- At 32 users (192 rows) they take 16.58 ms over 1,156 calls: `_dequant_weight_kernel` 6.10 ms (256 calls), then BF16 nvjet GEMMs (about 9.7 ms) and `_fake_quant` 0.71 ms.
- The cause is `SWAP_AB_MAX_ROWS = 64` in `sm90/k3_fp8_gemm.py`. Above 64 rows every call widens its e4m3 weights to a BF16 copy, which reads FP8, writes BF16 and reads BF16 again.
- A 16-user decode step verifies 96 rows (16 × 6), so it is on that path.
- The floor: CP4 reads every GPU's dense FP8 weights once per step, about 6.2 GB at the traced shapes and calls, which is about 1.5 ms.

**The lever (switch `RESIN_M_FP8_MANY_ROWS`, rows up to `RESIN_M_FP8_MANY_ROWS_MAX`, default 256):**
- Above 64 rows, one `_act_quant_kernel` per call casts the activations with the checkpoint's rule, giving e4m3 codes and UE8M0 bytes.
- The existing FP8 MMA with per-32 promotion then runs on 128-row tiles, with K splits as `plan()` picks them.
- The weights are read once per M tile, as e4m3. No BF16 copy is made.

**Predictions:**
- **Bits:** the cast-once path gives the same output as the swap-AB kernel casting inside every CTA on the same tiles, with one K split each. The codes, scales and summation order are the same.
- **Error:** against the fp64 checkpoint recipe, within `BLOCK32_RATIO` (1.05 × BF16 rounding), the bound the ≤ 64-row path already meets.
- **Time, 96 rows (16 users):** the traced dense projections go from 12–15 ms per step on the BF16-copy path to 2.5–4 ms.
- **Time, 192 rows (32 users):** from 14–17 ms to 3.5–5.5 ms.
- **16-user decode step on CP4:** −8 to −12 ms (42.4 → 30–34 ms).
- **4,096-row prompt chunks:** within ±30% of the BF16-copy path. FP8 MMA has twice BF16's rate but pays per-32 promotion on the CUDA cores. The bench decides `RESIN_M_FP8_MANY_ROWS_MAX`.
- **Wrong if:** the 96-row sum is not below 6 ms, or the bits differ.

**Measured by:** `kar/bench/k3_many_rows_job.py`, one H200. It runs the engine's GPU tests (`test_native_block32_many_rows`, the planner's tests) and `kar/bench/k3_many_rows_bench.py`: per-call times under CUDA graphs, at the 11 traced shapes and 16–4,096 rows.

**Measured 2026-12-04 10:05 (runs/k3-many-rows-1204/bench.json; one H200, CUDA-graph replays, the 11 traced shapes): the prediction is killed.**

| | BF16-copy path (current above 64 rows) | cast-once FP8 MMA | verdict |
|---|---|---|---|
| dense projections per step, 96 rows (16 users) | 12.69 ms | 17.45 ms | slower, not < 6 ms |
| dense projections per step, 192 rows (32 users) | 13.90 ms | 30.38 ms | slower |
| 4,096-row chunk, (4608 × 5120) per call | 274.8 µs | 1,264.8 µs | 4.6× slower |

- **Bits and error.** The engine's GPU tests pass (34 passed). At one K split each, cast-once equals the in-CTA cast bit for bit. Every path's error against the fp64 recipe is 0.2–0.35% relative max, the same for all paths.
- **Why it lost.** The swap-AB FP8 kernel is far from bandwidth even where it is in production. At 16 rows the (4608 × 5120) projection takes 20.7 µs, about 1.1 TB/s. On 128-row tiles, the per-32 promotion of a [128 × 128] FP32 accumulator on the CUDA cores dominates.
- **Where the BF16-copy path's time goes.** On (4608 × 5120) at 96 rows, the dequant kernel reads FP8 and writes BF16, about 70 MB. That is about half of its 44 µs.
- **What follows.** A path without the per-call copy has to keep the weights' bytes, not the BF16 arithmetic. The candidates:
  - a mixed-input GEMM (FP8 weights converted in registers, BF16 MMA), e.g. Humming's W8A16 with per-32 UE8M0 scales, which Inkling's MXFP8 path already runs;
  - BF16 copies made once at load, which is the same bits as today, but about 9 GB more per GPU.
- **Switch.** It stays off. The code is kept behind it, with its tests, as the measured negative result.

Lever 2 in the same job (hyper-connection kernel A, 84 calls per step): the current kernels take 53 µs per call at 96 rows (4.46 ms per step) and 96 µs at 192 rows (8.1 ms). None of the variants beats them:
- 8 rows per program ties;
- 32 or 64 rows per program, or BLOCK_D 128, are 3–4× slower;
- the per-row kernel at every row count is 2× slower.

The kernel's floor, about 20 MB per call at 192 rows (~7 µs), needs a redesign of the FP32 mixes product, not retiling.

## 15. vLLM's own paths, ported behind switches (prediction written 2026-12-04 ~10:40, before the engine run)

**Measured first** (runs/k3-many-rows-1204b/bench.json; one H200; the 11 traced shapes):

- **Dense projections.** vLLM v0.33.0's dense FP8 linear for this model on Hopper is `HummingMxfp8LinearKernel`.
  - Its MXFP8-input form has no SM90 schedule in Humming 0.1.19 ("no legal grouped-scale SM90 schedule"). vLLM falls back to BF16 inputs (`check_and_fallback_input_schema`).
  - The resulting W8A16 kernel beats ours on the wide projections:

    | projection | rows | W8A16 | ours (BF16-copy path) |
    |---|---|---|---|
    | 5120 × 8192 | 96 | 32 µs | 70 µs |
    | 32768 × 1280 | 96 | 32 µs | 69 µs |
    | 25600 × 6144 | 96 | 78 µs | 227 µs |
    | 4608 × 5120 | 96 | 26 µs | 45 µs |
    | 4608 × 5120 | 16 | 20.0 µs | 22.1 µs |

  - It loses on the small ones and on the grouped O-A: 136 µs per group-loop against 109 µs for ours.
  - Error against the fp64 checkpoint recipe is 2.2–3.1% relative max for W8A16, against 0.2–0.35% for ours. W8A16 skips the checkpoint's FP8 activation cast, so the difference is the recipe, not a fault.
- **Hyper-connections.** vLLM computes the mixes product as a TF32 GEMM (`tf32_hc_prenorm_gemm`), as our stage-1 chain did. Ours uses an "ieee" FP32 dot on the CUDA cores. The same tiled kernel with TF32 is faster at every row count:

  | rows | TF32 tiled | ours now |
  |---|---|---|
  | 6 | 13.0 µs | 13.4 µs |
  | 16 | 13.2 µs | 23.6 µs |
  | 96 | 23.5 µs | 52.9 µs |
  | 192 | 39.8 µs | 96.5 µs |

  The value's error against fp64 is unchanged: 2.74e-05 against 2.75e-05.

**The switches** (both default off):
- `RESIN_M_FP8_HUMMING`: one-group projections with N × K ≥ 20M run Humming W8A16 at every row count. The prepared weights replace the checkpoint bytes in place, so there is no second copy. Prequantized inputs are widened to their exact BF16 values first.
- `RESIN_M_HC_TF32`: kernel A runs tiled with TF32 mixes at every row count.

**Predictions** (per decode step):
- **Dense, 96 rows (16 users):** 12.8 → 9.0 ms (−3.8). At 192 rows (32 users): −2.8 ms. At 16 rows: −0.3 ms.
- **Hyper-connections:** 96 rows 4.45 → 1.97 ms (−2.5); 192 rows −4.8 ms; 16 rows −0.9 ms; 6 rows about equal.
- **16-user CP4 decode step:** −6.3 ms together (42.4 → about 36 ms).
- **Tests:**
  - W8A16 within 2× one BF16 rounding of the fp64 W8A16 product.
  - Prequantized input equal to its BF16 values.
  - HC TF32: value and residual within the FP32 path's bounds; pre, post and comb within 2× the TF32 stage-1 chain's error.
- **Quality:** neither is bits. Both go through the benchmark-score gate before any setting uses them.
