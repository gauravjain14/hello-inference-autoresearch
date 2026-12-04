# Inkling-2-Mini v2 through the app: the plan and its predictions (written before any GPU job of it)

Written by the Inkling stages agent, 2026-12-03 (after v1 run 1, during v1 run 2), on branch lane-inkling-v2. The owner's
specification (docs/researcher_spec.md) wins. Approved order (lead, 15:24): v1 run 2 and its rerank; v1 run 3 with
`profile_compare`; then v2 on `release-farloop`, its kernel loop ranked from run 3's records.

## What is measured so far (v1 run 1, inkling-2-mini-h200x1-1203-143709-2, docs/inkling_v05_v1.md)

Prompt reading, one 8,192-token step of a 100,000-token prompt, 1x H200, setting `release` (far loop off):

| Depth | Step | `_rel_attention_kernel` | v0.5 attention compute part | Humming experts |
|---|---|---|---|---|
| 16k (step 2) | 583.5 ms | 316 ms | 26.5 ms | 104 ms |
| 49k (step 6) | 930.6 ms | 662 ms | 60.4 ms | 104 ms |
| 82k (step 10) | 1,276.4 ms | 1,009 ms | 94.4 ms | 104 ms |

The far loop (lane-inkling-next, RESIN_INKLING_FAR_LOOP=1), as its agent measured it on 1x H200: one 8,192-query attention
call 127 -> 33 ms at 99k, 419 -> 106 ms at 315k; a 98,304-token prompt read in 10.7 -> 6.0 s. Its quality, as measured on
lane-inkling-next engines: GSM8K 1,274 of 1,319 (vLLM 1,270), 68 long prompts 61 (vLLM 61); 4 of 149 FP64 element checks over
a limit set beforehand (reported, not a gate: the owner's rule is the benchmark scores).

## Run 3 (stage v1 on this branch's engine, profile_compare [release-farloop])

Saved spec: runs/specs/inkling-2-mini-h200x1-v1-run3.json. Jobs A, B, C, D-nsys, D-ncu-metrics, D-ncu-tensor, the drill-down
the phase schedules itself, and B-release-farloop: P2 and P2@release-farloop on one engine (the switch read per call; prompt
steps are not graph-captured).

Predictions:

| Number | Prediction | Wrong if |
|---|---|---|
| P2 attention, release, depth 16k / 49k / 82k | 316 / 662 / 1,009 ms +/- 10% (run 1) | outside +/- 15% |
| P2 attention, release-farloop, same depths | 90-130 / 180-240 / 220-300 ms (x0.26 per call, measured at 99k) | at 82k above 350 or below 150 ms |
| P2 step, release-farloop, same depths | 350-420 / 450-520 / 500-560 ms | at 82k above 650 ms |
| Experts, both | 104 ms +/- 5%, the same with and without the far loop | they differ by more than 5% |
| Decode scenarios (A) | within 5% of run 1 (the far loop is off in `release`; the file's other path is unchanged) | any D step more than 5% off |

## The v2 run (stage v2, setting release-farloop)

Saved spec: runs/specs/inkling-2-mini-h200x1-v2.json (kernel_loop.profile_from set to run 3's profile/B before launch).
Engine phase: the kernel test on the exact commit served (start, fidelity, GSM8K, the step profile); quality there is the
far loop's gate on this commit (the lead's condition: each benchmark within 0.5 points below vLLM, one run). Then the kernel
loop ranks from run 3's prompt-reading windows (lane-v2 98e85ea: one regime per depth) and tasks the top site.

Predictions:

| Number | Prediction | Wrong if |
|---|---|---|
| GSM8K on the served commit (far loop on) | 1,262 to 1,285 of 1,319 (95.7-97.4%); vLLM 1,270 | more than 0.5 points below vLLM (fails the gate) |
| The loop's first site | `_rel_attention_kernel` in prompt reading at the deepest regime (@82k), by lost time | any other site ranks first |
| The first task's best kept candidate | attention at depth 82k at most 190 ms per step (2x its 94.4 ms compute part); low confidence | no candidate passes the loop's check |

Hypotheses beside these, each with its test: the far loop's remaining gap at depth is the near-block loop with bias lookups
(the far blocks are already a plain loop): test: the P2@release-farloop recording, attention kernel time split by the
query tile's distance (a sites window per tile is not available; the kernel's own instrumentation decides). The FP64 misses
come from the far loop's accumulation order: test: the same four cases with the old loop's order in FP32 (attempt 2 of the
far loop's agent changed the multiply-add structure and the misses did not move, so that guess is weak).

## Run 3, more predictions (written 2026-12-03 ~16:50, before it runs; code lane-inkling-run3 db6ff14)

Changed since the predictions above: the profile job reads the fixed benchmark's own requests (prompts: agentx, built by the
installed harness, first turns exact); ncu runs on 1 decode step and on the prompt-reading kernels still unmeasured; an ncu job
counts by its kernels.json; the phase's drill-down of GPU idle runs when a decode window's idle tops 15% of its step.

| Number | Prediction | Wrong if |
|---|---|---|
| Acceptance length, D1 (benchmark prompts) | 1.3 to 3.0 tokens per verify row (run 1 and 2 had 7.1 on repeated English; 1.35 was measured on chat prompts) | above 4.0 |
| Decode step times (D1-D4) | within 5% of run 2's (step work does not depend on acceptance: every step verifies 8 rows) | any off by more than 5% |
| Ranking validity | every decode window valid (at least 98% of kernel time with a measured kind); P2 windows valid if P-ncu-metrics measures the prompt kernels | a decode window still invalid after both ncu jobs |
| D4 drill-down, half batch (about 9 users) | GPU idle per step about half of D4's (19.6 ms in run 2) +/- 30% | above 75% of D4's |
| D4 drill-down, host sampled | the idle's samples sit in the engine's step call (Rust, seen as one Python frame), not in the profile worker or recorder | the top stack is the recorder's own thread or the worker |
| P2@release-farloop vs P2 | as in the table above (attention at 82k: 1,009 -> 220-300 ms) | same as above |

## Run 3, the last changes before it runs (2026-12-03 17:36, code lane-inkling-run3 a502875)

The run was not started before the 16:46 OOM kill; it runs after the release-turns and release-farloop gates (one GPU for this
lane). Two code changes since the table above: P-ncu-metrics reads one P2 step (the read's middle, about 49k) under ncu, not
three; the drill-down is one engine start at three shapes (the code writes each shape's prediction to the ledger before the job):

| Number | Prediction | Wrong if |
|---|---|---|
| D4 drill-down at the batch that ran (19 if it fits as in runs 1-2), host sampled | idle per step that of run 3's own D4 window +/- 25% | outside +/- 25% |
| D4 at half the batch (10 users) | idle per step 0.53 of the full batch's (10/19) +/- 30% | above 0.75 of it |
| D4 at the full batch holding 50,000 prompt tokens each | idle per step 0.75-1.25 of the full batch's (it does not grow with the tokens held) | below 0.65 of it |
| P-ncu-metrics | finishes inside the job's 60 minutes and measures every prompt-reading kernel function the records hold unmeasured | any P2 window still has under 98% of kernel time with a measured kind |

Also before it runs (2026-12-03 17:44, merge 425f2cb): lane-profile-phase-2 92a77d8 merged: the recorder keeps copy and memset calls. The
profile agent read run 2's raw D4 recording: every idle gap of 0.5 ms or more ended with the next step's input copy
(Memcpy HtoD, pinned to device). Its prediction for the 50,000-token shape differs from the one above: idle 0.35-0.65 of the
full shape's (the copy grows with the tokens held), against this lane's 0.75-1.25. Both are written before the run; the
drill-down's D4@b19p50000 decides between them. If the gaps are the input copy, the drill-down's idle split names it.

## v1 run 3: measured against the predictions (inkling-2-mini-h200x1-1203-183522)

Code lane-inkling-run3 b5fafd5a, setting `release` with `profile_compare [release-farloop]`, the fixed benchmark's own prompts
(prompts: agentx), 1x H200. Started 18:35:22, "stage v1 done" 21:11:46; 8 of 8 profile jobs left records; $10.95. Jobs (minutes):
A 22.9, B 8.9, C 9.1, D-nsys 8.0, D-ncu-metrics 41.9, P-ncu-metrics 24.9, D-ncu-tensor 13.4, B-release-farloop 8.1, D4-drill
18.6. Records: runs/<run>/profile/<job>/<scenario>.json in the run3 worktree; report runs/<run>/report.md; ranking with the
fixed name join artifacts/profile_rerank.json (f50d89e, no GPU).

| Number | Predicted | Measured | Verdict |
|---|---|---|---|
| P2 `_rel_attention_kernel`, release, 16k / 49k / 82k | 316 / 662 / 1,009 ms +/- 10% | 316.1 / 663.8 / 1,011.8 ms (job B) | inside |
| P2 attention, release-farloop, same depths | 90-130 / 180-240 / 220-300 ms; wrong if at 82k above 350 or below 150 | 147.3 / 236.0 / 325.4 ms | 49k inside; 16k and 82k above the range, not wrong |
| P2 step, release-farloop (GPU busy) | 350-420 / 450-520 / 500-560 ms; wrong if at 82k above 650 | 405.2 / 494.3 / 584.1 ms | 16k and 49k inside; 82k above the range, not wrong |
| Experts with and without the far loop | 104 ms +/- 5%, within 5% of each other | 106.1-106.5 ms in all six windows | inside |
| Decode steps within 5% of run 2 | D1-D4 | D1 8.27 ms (-6.3%), D2 9.87 (-2.3%), D3-16 18.74 (+3.2%), D3 28.84 (+1.1%), D4 70.22 at 19 users (+2.6%) | **wrong** (D1) |
| Acceptance length D1, benchmark prompts | 1.3-3.0; wrong if above 4.0 | 2.85 | inside |
| Ranking validity | every decode window valid; P2 valid if P-ncu-metrics measures the prompt kernels | as the run ranked: none valid (2.3-16% of kernel time without a measured kind). After the name-join fix (f50d89e, rerank, no GPU): D1, D2, T1, M1, every P2 window and P2@release-farloop valid (0.2-0.5% unmeasured); D3, D3-16, D4, P1, P3 not (6.7-15%, GEMM tiles no 1-user ncu window ran) | **wrong** (decode windows at 16+ users stay invalid) |
| P-ncu-metrics | finishes inside 60 min, measures the prompt kernels | 24.9 min, one P2 step, 49 kernel functions measured | inside |
| D4 drill-down at 19 users, host sampled | idle 19.35 ms +/- 25% | 20.08 ms | inside |
| D4 at 10 users | 0.53 of 19 users' idle +/- 30%; wrong above 0.75 | 0.009 (0.17 ms) | outside the range, not wrong |
| D4 at 19 users holding 50,000 tokens | this lane: 0.75-1.25 of 19 users' (wrong below 0.65); the profile agent: 0.35-0.65 | 0.028 (0.55 ms) | **wrong** (both predictions) |

What the drill-down shows: at 19 users x 100k the GPU waits 16.5 ms per step before a launch, and every gap ends with the next
step's input copy (Memcpy HtoD); the host samples inside the gaps sit in the CUDA graph's input staging
(resin/backend/cuda/staging.py copy_into, 44% of the idle samples; slab.graph_plan_inputs, 17%). At 10 users x 100k or 19 users x
50k the gap is gone (0.17 and 0.55 ms). So the host's per-step work grows with the tokens the batch holds (its graph inputs), not
with the requests, and it costs GPU time only once it outgrows the GPU's own step (about 1.9M tokens held here). 18 samples
fell inside the gaps (500 Hz): the frames are named, their shares are rough.

Prompt reading at depth, the ranked window that matters for the fixed benchmark (valid now): P2 at 82k, GPU busy 1,269.0 ms
against v0.5's bound of 159.1 ms (compute); real work measured 1,266.7 ms, lost 1,107.6 ms, of which `_rel_attention_kernel`
1,011.8 ms; the experts 106 ms. With the far loop the same step is 584.1 ms (attention 325.4 ms), still 3.7x its bound.

Found by this run, for the app (none changes a number above):
- D-ncu-tensor failed and was counted as done: ncu could not allocate its replay backup ("Allocation failed!", the engine holds
  most of the GPU's memory) and left one kernel with no numbers; the phase counts an ncu job by its kernels.json, so a
  kernels.json whose rows have no numbers must count as failed.
- The first window of a run-time variant pays its kernel's first-call compile: P2@release-farloop at 16k had a 1,104.2 ms
  step with 695.4 ms of GPU idle (its GPU busy, 405.2 ms, is the number above). Each variant needs one unrecorded call before
  its first window.
- Each profile job builds the benchmark's prompts on CPU after taking its GPU lease (548 s in job A with the image build, 268 s
  in job B, 448 s in P-ncu-metrics), with no cache: about 35 minutes of lease held in this run with no GPU in use.
- D4@b19's acceptance length is 5.22 against 1.85-1.89 at the other two shapes; the 100k benchmark prompts at 19 copies
  probably repeat material. Not checked.
- After launch the profile and v3 lane recorded what the run builds on (control builds_on at 19:25:33, an intervention), and
  at 21:12:58 the app closed the v0-baseline gap automatically with the benchmark lane's release c16 point (4,889.6 tok/s/GPU).

## The v2 run ranked by the benchmark's traffic: plan and predictions (written 2026-12-03 before it runs)

The lead (after v1 run 3): start Inkling's v2 kernel loop on main, its ranking weighted by the fixed benchmark's real
traffic, prediction first. Spec runs/specs/inkling-2-mini-h200x1-v2-traffic.json, setting `release` (the far loop is a
candidate only once the order-seed test settles its long-prompt quality), builds on the v0 baseline (fixedbench release
c16, 4,889.6 tok/s/GPU, benchmark:324b50e7939c) and the v0.5 roofline (inkling-2-mini-h200x1 analysis/roofline.json).

The weights (calculated now from the benchmark lane's traffic shares, `kernel_loop.accounting_cells` on
traffic_shares_c16_ours_release.json, ledger record accounting d66ba9b82428): prompt reading 93.8% of busy time, decode 6.2%,
idle 0.1%; the prompt cells sit at 107k-667k tokens, 73% of the time at 298k-338k. With prompt chunks measured at 122,880
and 327,680 tokens of history and decode windows at 4 users x 98,304 and 9 x 196,608, each regime's weight is: prefill @327k
0.8345, prefill @122k 0.1035, decode b4 @98k 0.0399, decode b9 @196k 0.0222. Stage v1 run 3's records are not used for the
first ranking: the engine changed since (b5fafd5a to main), so the loop measures its own (from_v1 refuses another engine).

| Number | Prediction | Basis | Wrong if |
|---|---|---|---|
| Traffic split recorded by the loop | prompt reading 93.8%, decode 6.2% | the file, deterministic | anything else |
| Prompt chunk @122k (release) | step 1.5-1.9 s, attention 1.25-1.6 s | run 3's P2: step about 420 ms + 10.5 ms per 1k tokens of depth, attention about 147 ms + 10.5 ms per 1k | outside 1.2-2.4 s |
| Prompt chunk @327k | step 3.4-4.3 s, attention at least 80% of it | the same line | under 2.8 or over 5.5 s |
| Decode b4 @98k / b9 @196k | 20-30 ms / 30-55 ms per step | run 3: D4 19 users @100k 70.2 ms (idle 20), D4@b10 29.9 ms; the traffic's decode/4 22.6 ms | outside 15-40 / 20-80 ms |
| First site by lost seconds per hour | `_rel_attention_kernel` in prompt reading @327k | weight 0.83 and attention over 80% of that step | any other site first |
| Its share of all lost time | over 70% | the same | under 50% |
| The first task's best kept candidate | attention @327k at least 1.5x faster on its own measurement (the far loop reached 3.1x at 82k); low confidence | the far loop shows the kernel's room | no candidate passes the loop's gate |

## Near-ties on long prompt text: a third opinion, predicted before it runs

The v2 run's fidelity rows (inkling-2-mini-h200x1-1203-233733, CPU rescoring): on the long documents Resin and vLLM disagree on
the top-1 next token at 8.1% of prompt positions (vLLM against its own second pass: 0.04%), flat with depth, almost all where
vLLM's own top-1 probability is under 0.5; both engines score the documents alike (-4.716 against -4.707 nats per token).
The lead asked for a third implementation to say which side the near-ties fall on. Stock transformers can't load Inkling
(model type inkling2_loop: "Transformers does not recognize this architecture", the reference-engine probe), and the HF
reference caps rows at 16,384 tokens. So the third opinion is vLLM itself with its numerics moved and its model unchanged:
the reference job on the same 14 rows with prompt chunks of 1,024 tokens (`--max-num-batched-tokens 1024`; the reference ran
with vLLM's default), skip GSM8K, no A/B pass; 1x H200 at low class (runs/bench-combined/nearties_vllm.py).

| Number | Prediction | Wrong if |
|---|---|---|
| vLLM (1,024-token chunks) against vLLM (default), top-1 disagreement on the long prompts' positions | 1-6%, nearly all where the default's top-1 is under 0.5 | under 0.3% (then vLLM's near-ties are stable under its own numerics change, and Resin's 8.1% is Resin's) or identical outputs (the chunk size did not change the computation: no verdict) |
| At the positions where Resin and vLLM (default) disagree, the share where vLLM (1,024) sides with Resin | 15-45% | under 5% (vLLM is stable there: Resin's choice is the outlier) |
| Document likelihood, vLLM (1,024) | within 0.01 nats per token of the default's | more than 0.03 apart |
