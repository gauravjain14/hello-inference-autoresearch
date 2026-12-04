# release-launch: Inkling-2-Mini on 1x H200, the launch candidate (2026-12-04)

Setting `release-launch` (infra/launcher/inkling2_mini.json, lane-inkling-launch 549dfe59): release's config
(context 1,048,576, max batch 32, chunk 8,192, gmu 0.9, 7 draft tokens, prefix cache) plus a 100 GB host-DRAM prefix
tier (write_through) and speculative verification by rejection sampling (RESIN_SPEC_VERIFY=rejection); the far loop off.
Engine: main ba0b84ba (with the host-tier engine change) + the prefix-boundary retention fix + rejection sampling, from
this branch's commit.

## Predictions, before any run (fixed benchmark, AgentX official, 16 users)

| Number | release (measured, b49eb730) | vLLM nightly (measured) | Predicted for release-launch | Wrong if |
|---|---|---|---|---|
| tok/s per GPU | 4,889.6 | 10,585.1 | 9,900-15,300 (the host tier's 2-3x; rejection sampling and the boundary fix add under 2%) | under 7,500 |
| prefix hit rate (GPU + host) | 0.208 | 0.216 | 0.60-0.85 | under 0.40 |
| acceptance length | 2.307 | 3.051 | 2.55-2.80 (2.402 -> 2.674 on 32 of the benchmark's requests) | under 2.5 |
| TTFT p50 | 158.7 s | 84.6 s | 10-60 s | over 120 s |
| interactivity p50 (tok/s/user) | 11.3 | 10.2 | 13-24 | under 11 |

Quality gate (the owner's rule as delegated 2026-12-04): GSM8K and MATH-500 one run each, at most 0.5 below vLLM
(96.29, 95.6); GSM8K over HTTP the same; HumanEval at 32k and the 68 long prompts, orders 1-4 each, paired against
vLLM's orders (a loss only if the one-sided 90% upper bound of mean(ours - vLLM) is below -0.5). Predicted: GSM8K
96.3-97.0, MATH-500 95.8-97.0, HumanEval 152-156 of 164 per order, long prompts 58-64 of 68 per order: a pass.

## release-launch-farfa-shear: the fourth candidate (predictions, committed before any run)

release-launch + RESIN_INKLING_FAR_FA=1 + RESIN_INKLING_SHEAR_BIAS=1, engine main af6fcfa3 + lane-inkling-far-fa 2cc955b2
(lane-inkling-launch-shear). Measured per attention call: the shear makes the single loop 2.03-2.17x, the local window
1.79x and the FAR_FA band 1.8x faster, exact (LSE within 1.9e-6), no spills; FAR_FA's far part 52.9 ms at 315k against
the single loop's 419.3 (the profiling lane). Measured prompt reading alone (same 688,128-token prompt): ours single loop
89.7 / 171.6 / 475.8 ms per 1k tokens at 0-32k / 64-128k / 256-384k, vLLM 42.5 / 90.5 / 237.1. The benchmark's
release gap was prompt reading (4,554 against at least 8,575 uncached tokens per GPU-second).

| Number | Predicted | Wrong if |
|---|---|---|
| prompt reading alone, ms per 1k tokens at 0-32k | 40-60 (vLLM 42.5) | over 75 |
| tok/s per GPU, fixed benchmark at 16 users | 10,500-16,000 (vLLM 10,585; release 4,890) | under 9,000 |
| read-back | far_fa true, shear_bias true, far_fa_calls at least 1 | either false or 0 calls |
| gate under the -1.0 rule | pass | |

## release-launch-farfa-shear2: the fifth candidate (predictions, committed before any run)

The fourth candidate's FAR_FA had a bug (the profiling lane, from the far-check's shallow-position differences): FA4's
SM90 kernel gave rows with no far key a finite LSE and zero output, and the merge weighed it, so positions ~896-1,023 of
every request were wrong. release-launch-farfa and release-launch-farfa-shear are invalid (loads and gate sessions
stopped 02:06). The fifth: main aacc92d3 + lane-inkling-far-fa da89acf0 (the fix, and SHEAR written straight by the
model), the same switches, the read-back of both and far_fa_calls.

| Number | Predicted | Wrong if |
|---|---|---|
| tok/s per GPU, fixed benchmark at 16 users | 10,500-16,000 (vLLM 10,585; release 4,890) | under 9,000 |
| warm-up requests returned per 1,000 s | at least the unfixed farfa's 85.2 (release-launch 19.0) | under 60 |
| far-check, FAR_FA against the single loop: mean abs d logprob at 0 far keys | at the control's size (single loop chunk 4,096 against 8,192) | over 2x the control's |
| far-check: mean logprob shift at 16k | within 0.002 | beyond 0.005 |
| read-back | far_fa true, shear_bias true, far_fa_calls at least 1 | either false or 0 calls |
| gate under the -1.0 rule | pass | a loss on any check |

| step at ~344k, chunk 8,192 | 1,000-1,150 ms (far loop 1,305) | over 1,250 |
| tok/s per GPU, fixed benchmark at 16 users | 10,000-15,000 (vLLM 10,585; release 4,890) | under 8,500 |
| gate (paired orders) | pass: FA is exact against FP64, within one BF16 ulp of the single loop | |

## Far loop and FAR_FA through the serving path (prediction, committed before the run)

The lead, 01:45: pooled long-prompt scores, far loop 59.1 (n=10) against release 61.1 (n=10). Code read for edge cases
(attention_sm90.py): the far loop selects, per tile, key blocks ending at least E keys before the tile's first query
(:201-206, `pos_lo = past + first_tok` :178); every row of a tile is one request (`req = program_id(2)` :155) at
consecutive positions (`pos = past + tok` :177), so for verify rows, continued chunks (`past = seqlen_k - q_len` :162)
and varlen batches the far blocks have dist >= E for every row: bias zero, all visible, all inside seqlen. Per-pass KV
caches and the gate/sink epilogue are outside the loop and shared. The far loop runs in every mode (prefill, decode,
verify; decode splits walk the same `split + i * num_splits` blocks, :208-209, :227-228). FAR_FA does not share it: it
applies only to query pieces of at least 64 (prefill), splitting per query by causal bottom-right alignment with the
history shortened by E (far_flash :411-433: query p sees keys up to p - E) and a band of E through ours with the bias
(split_far_attention :445-491, window=extent); its far partial is BF16 before the LSE merge.

`launch far-check`: one engine per mode (single, far, farfa), prompts of ~16k / ~98k / ~295k tokens built from the
benchmark's own requests, prompt logprobs at every position, then 128 greedy tokens.

| Measure, far and farfa against single | Predicted | Wrong if |
|---|---|---|
| mean abs difference of prompt-token logprobs | under 0.01 | over 0.05 |
| positions with a difference over 0.5 | under 0.1% | over 1% |
| mean prompt-token logprob, mode minus single | within +-0.002 (no bias) | a shift beyond 0.005 |

## Far-check, measured (far-check-1204-015108), and the control (prediction before its run)

Far loop / FAR_FA against the single loop at 16k / 100k / 318k: mean |d logprob| 0.045/0.028/0.017 and 0.064/0.033/0.020;
positions over 0.5: 1.08/0.67/0.38% and 1.94/0.91/0.48%; mean logprob shift +0.0008/+0.0005/+0.0001 and
-0.0081/-0.0019/-0.0009; max 7.39 and 13.75 (in the 16,319 tokens all three prompts share). FAR_FA engages (61.4 s for the
whole check against the single loop's 213.0 s). Predictions wrong for both on size, and for FAR_FA on bias at 16k.

Control (`ARC_FAR_CHECK_MODES=single,single_chunk4096,far,farfa launch far-check`): the single loop at prefill chunk
4,096 against 8,192, the engine's own spread under another schedule. Prediction: mean |d| 0.01-0.05 at 16k (the same
order as the far loop's 0.045), positions over 0.5 at 0.3-1.5%, no mean shift beyond 0.002; wrong if under 0.005 (then
the far loop's and FAR_FA's differences are not schedule noise).

Far-check on the fifth candidate's engine (da89acf0), before its load: modes single, single_chunk4096 (the control),
far, farfa, farfa_shear (FAR_FA + SHEAR, the candidate's switches). Prediction: farfa and farfa_shear at the control's
size at every far-key bucket (wrong if over 2x the control's mean |d| in the 0-far-key bucket), mean shift within 0.002
at 16k (wrong beyond 0.005), and no |d| over 2 at positions with 0 far keys.

## release-launch-farfa-shear3: the fifth candidate as run (predictions, committed before any run)

release-launch-farfa-shear2 (main + da89acf0) never ran: da89acf0 sends SHEAR=1 through shear_project, which the
profiling lane measured slower (1.19 against 0.44 ms per launch) and whose own test fails (up to 128 BF16 steps on 1,417
of 201M elements). Its sessions were stopped before any acquired a GPU. The fifth candidate is main 67f37177 +
lane-inkling-far-fa aa0e1395 (the FAR_FA fix; SHEAR=1 on 2cc955b2's measured-exact shear pass, shear_project opt-in),
same switches, the read-back adds shear_project. Predictions as for shear2 above (tok/s per GPU 10,500-16,000, wrong
under 9,000; warm-up at least 85.2 requests per 1,000 s, wrong under 60; read-back far_fa and shear_bias true,
shear_project false, far_fa_calls at least 1; gate pass under -1.0). The far-check runs on this engine (modes single,
single_chunk4096, far, farfa, farfa_shear), with the predictions written for shear2.

## release-farfa-fsl: the sixth candidate (predictions, committed before any run)

release's engine with the prefix-reuse fix (main 1ebdf906) + lane-inkling-far-fa 674e9ef5, rejection sampling, no host
tier, and the profiling lane's measured, exact set: RESIN_INKLING_FAR_FA=1 (with the no-far-key fix), SHEAR_BIAS=1,
LOOP_MIX_ROWS=1 (bit-equal, -21 to -25 ms per step), SHEAR_PROJECT=1 (tensor cores, bit-identical, 0.16 against
0.44 ms per launch, about -13 ms per step). Host tier off: arc.sched_account on release-hosttier against release
(the tier lost 4.7%: 69 against 25 retractions, 5.33M against 2.81M tokens re-read, prefill -31.9 s for 24.5% fewer
uncached tokens). Measured so far for FAR_FA engines: the unfixed farfa load's warm-up returned 85.2 requests per
1,000 s against release-launch's 19.0 (same benchmark, same 177 warm-up requests).

| Number | Predicted | Wrong if |
|---|---|---|
| tok/s per GPU, fixed benchmark at 16 users | 10,500-16,000 (vLLM 10,585; release 4,890) | under 9,000 |
| warm-up requests returned per 1,000 s | at least 85 | under 60 |
| cache hit rate (server) | 0.19-0.26 (release 0.208, no host tier) | |
| read-back | far_fa, shear_bias, shear_project, loop_mix_rows true; far_fa_calls at least 1 | any false or 0 calls |
| gate under the -1.0 rule | pass | a loss on any check |

## release-farfa-fsl: its gate passed (2026-12-04, the -1.0 rule)

GSM8K 96.97, MATH-500 96.2, HTTP GSM8K 96.51; HumanEval at 32k, 4 orders (153/159, 155/155, 156/154, 153/158): mean
-1.37, bounds -3.30 to +0.56, pass; the 68 long prompts, 4 orders (60/60, 67/61, 61/62, 60/58): mean +2.57, bounds
-1.16 to +6.30, pass. Recorded in the setting (gate "passed", gate_facts with every session). Its scored load (window
from 03:17:36) decides the throughput half.

## release-launch: its gate passed (2026-12-04, the -1.0 rule)

Every check on its own serving config (engine 5d0c4f62): GSM8K 96.74 (vLLM 96.29), MATH-500 95.8 (95.6), HTTP GSM8K
96.74; HumanEval at 32k, 4 paired orders: pass (mean -0.91, bounds -1.87 to +0.04); the 68 long prompts, 4 paired
orders (62/60, 64/61, 59/62, 60/58): mean +1.47, bounds -1.79 to +4.73, pass. Recorded in the setting (gate "passed",
gate_facts with every session). Its scored load (from 00:41:10) decides the throughput half.
