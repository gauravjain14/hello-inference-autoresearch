# The fixed benchmark

Owner of this file: the verifier (lead's handover, 2026-12-03 12:03). Based on docs/researcher_spec.md, which wins over
this file. The code reads its settings from the table below (arc/fixed_benchmark.py) and refuses any run that differs.

All InferenceX paths are under `third_party/InferenceX/inferencex-e2e/` (commit b4e8310). Harness paths are under
`third_party/agentx-harness/` (commit 18015a2). The installed harness, agentx-harness 1.0.14, has the same rules file byte
for byte (checked on Modal, 2026-12-03 12:01).

## Two named benchmarks, never shown as one

| Name | What it is | Used for |
| --- | --- | --- |
| **The fixed benchmark** | InferenceX AgentX exactly as InferenceX runs it. DeepSeek throughput uses the golden acceptance length 3.51 | Every speed comparison with vLLM and with InferenceX's published numbers |
| **v0 metrics** | The same harness, trace, time and loads, with speculative decoding off. Prefix caching stays on (see below) | The v0 stage only. Never compared with the fixed benchmark |

**Why v0 metrics keep prefix caching on (lead's decision, 2026-12-03, from a measured run).** With prefix caching off, the
harness's own warm-up could not finish. Run inkling-2-mini-h200x1-1203-121212 (lane-v0's checkout,
autoresearch-claude-v0/runs/), our engine on Inkling-2-Mini, 1x H200, prefix cache off, drafter off, 16 users: the warm-up
target is 177 requests (17 primers and 10 per user, harness log). After 5,461.7 s, 90 had returned, about one every 60.7 s,
and the load was stopped at 5,700 s with no measured request ("load_overran", ledger/points.jsonl). Each warm-up request
replays a long agent conversation, so without the cache every one reads its whole prompt again. With the cache on, the
warm-up on one H200 is still long: vLLM on Inkling-2-Mini at 16 users returned one warm-up request about every 36 s, 151 of
177 after 5,373.5 s (run fixedbench-inkling-2-mini-h200x1-1203, harness log saved as
jobs/fixed-vllm-c16/warmup_progress_from_container.txt; stopped because its time limit could not fit the measured load).
Not shown: our engine with the cache on at this warm-up size, and vLLM with the cache off. Every v0 number says "prefix
cache on, speculative decoding off".

## The fixed benchmark's settings

| Setting | Value | Source |
| --- | --- | --- |
| Harness | agentx-harness 1.0.14, `agentx profile` | infx/bench/agentic/requirements.txt:1 |
| Trace | `semianalysis_cc_traces_weka_062126` | infx/bench/agentic/traces.py:7, 18 (no capped trace for DeepSeek, line 13) |
| Measured time | 3,600 s per load | infx/matrix/validation.py:22; harness inferencex_agentx_mvp.py:46 |
| Loads | 1, 2, 4, 8, 16, 32, 64, 128 users | configs/nvidia-master.yaml:6009 (DeepSeek, 4x H200, vLLM) |
| Warm-up | the harness's default: snapshot primers, then 10 requests per lane (177 at 16 users); no warm-up flag is passed. Its length is not bounded: the 1,800 s grace bounds only the wait for in-flight primers after the warm-up has sent its requests. Measured: DeepSeek on 4x H200 (vLLM) 177 in 203 s; Inkling-2-Mini on 1x H200 (vLLM, prefix cache on) one return per about 36 s, 151 of 177 after 5,373.5 s | harness inferencex_agentx_mvp.py:55-56; infx/bench/agentic/replay.py:61-63; aiperf/config/flags/_converter_profiling.py:80-88 (warmup_grace_period becomes agentic_warmup_grace_period); aiperf/timing/config.py:581-604 (the barrier grace); runs fixedbench-deepseek-v4-1-flash-h200x4-1203 and fixedbench-inkling-2-mini-h200x1-1203 (harness logs) |
| Failed requests | at most 10%, counted on the measured requests only | infx/bench/agentic/run.py:31, 174; infx/results/agentic/validate_agentic_result.py:74 |
| Metric coverage | at least 95% of requests with full metrics | harness inferencex_agentx_mvp.py:39 |
| Random seed | 42, the harness's default | harness inferencex_agentx_mvp.py:53 |
| Trace entries | 393 | harness inferencex_agentx_mvp.py:60 |
| Stop tokens | ignored; the server must honour `ignore_eos` | harness inferencex_agentx_mvp.py:10 |
| Server | a fresh server for every load; one load per server | infx/bench/agentic/run.py:79-87 |
| Not allowed | `--unsafe-override`, the fast switch (1,200 s, 1 warm-up request), any other length, load, trace or flag | infx/bench/agentic/replay.py:24-26, 62-63, 96 |

## Per model

| Model | Hardware | Speculative decoding | Source |
| --- | --- | --- | --- |
| DeepSeek-V4.1-Flash | 4x H200 | DSpark, 5 draft tokens. Speed runs force 3.51 accepted tokens per step (thinking on); accuracy runs verify for real | golden file deepseek-v4.1-flash__dspark__native__probabilistic-block.yaml:23 (thinking off would be 4.07, line 17); infx/srt_slurm/generate.py:42 (thinking on); infx/srt_slurm/synthetic_acceptance.py:256-261, 323 |
| Inkling-2-Mini | 1x H200 | DSpark, 7 draft tokens, real acceptance. No InferenceX config or golden curve names this model | checked 2026-12-03: no file in InferenceX names it |

The lock reads this table (arc/fixed_benchmark.py per_model): the forced length and the draft width. A DeepSeek
fixed-benchmark job, on either engine, is refused before any GPU unless it forces 3.51 accepted tokens per step:

- vLLM through its speculative config, set as InferenceX's build_overrides sets it: rejection_sample_method
  `synthetic`, synthetic_acceptance_length 3.51, 5 draft tokens, adaptive verification off
  (infx/srt_slurm/synthetic_acceptance.py:312-323; is_synthetic, 256-261, turns it on for AgentX throughput runs and off
  for evals). The command the server really ran is checked again after the run.
- Our engine through synthetic_al 3.51. Its worker forces it only after the fidelity, accuracy and timing passes, just
  before the loads (infra/launcher/resin_worker.py:178-189, called at 645), so those checks verify for real. An engine
  that drafted other than 5 tokens fails after the run.

v0 metrics turn speculative decoding off, so nothing is forced there, and a v0 job that forces acceptance is refused.

Both engines run every load on a fresh server. vLLM gets one job per load (arc/fixed_bench_run.py). Our engine runs its
quality checks once, then starts a fresh engine for each load in the same container (infra/launcher/resin_app.py with
loadgen.each_load); a job whose loads shared a server fails.

## The reference's settings for each load (DeepSeek, vLLM, 4x H200)

The reference uses the recipe's own limits for each load, not one setting for all. Recipe:
benchmarks/single_node/srt-slurm-recipes/dsv41flash/vllm/h200-fp4-mtp/agentic.yaml, image vllm/vllm-openai:v0.33.0
(configs/nvidia-master.yaml:5990).

| Load | Requests at once (max-num-seqs) | Graph size (max-cudagraph-capture-size) | Tokens per step | Recipe line |
| --- | --- | --- | --- | --- |
| 1 | 16 | 64 | 4,096 | 136 |
| 2 | 16 | 64 | 4,096 | 148 |
| 4 | 16 | 64 | 4,096 | 160 |
| 8 | 16 | 64 | 4,096 | 172 |
| 16 | 32 | 128 | 4,096 | 184 |
| 32 | 64 | 256 | 4,096 | 196 |
| 64 | 128 | 512 | 4,096 | 208 |
| 128 | 256 | 512 | 4,096 | 220 |

Same for every load: TP4, context 1,048,576, Engram on the CPU, DSpark 5 with block verification, prefix caching on (vLLM's
default; the recipe does not turn it off), start-up limit 7,200 s. Recipe lines 31, 34, 35 and 43, and tensor-parallel-size
4 in every load's block (line 140 and on). Note: third_party/ is not in git; these paths are in the main checkout.

## Reported for every load, ours and the reference's, on the same settings

TTFT p50 and p90, ITL p50 and p90, interactivity p50 and p90, total and output tokens per second per GPU, prefix cache hit
rate, acceptance length, requests finished and failed, and the harness's own validity mark. A number the harness or the
server does not give is shown as "not measured", never left out.

Order of loads: 16, 1, 64, then the rest. A load that can't be run says why, measured.

## Quality

At most 1.0 point below vLLM on the same questions; higher has no limit; one run, no rerun of a pass (the owner's rule;
the owner, 2026-12-04 01:54: "let's loosen the error to -1%. -0.5% is too tight." From 2026-12-03 until then: 0.5 points).

Benchmarks where one question is worth more than 0.5 points (the 68 long prompts: 1.47 points; HumanEval at 164: 0.61) are
judged by paired question orders instead (decided by the lead on the owner's delegation, 2026-12-04; infra/bench/order_gate.py):
ours and vLLM each answer the same questions in the same orders (order 0: the suite's own; k >= 1: `--order-seed k`), and per
order D_k = ours_k - vLLM_k in points. A **loss** only if the one-sided 90% upper bound of mean(D) is below -1.0 point
(-0.5 until the owner's word of 2026-12-04 01:54);
otherwise a **pass**. At least 4 orders on each side; settled when the lower bound is at -1.0 or above, or at 10 orders (while
the bounds straddle -1.0, run more orders). Our sessions count only on the setting's own serving config, read back key by key
(config_check). GSM8K and MATH-500 (one question under 0.5 points) keep the one-run rule above.

Why: on the long prompts a run's score is 68 minus the replies that run past the 32,768-token limit, and which replies run
away re-rolls with any change of numerics, including the order questions arrive in. The same setting on the same engine
passed (61) or failed (57) by order alone, so one run within a question of the line decided nothing
(docs/inkling_variants.md; KB quality/long-prompt-suites/output-limit-hits-decide-the-score).
