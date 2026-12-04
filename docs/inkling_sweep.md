# Inkling-2-Mini, the full AgentX user sweep (the owner, 2026-12-04 05:05)

"please don't tell me you optimized the kernels only for a fixed set of users". No kernel is tuned to 16 users, but the
launch claim (release-farfa-fsl, record 28: 12,622.5 total tok/s per GPU against vLLM's 10,585.1, record 11) is measured
at 16 users only. This runs every load the official sweep defines: 1, 2, 4, 8, 16, 32, 64, 128 users
(third_party/InferenceX/inferencex-e2e/configs/nvidia-master.yaml:6009, the list docs/benchmark_fixed.md cites; Inkling
has no line of its own there). Ours: release-farfa-fsl on 9fe0d6a7 (the launched engine: d968946a + the FA4 page-table
guard, bit-identical, runs/bench-1203/fsl-guard-identity.json). vLLM: record 11's image
(vllm/vllm-openai:nightly@sha256:206f2424...) and arguments (DSpark, 7 draft tokens, probabilistic), from arc's
REF_IMAGES/BAR_ARGS, unchanged on main. 16 users: records 28 and 11 (no new run). Run fixedbench-inkling-2-mini-h200x1-
sweep1204, extremes first: 1, then 128, then 64, 32, 8, 4, 2.

## Predictions per load (written before any run), from what is measured

Measured at 16 users: ours 12,622.5 / vLLM 10,585.1; acceptance length 2.671 / 3.051 (vLLM's drafter keeps 14% more
tokens per verify); prompt reading per 8,192-token step 301.8 / 341.8 ms busy at KV 24,576 and 386.1 / 675.2 ms at
90,112 (S-step-4); our decode step at batch 16, 512-token context: 18.9 ms median (D-step-1, fsl switches); retractions
53 (re-read 7.25M tokens, 16% of prefill compute), vLLM's preemptions not exported. Not measured: either engine's decode
step at batch 1-4, vLLM's decode step at any batch.

| Users | Predicted ours / vLLM (total tok/s per GPU) | Why | Wrong if |
|---|---|---|---|
| 1 | 0.85-1.15 | one conversation: its prefix stays cached, so prompt reading is short and decode dominates; vLLM keeps 14% more tokens per verify, our step time at batch 1 is not measured | under 0.85 |
| 2, 4 | 0.95-1.25 | decode still large; reading a returning turn's new tokens at depth starts to count (ours 1.1-1.7x faster per step) | under 0.9 |
| 8 | 1.05-1.30 | prompt reading at depth is the larger share | under 1.0 |
| 16 | 1.192 (measured) | | |
| 32 | 1.05-1.30 | reading still ours; retractions grow with the pool shared by more conversations | under 1.0 |
| 64 | 0.90-1.25 | retractions replay whole histories (no restore in this setting) while vLLM re-finds a preempted request's blocks in its prefix cache | under 0.85 |
| 128 | 0.80-1.20 | retractions dominate; the pool (about 2.0M tokens, equal on both) holds a fraction of 128 conversations | under 0.8 |

Each point is reported as it lands (total and output tok/s per GPU, interactivity, TTFT, ITL, against vLLM). A point that
loses is reported at once with its measured cause (arc.sched_account against the same engine at 16 users, and the
server counters against vLLM's).

## Update before its runs (the lead, 2026-12-04): the sweep measures what ships, release-farfa-fsl-tier

fsl-tier passed its gate and measured 13,929.6 total tok/s per GPU at 16 users (record 30, 1.316x vLLM) and becomes
the launch release. Its points (1, 2, 4, 8, 32, 64, 128 users) run on its measured engine (284bcaba; the clean
checkout is 682a5a26, the same engine tree with the launcher's startup watchdog). fsl's 1-user load (already running)
stays as a comparison; vLLM's points stay. fsl-tier adds to fsl: the 100 GB host tier (write_through), the retraction
restore (running victims only in 284bcaba), the block-176 tuning table and the paired activation pass (-5.6% prefill
seconds per computed token, measured). At 16 users the tier served 7.62M tokens from host and the restore 0.89M of
11.32M dropped; retractions 174 (141 waiting holders).

| Users | Predicted fsl-tier / vLLM | Why | Wrong if |
|---|---|---|---|
| 1 | 0.85-1.20 | as fsl (decode and acceptance), plus host hits on a returning conversation evicted from the device (rare at one user) | under 0.85 |
| 2, 4 | 0.95-1.30 | as fsl, the expert levers' -5.6% per prefill token | under 0.9 |
| 8 | 1.05-1.35 | prompt reading at depth; host hits begin to matter | under 1.0 |
| 16 | 1.316 (measured) | | |
| 32 | 1.10-1.40 | the host tier keeps returning conversations that the device pool cannot | under 1.0 |
| 64 | 0.95-1.35 | retractions grow; host hits and the restore offset part of the replays (the restore misses the waiting holders in this engine) | under 0.9 |
| 128 | 0.85-1.30 | retractions dominate; the host tier (100 GB, about 3M tokens of global KV) holds more conversations than the device | under 0.85 |

## The GPU plan (the lead, 2026-12-04 05:56)

Both owner asks need GPUs: AgentX at least vLLM's through 32 users, and DeepSeek progressing through the app (a fresh
run that needs 4 GPUs at once). As GPUs free from about 06:11 (the 1-user loads end), the order is: (1) the blind run's
remeasure2 (lease want b0a83ef429b0), (2) the 8-user pair (fsl-tier, vLLM), (3) the fresh DeepSeek run's 4-GPU want,
(4) the 32-user pair. The 64- and 128-user loads wait at lane class. Carried out by the requeue script
(arc-sweep-requeue4): the 8-user pair is posted once b0a83ef429b0 acquires, the 32-user pair once the DeepSeek want
(named by the lead) acquires. Every hold and re-post is in the loads' driver logs and the fixed-benchmark ledger
(load_stopped with its reason).
