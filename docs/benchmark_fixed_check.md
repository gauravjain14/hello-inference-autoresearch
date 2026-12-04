# Check of the fixed benchmark and of the product against the owner's specification

Written by the independent verifier, 2026-12-03, from code only. No GPU used. Commits: main 5dd7aef, InferenceX b4e8310,
harness source 18015a2. The installed harness (agentx-harness 1.0.14) has the same AgentX rules file, byte for byte.

## Part 1: where the product does not match the specification

| # | What the specification says | What the code does | File and line |
| --- | --- | --- | --- |
| 1 | One fixed benchmark, no short modes | The default mode is "fast": 1,200 s and 1 warm-up request per lane | arc/spec.py:128, 219; arc/app_api.py:492 |
| 2 | No changed settings | Length, loads and mode are fields anyone can set; under 900 s the harness is started with `--unsafe-override` | arc/spec.py:128-130; infra/launcher/loadgen.py:64-72; infra/launcher/job.py:308, 400 |
| 3 | A lock that refuses other settings | There is none. Nothing in arc, infra or web mentions benchmark_fixed or researcher_spec | search of the code, no match |
| 4 | The harness's own validity mark | The code makes its own rule: more than 1% failed requests is invalid, and says "InferenceX allows 1%". InferenceX allows 10% | infra/launcher/points.py:208-210; harness inferencex_agentx_mvp.py (failed_request_threshold 0.10); InferenceX infx/bench/agentic/run.py (FAILED_REQUEST_THRESHOLD "0.10") |
| 5 | One server per load | All loads run one after another on one server. InferenceX refuses this: a fresh server for each load | infra/launcher/vllm_app.py:497-520; infra/launcher/resin_app.py:763-774; InferenceX run.py `_require_single_point` |
| 6 | The reference on the standard settings | One setting for every load: at most max(16, 2 x the largest load) requests. The recipe has its own limit for every load | infra/launcher/vllm_app.py:497; InferenceX agentic.yaml override_tp4_c1 to c128 |
| 7 | TTFT, ITL, interactivity, cache hit rate, acceptance length, requests failed, for each load | ITL, cache hit rate and acceptance length are never in a point. (Correction, 12:20: I first wrote that our engine runs without the server's metrics. That is wrong: with no `--server-metrics` flag the harness still reads the server's /metrics. Run lane-i-qual-r1's export holds Resin's counters) | infra/launcher/points.py:172-182; arc/agentx_metrics.py |
| 8 | v0 without prefix caching and speculative decoding | The reference starts with prefix caching on. Our engine's default is prefix cache on and the preset's drafter on | infra/launcher/vllm_app.py:497; infra/launcher/resin_app.py:196 |
| 9 | DeepSeek throughput with 3.51 accepted tokens | Our engine can force it (resin_worker.py:148). The vLLM job has no code that sets it; it depends on a recipe text passed in | infra/launcher/vllm_app.py (no match for synthetic or golden) |
| 10 | Stages v0, v0.5, v1, v2, v3, v4 | The phases are plan, feasibility, weights, hardware, reference, calibration, engine, accounting, winner, loop, release, report. No phase is named after a stage, and I found no gate tied to one | arc/spec.py:60 |
| 11 | Profile every scenario: full batch, one user, short and long context, data type | Only decode at batch 1 and at the top load, and one prompt chunk | infra/launcher/resin_worker.py:587-597 |
| 12 | The best profiler, nsys and ncu included | The product's own profile uses the torch profiler. nsys and ncu appear only in kernel jobs | infra/launcher/resin_worker.py:277; arc/kar_spool/backend.py:26 |
| 13 | Kernels seen correctly | The code has a flag for when kernels inside a graph can't be seen. In the Inkling run of 2026-12-02 it was false and the list was empty (GPU time 0) | infra/launcher/resin_worker.py:287; runs/lane-i-qual-r1-1202-172208/result.json |
| 14 | Every axis of parallelism, also over PCIe nodes | Pipeline parallelism is always 1. Sizes are powers of two, or 72. I found no PCIe layout and no separate wide or deep expert split | arc/planner/api.py:86, 91, 93; arc/planner/search.py:35-36, 43-49 |
| 15 | Profiling and kernel tests are not benchmarks | The settings search picks settings from short points of the benchmark | arc/orchestrator.py:1538-1552; arc/config_search.py:7 |

## What is fixed on branch lane-fixed-bench (each with a test)

| # | Fix |
| --- | --- |
| 1, 2, 3 | The default mode is the standard one (3,600 s). arc/fixed_benchmark.py reads the settings from docs/benchmark_fixed.md and refuses any other run, load or command, before the job starts and again on the command that ran |
| 4 | Validity is the harness's own rule, read from aiperf's totals as InferenceX reads them: at most 10% failed |
| 5 | A standard-mode run's reference step runs one job per load, so every load gets a fresh server; a job with several standard loads is refused |
| 6 | The reference gets the InferenceX recipe's limits for each load (DeepSeek) |
| 7 | Every point has ITL p50 and p90, TTFT p50 and p90, interactivity p50 and p90, output tokens per second per GPU, cache hit rate and acceptance length (from the server's own counters, or "not measured"), requests finished and failed |

## What is fixed on branch lane-engine-lock (each with a test, arc/tests/test_engine_lock.py)

| # | Fix |
| --- | --- |
| 3, 5 | Our engine's job is held to the same lock, before anything starts and on the command each load ran. It runs its quality checks once, then starts a fresh engine for each standard-mode load in the same container; a job whose loads shared a server fails |
| 8 | Lead's decision: v0 metrics keep prefix caching on (the harness's warm-up could not finish without it; benchmark_fixed.md). vLLM's v0 reference turns speculative decoding off (reference_server). Our engine's v0 settings (drafter off) come from the v0 agent's branch lane-v0-next, not this one; here a v0 job that forces acceptance is refused |
| 9 | Both engines force DeepSeek's 3.51 from the file's per-model row: vLLM through the speculative config as InferenceX's build_overrides sets it (synthetic_acceptance.py:312-323), our engine through synthetic_al, forced after its quality passes. Any other length, or none, is refused before any GPU |

Still open: items 10 to 15.

Not checked yet: the release and live code, the web pages, and the planner's predictions against measured runs.

## Part 2: where benchmark_fixed.md is wrong or leaves something out

| # | In the file | What I found |
| --- | --- | --- |
| A | Source `infx/bench/agentic/replay.py`, `configs/nvidia-master.yaml` | Both paths need `inferencex-e2e/` in front (third_party/InferenceX/inferencex-e2e/...) |
| B | 3.51 from perf-changelog.yaml | That line is about another machine (AMD MI355X, line 8931). The right sources are the golden file (3.51 = 5 draft tokens, thinking on; thinking off is 4.07) and infx/srt_slurm/synthetic_acceptance.py. The H200 recipe's own comment agrees |
| C | Not in the file | The harness's rules: at most 10% failed requests, at least 95% of requests with full metrics, warm-up 10 requests per lane with 1,800 s grace, random seed 42, 393 traces, stop tokens ignored |
| D | Not in the file | A fresh server for every load |
| E | Not in the file | The recipe's limits for each load (requests at once, graph size). The reference must use them |
| F | Loads 1 to 128 | Right for vLLM on 4 GPUs. SGLang's own list on this hardware stops at 16 |
| G | v0 without speculative decoding, and DeepSeek at 3.51 accepted tokens | Both can't hold for one run. They are two runs, v0 and the final throughput |
| H | Inkling is not in InferenceX's configs | Confirmed: no file in the repository names it |
| I | 3,600 s per load, 8 loads, both engines, both models | About 1.2 hours per load with warm-up. By the bills, 4 GPUs cost about $22 an hour, so one DeepSeek engine needs about $210 for 8 loads. Please decide the budget |

## Part 3: my own work that does not count

My Inkling speed runs on 2026-12-03 used 600 s, one warm-up request and `--unsafe-override`. The specification forbids all
three. They are not the fixed benchmark. My scorecard also called them "not valid by the 1% rule", which is wrong: that rule
is our product's. By the 10% rule the vLLM failures (1 of 43, 1 of 54) would not fail the run, but the runs are still short.
