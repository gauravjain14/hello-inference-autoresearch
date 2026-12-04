# Time accounting: DeepSeek-V4.1-Flash on 4x H200 (stage 2a, lane A)

Form (stopping rule, PLAN.md 2026-12-01): every row is **phase, measured, floor, gap, owner**. The run stops only when
every phase sits at its measured floor in every load regime and every lever is closed. Owners: K = lane K (kernels),
M = lane M (decode structure, glue, runtime), A = lane A (measurement, scheduling, KV, mesh, integration).

Engine: Resin on `main` with the stage-1 Hopper stand-ins, ADP4 x EP4, DSpark 5 (AgentX: golden synthetic AL 3.51 on
real drafts), Engram on the host, context bound 1,048,576, prefill chunk 2,048, `swa_replay_mode=off`, prefix cache on,
session-affine routing across the 4 attention-DP ranks, decode in full CUDA graphs, prefill in breakable graphs.

## 1. Serving regime (AgentX, measured)

Scored point c16, fast mode (`20261201-234407-agentx`, tap off, `arc.agentx_metrics`), against vLLM TP4 fast c16:

| | ours | vLLM TP4 (fast) | gap |
| --- | --- | --- | --- |
| tok/s/GPU | 1,530 | 17,957 | 11.7x |
| p90 interactivity (tok/s/user) | 0.93 | 97.3 | 105x |
| p90 TTFT | 29.96 s | 1.22 s | 24.6x |
| requests completed in the 1,200 s window | 65 | 615 | |
| requests in flight (mean / p90) | 10.6 / 15 | 3.6 / 8 | |
| decoding streams (mean) | 9.5 | 3.1 | |
| prompt tokens served from the prefix cache | 85.3% (13 of 65 requests cold) | (not reported) | |
| ITL p50 / p90 | 25.0 ms / 1,075 ms | 5.5 ms / 10.3 ms | |

Scored point c1 (same run): **3,852 tok/s/GPU, p90 interactivity 76.8 tok/s/user, p90 TTFT 3.14 s** (72 requests,
ISL p50 334 k, ITL p50/p90 12.2/13.0 ms, TTFT p50/p99 1.46/9.4 s); vLLM TP4 c1 is 5.6 k at 312 tok/s/user. The two
1-per-lane warmup prompts (314 k tokens each, cold) took 137 s each: 2.3 k tok/s for one request on one rank.
The sweep stopped after c1 (lead, 2026-12-02): c64 and c128 of the stage-1 engine wait for the prefill and
scheduling fixes.

After gate batch 1 (merged `main` 22dad08: lane M decode glue fusions + K1 interim kernel), scored c16 fast:
**1,855 tok/s/GPU (+21%), p90 interactivity 0.98, p90 TTFT 25.1 s**; quiet-decode ITL median 9.1 ms (from 13.3 ms,
-31%), prefix hits 88.2% of prompt tokens (11 of 67 requests cold). The serving regime is unchanged: cold prefill and
the lockstep stalls still set p90 ITL (1,021 ms) and TTFT.

Variant window on merged `main` (2026-12-02), scored c16 fast, tap off:

| config | tok/s/GPU | p90 tok/s/user | p90 TTFT | in flight (mean) | verdict |
| --- | --- | --- | --- | --- | --- |
| default (max_batch_tokens 131,072) | 1,855 | 0.98 | 25.1 s | 11.6 | baseline |
| max_batch_tokens 8,192 | 1,222 | 0.84 | 30.5 s | 4.6 | rejected |
| max_batch_tokens 4,096 | stopped (predictable) | | | | rejected |
| bounded SWA replay (compact, 140) | failed: CUDA launch failure in eager prefill on a rank whose short row had finished while others prefilled 8k/32k rows | | | | rejected until fixed |
| gate batch 3 default (vLLM prefill attention, FP4 index; replay off; `gate/batch3@ed7d307`) | 1,955 | 1.08 | 18.7 s | | accepted (gate-batch3) |
| **bounded SWA replay (compact, 140), host tier off, on post-batch-3 `main` (cd1953e)** | **7,582** | **9.36** | **7.5 s** | | 3.9x batch 3; default decision pending fid2 |
| bounded SWA replay (compact, 140) after becb90f, **with the host prefix tier on** (128 GiB/rank, write-through) | **5,085** | **2.63** | **10.3 s** | | 2.7x; attribution open (below) |

Replay 140 + host tier (2026-12-02 09:28, `20261202-092758-agentx`, engine lane-a-host-tier@7fd8c88 = main 6127d11
plus the `DistributedWorker` storage export): 190 requests completed in the 1,200 s window (67 before), 148 k output
tokens (47.8 k), ITL p50 / p90 / p99 55 ms / 0.38 s / 0.84 s (16 ms / 1.02 s / 42 s), ~93% of input tokens cached
(23.0 M of 24.7 M). The multi-second decode stalls are gone; p50 ITL rose because about 3x more requests are in
flight. The replay gate passed on fidelity and GSM8K (gate_done `gate-replay140-rerun`). Attribution between replay
and the tier is open: Resin's `cached_tokens_total` hard-coded `cache_source="device"`, so host restores during
serving are not visible (fix on `lane-a/host-cached-metric`). A replay-only c16 on the post-batch-3 `main` comes next
(lead, approved), then the new host-tier check, then a tier + replay c16.

Replay-only c16 on the post-batch-3 engine (2026-12-02 13:29, ap-iUTWkXeb3hQgpzj859ofvK): **7,582 / 9.36 / 7.5 s**,
278 requests, ITL p50 / p90 / p99 30 ms / 107 ms / 0.96 s. Like for like: replay vs no
replay on the batch-3 engine, 7,582 vs 1,955. **Correction (2026-12-02): the tier + replay point (5,085) ran on the batch-1
engine, so 7,582 vs 5,085 mixes engines and says nothing about the tier; the host tier is unmeasured on equal engines.**
The tier run's restores were also hidden by a reporting artifact, since fixed on the metric branch.

The cap lowers prefill throughput (fewer requests complete; TTFT p50 2.3 s but p90 30.5 s) and does not remove the
stall: every rank still waits on each prefill chunk because Resin votes one phase for all DP ranks. ITL p90 stays
about 1.2 s. The cap helps only after lane M's L2 mixed / DP-decoupled step.

What the per-request records (`profile_export.jsonl`) show:
* **Cold prefill is the first wall.** The 1-request-per-lane warmup is 17 cold prompts, 3.52 M tokens; their last first
  token came at 725 s: 4.85 k tok/s in total, 1.2 k tok/s per rank, ~500 tok/s per request. vLLM TP4 served the
  same 17 prompts (3.52 M tokens) in 103 s: 34.1 k tok/s, **7.0x** ours. Our warmup alone used the whole 1,200 s
  fast-mode window before profiling began.
* **Decode at one stream is 12x its floor.** c1's ITL of 12.2 ms at AL ~3.5 is a ~43 ms DSpark step against a
  3.6 ms floor; lane M's truncated-model bench (1x H200, 4 layers) puts 51% of busy time in the K3 TileLang GEMM.
* **Quiet decode is 2.4x slower than vLLM's.** Requests with no cold prefill in flight see a median ITL of 13.3 ms
  (≈75 tok/s/user, ≈46 ms per DSpark step at AL ~3.5) against vLLM's 5.1-5.5 ms.
* **Prefill stalls decode on every rank.** When cold sessions arrive (t ≈ 1,500 s) ITL jumps to 0.5-7 s per token.
  Under ADP4 x EP4 all four ranks step in lockstep (EP all-to-all plus the per-step collective votes), so one rank's
  2,048-token prefill chunk holds every rank's decode for the chunk's duration.
* **Think time sets the active batch.** vLLM's official c16 run (3,600 s) keeps 3.98 requests in flight on average
  (p90 8) and 3.65 decoding; nominal c16 is a ~4-stream latency regime. Ours holds 10.6 because requests are slow.

## 2. Decode step (timeline run): PENDING

## 3. Prefill chunk at ~100 k context (timeline run): PENDING

## 4. AgentX-regime diagnostic run (tap on): PENDING (queued after batched gate 1)

One fast AgentX point at c16 (600 s) on the integrated engine with every instrument on and nothing scored:
* lane D's step tap on each rank, plus lane A's DeepSeek expert counter (gate forward hook, graph padding masked),
  streamed to the board through the `arc-io-bridge` tunnel;
* `steps_rank<r>.jsonl`: every BatchPlan at dispatch (phase, sequence ids, query rows, prefill context and end);
* `resin_requests.jsonl` (`RESIN_REQUEST_LOG`, the request-id change): admit and finish per request with the engine
  request id, `X-Request-Id`, cached tokens, HTTP-enqueue-to-admission time and TTFT;
* inference-observe's proxy in front of ours (request lifecycle events), and cumulative expert counts per minute.
`infra/h200/serving_timeline.py` turns these into: TTFT = queueing (render + admission) + scheduler wait + prefill
compute, with prefix-cache hits per request (the host DRAM tier is off in this engine, so host-tier hits are zero by
construction); the share of wall time and of decode steps that prefill chunks block under the 4-rank lockstep; and
per-chunk prefill time against context (8 k / 32 k / 114 k).

## 5. Ranked gaps (preliminary, 2026-12-02 01:45; from the scored points' per-request records, lane M's 1x bench and
the floors; the diagnostic AgentX run and the timeline replace the inferred rows with measurements)

| # | phase / mechanism | measured | floor / reference | gap | owner |
| --- | --- | --- | --- | --- | --- |
| 1 | cold prefill throughput (17 cold AgentX prompts, 3.52 M tokens) | 4.85 k tok/s total (1.2 k/rank) | vLLM TP4 34.1 k tok/s on the same prompts | 7.0x | K (K1 prefill re-gathers the compressed history every chunk; K2 indexer prefill), M (prefill glue) |
| 2 | decode stalled behind prefill chunks (4-rank lockstep) | ITL p90 1,075 ms at c16; 0.5-7 s per token while cold sessions prefill. The scheduler's token budget per step is max_batch x chunk = 64 x 2,048 = 131,072, so one step can carry dozens of prefill chunks, and Resin votes one phase for all DP ranks | vLLM ITL p90 10.3 ms | ~100x on p90 interactivity | M (DP-decoupled step, decode priority, prefill budget, mixed batches), A (max_batch_tokens 4,096 / 8,192 measured next window; admission) |
| 3 | prefill work per prompt token: full 40-layer prefill (`swa_replay_mode=off`) | layers 21-39 run on every prompt token | reference (vLLM) runs layers 21-39 on the last 128 tokens only | ~45% of prefill FLOPs avoidable | A (enable bounded replay: Resin needs >= 134 tokens at K=5; KL-check against vLLM's 128) |
| 4 | decode step at one stream | ~43 ms per DSpark step (c1 ITL 12.2 ms at AL ~3.5) | 3.6 ms bandwidth floor | 12x | K (K3 TileLang GEMM is 51% of busy on lane M's bench, K4 ~25%), M (glue: -31% from `2b7eb02`) |
| 5 | warm-turn TTFT (99% prefix hits, 2-6 k new tokens on 300 k contexts) | c1 TTFT p50 1.46 s, p90 3.1 s (ISL p50 334 k) | vLLM c16 TTFT p50 0.26 s on ISL p50 108 k (no c1 reference yet; not like for like) | to measure | K (per-chunk attention/indexer cost grows with context) |
| 6 | cold sessions on a rank (no cross-rank or host-tier prefix reuse) | 13 of 65 requests cold at c16; host tier off | prefix reuse across ranks / host DRAM (<= 3 TB) | (measured in the diagnostic run) | A (host-DRAM tier, session-affine routing + KV migration) |
| 7 | dense weights replicated per attention-DP rank | 12 GB read per rank per step | 2.2 ms of the 3.6 ms c1 floor | mesh-level | A (mesh per concurrency), K (expert TP kernel) |
| 8 | EP all-to-all and driver votes every step | (timeline) | 0 on the critical path | | M |
| 9 | requests in flight inflate (slow service) | 10.6 in flight at c16 vs 3.6-4.0 for vLLM | think time sets ~4 | follows from 1-2 | (consequence) |
| 10 | host per step (Python driver, tokenization of 142 k-token prompts) | (timeline; lane M: hidden at batch 1 on 1 GPU) | 0 | | M |

## Method

`infra/h200/arc_v41_harness.py::run_timeline` (launcher `python -m infra.h200.launch timeline`), table builder
`infra/h200/time_table.py`, serving census `infra/h200/active_streams.py`, floors `infra/h200/floors.py`:
* Prefill: one 2,048-token chunk ending near 100 k context, under `torch.profiler` (CPU + CUDA).
* Decode, per active-request count (1, 4, 16 total over 4 ranks; contexts 100 k): 20 steps with the Engine's
  overlap on (wall per step), 20 with it off (wall and the DSpark graph's phase events: draft / verify / commit and
  sampling), 3 under `torch.profiler` (kernel census by class; busy = union of kernel intervals; gaps = span - busy).
* Votes: every `DistributedWorker._vote` (`work`, `phase`, `prepare`) is timed.
* Floors: checkpoint bytes (FP8 `wo_a`, not the BF16 stand-in) at 4.8 TB/s; decode is bandwidth-bound at these
  batches. They assume every listed request decodes in the step.
* The inference-observe step tap is on in timeline runs (lane D measured < 1.5% cost); the expert counter is off
  while kernels are timed.

## Floors (per DP rank, per decode step, context 100 k, K=5, AL 3.51)

| active requests (total) | rows/rank | dense weights | routed experts | floor | floor tok/s/user |
| --- | --- | --- | --- | --- | --- |
| 1 | 1 | 2.20 ms | 1.39 ms | **3.63 ms** | 968 |
| 16 | 4 | 2.20 ms | 12.0 ms | **14.4 ms** | 244 |
| 64 | 16 | 2.20 ms | 15.4 ms | **18.2 ms** | 193 |
| 128 | 32 | 2.20 ms | 15.4 ms | **18.8 ms** | 187 |

* With attention DP every rank reads the full dense weights every step (two BF16 vocab heads are 2.6 GB of it).
* From ~16 active requests a K=5 verify block touches nearly every expert in every layer, so the expert stream
  saturates at the full shard per rank and throughput per GPU then scales with batch.
