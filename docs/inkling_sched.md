# Inkling-2-Mini's sched lane: the app's model, its predictions, and the lever order (written before any GPU run of it)

Owner: the Inkling sched lane (agent working for the lead), branch lane-inkling-sched (off lane-inkling-v2 33e1117c).
docs/researcher_spec.md wins over this file. The lead's decisions (2026-12-03 ~17:55): no GPU for a policy until release
and vLLM at 16 users land on the fixed benchmark; build the CPU parts now, with KV capacity and eviction in the
simulation; the first lever is chosen by those two measured loads (hit rate, KV pool, the share of reply stalls caused by
re-reads of evicted prompts): KV first if our hit rate is under 0.9 or materially under vLLM's, else mixed steps.

## What is measured

| Fact | Value | Record |
|---|---|---|
| Resin's scheduler | prefill first: an admitted prompt runs before any reply | engine/resin/crates/resin-core/src/scheduler.rs:83 |
| Mixed steps for Inkling | not declared by the runner (only DeepSeek's runner has them) | resin_models_cuda/inkling2/cuda.py:375 |
| M1: 4 replies while one 100k prompt is read | 12 steps, 10.91 s of prefill, 0 s of decode, 0 verify rows: no reply token for the whole read | run 151156, profile/C/M1.json |
| P2: one 8,192-token chunk | 587 / 930 / 1,276 ms at depth 16k / 49k / 82k | profile/B/P2.json |
| D4: 19 users x 100k | 68.5 ms per step (22.7 ms of it host idle, run 1) | profile/A/D4.json |
| KV pool (release) | 2,025,540 tokens: 2,545 free parents x 795.9 tokens per parent | D4's fit note (19 of 32 requests of 102,048 tokens fit) |
| AgentX at 16 users (vLLM DeepSeek, its tokenizer) | prompts mean 152k, outputs mean 976; new tokens per turn p50 555, mean 2,073; live conversations hold 3.55M tokens on average | data/calib/20261201-214625-agentx-c16/profile_export.jsonl, `python -m arc.sched_load` |
| DeepSeek on Resin (lane M, c16, truncated model) | prefill-first 100 / 1.53 s / 60,078; interleave1 b2048 64.3 / 4.44 s / 61,872; interleave2 b4096 73.5 / 2.06 s / 63,274; burst8 b8192 45.6 / 7.07 s / 53,820; burst32 b8192 108.2 / 18.2 s / 50,600 (p90 interactivity / p90 TTFT / tok/s/GPU) | runs/dsv41-h200/ledger/lane_m.jsonl, agentx_scheduling_diagnosis |

## The model (arc/sched_v1.py, arc/sched_sim.py, arc/sched_load.py)

- Step table from v1: prefill = 9.63 ms + tokens x (0.0442 ms + 1.28e-6 ms x (depth + tokens/2)), within 0.1% of P1 and
  P2's three windows; decode = 7.72 ms + 0.638 ms x users + 2.56e-5 ms x context tokens, within 8% of D1-D4 (D2 is the
  8% one). Acceptance is not taken from v1 (its prompts are repeated text); the simulation takes it as an input.
- Simulation: 16 lanes replay the AgentX trace closed-loop (the trace's own gaps between turns); each conversation's
  prompt KV stays cached until LRU eviction cuts it (Resin's prefix cache is LRU over whole snapshots,
  resources/prefix.rs:389); an optional host tier keeps evicted tokens and reloads them at 50 GB/s; policies
  prefill_first, turns(k, budget), mixed(budget, split or fused); AgentX's warm-up and one-hour window; each reply stall
  charged to the prompt tokens that caused it.
- What it shows on its own (tests): with prefill first every reply stops for the whole read (M1's fact); turns and mixed
  steps move the long prompt's TTFT, not the replies' mean ITL (the fluid argument: a reply's mean ITL is its decode
  time over its tokens, and the GPU time other prompts take inside its window is the same whichever step order they
  run in); a pool smaller than the live conversations loses the cache and stalls become re-reads.

Not reproduced: DeepSeek lane M's numbers. No v1 step table exists for the truncated model it ran; with an assumed one the
simulation gets the direction (turns raise TTFT, mean ITL barely moves) but not the values (its TTFT 78 s against 1.5 s).
That test waits for a step table of the engine it ran.

## Predictions for release at 16 users, fixed benchmark (simulation, before the measurement)

Inputs: the step table above; the pool of 2,025,540 tokens; the DeepSeek-tokenized trace scaled by 0.8 / 1.0 / 1.2 for
Inkling's tokenizer (not measured); acceptance 1.5 or 3.0 tokens per reply step (not measured on AgentX for Inkling).
Every case: docs/inkling_sched_predictions.json, made by docs/inkling_sched_predict.py on 8e345fd.

| Case | Requests in the hour | TTFT p50 / p90 | ITL p50 / p90 | Interactivity p50 / p90 | tok/s/GPU | Hit rate | Re-read share of stalls |
|---|---|---|---|---|---|---|---|
| release (LRU, pool 2.03M), all six inputs | 17-19 | 430-480 s / 650-1,050 s | 2.5-4.1 s / 5.5-7.0 s | 0.24-0.40 / 0.14-0.18 | 890-1,390 | 0.0 | 0.59-0.99 |
| no eviction (pool unlimited), x1.0 | 575 (acc 1.5) - 1,033 (acc 3.0) | 0.15-0.18 s / 2.1-2.3 s | 22-53 ms / 32-75 ms | 19-46 / 13-31 | 23,500-43,600 | 0.97 | 0.02-0.04 |
| pool x2 (FP8 KV, if quality holds), x1.0 | 435-736 | 0.18-0.20 s / 2.7-2.9 s | 21-57 ms / 35-77 ms | 17-47 / 13-28 | 18,200-30,400 | 0.93-0.96 | 0.56-0.62 |
| mixed steps, budget 2,048, LRU pool | 22-23 | 440-490 s | 83-273 ms | 3.7-12 / 2.1-9.1 | 900-920 | 0.0 | 0.53-0.93 |

What the simulation says, in one line: at 16 users the live conversations (about 3.5M tokens) do not fit the 2.03M-token
pool; LRU evicts exactly the conversation that returns next, so the prefix cache serves almost nothing, every turn
re-reads 100k+ tokens at 0.6-3.3 s per 8,192-token step, and the load collapses into prompt reading. No step policy
fixes that; capacity or retention does.

Wrong if (any one): the measured hit rate is above 0.5 (the collapse is not what happens), or more than 200 requests
finish in the hour, or TTFT p50 is under 60 s. Then the pool or the eviction is not what the simulation assumes, and
the simulation is recalibrated to the measured load before any of its predictions count (arc.sched_load on the load's
artifacts gives the hit rate, the re-read kinds and their share of reply stalls).

My earlier hand prediction to the lead (hit rate 0.70-0.90, p90 TTFT above 20 s) is superseded by this one; both are
kept, and the measurement will say which was wrong.

## The lever order this implies (decided by the measurement, the lead's rule)

1. If the measured hit rate is under 0.9 or well under vLLM's: KV first. Capacity: the KV dtype and pool size against
   vLLM's for the same model on the same GPU (FP8 KV doubles the tokens if the quality rule holds; gmu; the local
   layers' window + chunk - 1 = 9,215 tokens held per request at chunk 8,192); then retention: eviction that keeps the
   live conversations instead of LRU (the cyclic pattern LRU serves worst), and a host tier sized for the live set.
2. Else mixed steps with a depth-aware step budget (Inkling MIXED plans, split mode first).

## 18:40 update: vLLM's pool, the smoke runs the model fails to reproduce, and the KV lever by arithmetic

vLLM's pool for this model on one H200: **2,013,910 tokens, BF16 KV** (kv_cache_dtype auto; runs/bench-1203/
speed-inkling-vllm-c16-1203-033248/server.log, "GPU KV cache size: 2,013,910 tokens"; its 1-user run logged 2,014,960). Ours: 2,025,540, BF16. Capacity is
the same; what differs is eviction (vLLM: LRU over blocks, so a prefix's head survives; Resin: LRU over whole snapshots,
resources/prefix.rs:389) and prompt reading at depth (vLLM's depth term 2.17x smaller: 689k tokens read in 168.5 s against
our 346 s, lane-inkling-next docs/inkling_longread.md).

**The simulation does not reproduce the 600 s smoke runs, so its predictions above do not count.** Measured (fast mode, 600
s): ours c95eb88 21 requests, TTFT p50 0.73 s, p90 167.6 s, 5,055 tok/s/GPU; vLLM 42 requests, 0.66 s, 28.2 s, 11,534.
Simulated (warm-up of 1 per lane, window opening when the warm-up is back, acceptance 2): ours 13-23 requests, TTFT p50
380-720 s, 4,400-6,600 tok/s/GPU; vLLM 25-38 requests, TTFT p50 240-330 s, 8,000-11,900. Throughput and request counts
land near the measurements; the TTFT distribution does not (minutes against under a second at p50). The measured p50 says
most measured requests found their prefix cached; the simulation's admission and pinning (a sent request pins its
conversation; idle conversations are the only eviction candidates; the trace's 639k- and 689k-token first reads, 5-6
minutes each at our depth term, sit in front of everything) is not the engines'. Until it reproduces a measured load, no
number from it is a prediction; tonight's two fixed-benchmark loads are the calibration (arc.sched_load on each).

The KV lever, by arithmetic that does not depend on the simulation:
- Live set: the conversations in flight hold 3.55M tokens on average in the DeepSeek-tokenized trace; Inkling's prompts
  measured 127k tokens a request against DeepSeek's 152k (0.84x), so about 3.0-3.55M. Both pools hold 2.0M: 35-45% of
  the live set must be evicted at any time, whichever engine.
- Retention alone is bounded: keeping a fixed subset of the live conversations whole (Belady's best for a cyclic load)
  hits at most pool / live = 0.57-0.68; LRU over a cyclic load can fall far below that (it evicts the conversation that
  returns next). A retention change cannot reach 0.9.
- Capacity: FP8 KV doubles the pool to about 4.05M, above the live set's mean (1.14-1.35x): most live conversations fit,
  the hit rate goes toward the no-eviction case. It is lossy (the quality rule decides) and needs FP8 KV in Inkling's
  prefill and decode attention. gmu 0.90 -> 0.95 adds about 7 GB, 135k tokens (+6.7%): small.
- Host tier: the overflow (live - pool) is 1.0-1.5M tokens x 53.2 KB = 53-80 GB of host memory; reloading an evicted
  150k-token prefix is 8 GB at the measured 55 GB/s pinned copy rate, about 0.15 s, against about 21 s to read it again on
  release (P2 fit). Not lossy. Needs Resin's prefix storage (lane-a-host-tier, DeepSeek) for Inkling's snapshots.
- So, if tonight's measurement confirms eviction: host tier first (closes the most, no quality risk), FP8 KV second (as
  large, but lossy and kernel work), retention third (cheap, bounded at 0.57-0.68).

Re-read speed (the lead, 18:4x): with 35-45% of the live set out of HBM on both engines, what a re-read costs matters as
much as how often one happens. From the 24-prompt fit (read = a x L + b x L^2; a 0.022 / 0.029 s per 1k tokens, b
0.000880 / 0.000405 s per (1k)^2, ours / vLLM): a 150k-token prefix takes about 23.1 s on ours and 13.5 s on vLLM (1.7x),
a 277k one 73.6 s and 39.1 s (1.9x). Tonight's comparison splits our extra re-read time into the part from re-reading
more tokens (the hit rate) and the part from reading each slower (arc.sched_load --ref: ours - ref = (N_ours - N_ref) x
r_ref + N_ours x (r_ours - r_ref), with N the re-read tokens and r the measured seconds per re-read token). If the two hit
rates come out equal, all of the extra time is reading speed, which is the kernel lane's far loop (attention at depth:
3.8x per call at 99k on lane-inkling-next), not a KV lever.

The host tier is wiring, not engine work (read 18:5x): Resin's Engine takes `prefix_cache_storage` (a CacheStorage; the
host-DRAM one is `resin.MemoryCacheStorage(max_bytes)`, pinned, LRU; policies write_through / write_through_selective;
crates/resin-py/src/lib.rs:1341), and Inkling's cache already gives the engine its pages for it
(resin_models_cuda/inkling2/cache.py `cache_storage_buffers`: keys and values of every layer group's live rows, and the
convolution state). What is missing is the launcher's side: infra/launcher/resin_worker.py builds the engine without
`prefix_cache_storage` (line ~486), the named settings have no key for it, and the one-GPU container's memory limit is
192 GB (resin_app.py MEMORY), which bounds the tier at about 100-150 GB beside the rest of the process. So the first KV
lever, if tonight confirms eviction, is a named setting (`release-hosttier`: prefix cache storage of N GB) plus those two
small launcher changes, then the quality gate (the tier changes no math: pages are copied out and back, so the scores
should match release's) and the fixed benchmark at 16 users.

The DeepSeek host-tier prior (lane-knowledge cfb26f50 lever 14, "5,085 vs 7,582 tok/s/GPU at c16"): **not a measurement
of the tier.** runs/dsv41-h200/levers.json #7 and decisions #25 (lane A's correction, 2026-12-02 18:42): tier + replay ran
on the batch-1 engine and replay alone on the batch-3 engine, so the two do not compare; the tier is "unmeasured on equal
engines". That engine also had two reuse bugs (a prefix restored from storage was never published to the device cache,
so every repeat restored from host again; HTTP usage read cached tokens at submit), fixed on fix/storage-reuse 53b1501,
which is in neither main nor the release base (0638c97, lane-inkling-v2). What carries over to Inkling, from
engine/resin/docs/cache-storage.md:
- Policy: under the default `write_through_selective` a checkpoint is offered to storage only when a second request
  reuses it from the GPU. Under the eviction we suspect, a conversation is evicted before its next turn reuses it, so
  the tier would never receive it. A tier for this load must use `write_through` (store at publish).
- Recurrent state: Inkling's convolution state makes it a recurrent layout; a restored checkpoint is not published to the
  device cache, so each turn restores from host again (cost about 0.15 s per 150k tokens; acceptable, but every turn).
- Shadowing: "a partial GPU hit takes precedence over storage; Resin does not search storage for a longer match". If the
  GPU still holds a shorter checkpoint of the conversation (or a prefix all conversations share, as an agent's system
  prompt), the host's full match is ignored and the rest is read again. On this trace that may undo most of the tier.
Prediction for `release-hosttier` (only if tonight confirms eviction): as main's code stands (selective policy, no reuse
fix, shadowing) it gains little: tok/s/GPU within +-15% of release and the server's host-cached share under 0.2. With
write_through, fix/storage-reuse merged and the storage searched for a longer match than a partial GPU hit, re-reads
become reloads: host-cached share above 0.5 and TTFT p90 at least 3x lower than release's. The first is a settings run;
the second needs one engine change (the longer-match search), which waits for the measurements and the lead.
