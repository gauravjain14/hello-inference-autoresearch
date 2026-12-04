# release-hosttier: Inkling-2-Mini with a host-DRAM prefix tier (predictions written before any GPU run)

Owner: the Inkling sched lane (agent working for the lead), branch lane-inkling-hosttier off main ef8327fb. The lead's
decision (2026-12-03): host tier first -- both engines thrash at the same hit rate on equal pools (release 0.208,
vLLM 0.216, 2.0M BF16 tokens each; docs/inkling_sched.md), vLLM's recipe has no host tier, and the tier copies pages,
so a confirming quality gate is all the risk it carries.

## What the measured release load says about the pool (server gauges, fbrun2 ... resin-fixed-resin-release-c16)

| Gauge (resin:...) | avg | p50 | p90 |
|---|---|---|---|
| num_running_reqs | 11.4 | 12 | 14 |
| num_queue_reqs | 8.2 | 9 | 11 |
| token_usage (occupied share of the pool) | 0.961 | 0.977 | 0.995 |
| cache_slabs occupied (of 2,545) | 2,445 | 2,486 | 2,532 |
| cache_slabs evictable (idle prefixes) | 224 | 5 | 1,003 |
| prefix_cache_entries | 13.3 | 7 | 36 |

Most of the time the requests in flight hold the whole pool (2,481 of 2,545 slabs at p50, about 165k tokens each over 12
requests); an idle conversation's prefix is evicted within moments of its turn ending, so its next turn re-reads it
(54 of 184 measured requests; re-reads took 85% of the time replies overlapped prompt reading). With the tier, a turn's
checkpoint is copied to host memory when it is published (write_through) and copied back when the conversation returns
(about 8 GB for 150k tokens at the measured 55 GB/s: 0.15 s), instead of read again (about 20-70 s at depth on release).

## The change (three parts)

1. Engine: search the storage when the GPU's match is short. Today a request looks in storage only when the GPU cache
   has no match at all (resin-core engine.rs, `storage_pending = ... resident_tokens == 0 && start_storage(...)`), so a
   GPU hit on a short shared prefix hides a full match in storage. New: when the GPU's longest match leaves more than
   `storage_min_gain` tokens unread, the request asks storage first; it takes storage's match when longer, else
   restores from the GPU as today. The one engine change.
2. Launcher: the worker builds the Engine with `prefix_cache_storage=MemoryCacheStorage(N bytes)` and
   `prefix_cache_storage_policy="write_through"` from the named setting; the 1-GPU container's memory limit covers N.
3. Setting `release-hosttier` (infra/launcher/inkling2_mini.json): release plus a 100 GB tier, write_through, gate
   "waiting" until its own quality gate on its exact serving config passes.

## Predictions for release-hosttier at 16 users, fixed benchmark (written before any GPU run)

Basis: the measured release load above; the simulation (arc/sched_sim.py on v1's step table, the requests vLLM's load
sent, acceptance 2.31) brackets it between its two admission models -- "fit" (a request starts when its prompt fits:
23,381 tok/s/GPU, hit 0.33 + host 0.56, re-read share 0.07) and "retract" (in-flight requests overflow and lose their
KV, which the tier does not keep: 6,651, re-read share 0.71) -- and overestimates release itself by 1.17-1.54x on
throughput and underestimates its TTFT about 10x, so its numbers are scaled by the measured release and its TTFT is not
used.

| Number | Release (measured) | Predicted for release-hosttier |
|---|---|---|
| tok/s/GPU | 4,890 | 9,800-15,000 (2-3x) |
| Requests finished in the hour | 184 | 330-560 |
| Prefix cache hit rate, GPU + host (server counters) | 0.208 | 0.60-0.85; the host's share 0.25-0.55 |
| Re-reads' share of reply-overlap stalls (arc.sched_load) | 0.850 | 0.15-0.50 |
| TTFT p50 / p90 | 158.7 / 387.4 s | 10-60 s / 100-250 s |
| ITL p50 / p90 | 88.5 / 513 ms | 45-85 ms / 150-350 ms |
| Interactivity p50 / p90 | 11.3 / 1.95 | 12-22 / 2.9-6.7 |
| Host memory used by the tier | 0 | 60-100 GB (capped at the 100 GB tier; the container limit is 192 GB) |

Wrong if: tok/s/GPU under 6,400 (1.3x) or over 24,500 (5x); the host-cached share under 0.2 (the tier is not being
read: policy, shadowing or the reuse path); or any quality benchmark more than 0.5 points below vLLM (the tier must not
change a single token: it copies pages).
