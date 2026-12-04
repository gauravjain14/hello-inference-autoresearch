# Decode gap under prefill: structural options (DeepSeek-V4.1-Flash, 4x H200, AgentX c16)

Decision note, 2026-12-02. Cold prefills stall decoding requests, and that stall is most of our 37x p90 per-user gap
to vLLM TP4 at c16 (2.63 vs 97.3 tok/s/user, fast mode). Tags: **[M]** measured (source named), **[P]** planner
(`arc/planner`, fit of 2026-12-02, read-only), **[A]** arithmetic in this note (section 1); unlabelled option cells
are [A]. "X → Y" means today's prefill (one GPU's 2,048-token chunk p = 0.93 s), then vLLM's per-GPU speed
(p = 0.24 s).

| option | decode period while a prefill runs, p50 / worst (ms per step; ITL = period / 3.51) | c16 p90 tok/s/user | c16 tok/s/GPU | node prefill tok/s while decoders run | cold 150k TTFT | size | risk |
|---|---|---|---|---|---|---|---|
| today: phase vote, ADP4xEP4 | 960 / 32 + R x 930, R = rows queued on the busiest rank | **2.63** [M]; A: 3.6 → 13 | **5,085** [M]; A: 9.9k → 17k | 8.5k | 70 s | - | - |
| L2 mixed step alone | 940 / R x 930 | 3.8 → 14 | 10k → 17.5k | 8.8k | 68 s | M, DP2 done | low |
| (a) L2 + conditional bound | 96-128 / same | 27-37 → 27-37 | 10k → 17k | 4.8-5.9k (−33 to −45%) | 100-125 s | S | low (TTFT) |
| (b) L3: two EP pipelines | 38-48 / same | 73-91 → 73-91 | 12-14k → 19-20k | 5.7-7.0k (−20 to −35%) | 85-105 s | XL | high |
| (c) TP4 or CP4, mixed step, budget 4,096 | 490 → 146, worst = p50 | 7 → 60-65 | 16k → 21k | 8.4k | 18 s → 5 s | L (TP4), M-L (CP4) | med-high |
| (c)+(a) | 82-128 | 27-43 → 43-45 | 13-15k → 20-21k | 4.7-6.1k | 25-32 s | L / M-L | med-high |
| (b)+(c) | 33-48 | 73-107 → 77-112 | 15-18k → 21-22k | 5.5-6.8k | 22-27 s → 6-8 s | XL | high |
| (d) PD inside 4 GPUs | does not fit: 2+2 needs 154-160 GB/GPU, a 1-GPU engine 307 GB [P] | | | | | | |
| vLLM TP4 (reference) | ~120: one 4,096-token step at 60 ms per 2,048 [A from M] | 97.3 fast, 116.3 official [M] | 17,957 / 26,696 [M] | 34.1k [M] | 4.4 s | | |

## 1. Mechanism, inputs, model

Under attention DP + EP every MoE layer's all-to-all needs all four ranks. So every decoder in the node waits on every
rank's prefill work, and each chunk runs on one GPU. Two quantities set the p90: **P**, the decode period while a
prefill runs, and **u**, the share of time a decoder is coupled to some prefill.

**Inputs.**
* AL 3.51 [M].
* Quiet step d = 32 ms (quiet ITL median 9.1 ms x 3.51 [M `time_accounting.md`]); vLLM's is 18.5 ms [M].
* p is 1.69 s at stage 1 [M: 4.85k tok/s over 4 ranks, 17 cold prompts]; ~0.93 s with bounded replay, which skips
  layers 21-39 on non-final chunks (~45% of FLOPs) [A]; and 0.24 s at vLLM's speed (60 ms on 4 GPUs
  [M `lane_k_notes.md`]; planner 150-190 ms on one GPU [P]).
* Load [M `20261202-092758-agentx`]: ISL 130k, OSL 780, 9.1k uncached tokens per request; think time 16.5 s [P].

**Model [A].**
* w is the wall time per prefill token on a queue a decoder couples to. There are Q such queues: 4 under ADP4xEP4,
  1 for TP or CP.
* rho = demand x w per queue, and u = 1 − (1 − rho)^Q.
* Request ITL = 1 / (3.51 ((1 − u)/q + u/P)); the p90 request has min(1, 3u).
* TTFT = 0.3 s + 9.1k x w / (1 − rho); λ = 16 / (16.5 s + e2e).

**Checks.** On vLLM (q 18.5, P 120 ms, w 29 µs, Q 1) the model gives p90 115 vs 116.3, mean ITL 6.1 vs ~6.0 ms, and
27.7k vs 26.7k tok/s/GPU [M official]. On today's point it gives 3.6 vs 2.63, so option values may be up to 1.4x
optimistic.

**Consequences.** The same prefill work couples decoders much longer under ADP4xEP4 than under TP: at parity
u = 0.46 vs 0.20. The quiet step q caps every option at p90 ≤ 3.51 / q, which is 110 at our 32 ms.

## 2. (a) Conditional per-rank bound on the mixed step

**Why the 8,192 cap lost** [M `071509` vs `053109`]. Results: 1,222 vs 1,855 tok/s/GPU, p90 0.84 vs 0.98, per-request
ITL p90 1,194 vs 1,021 ms, TTFT p50/p90 2.3/30.5 vs 4.7/25.1 s. Under the phase vote a decoder advances once per
d + R·p. The cap limits R to 4 rows, but no round gets shorter than one 1.7 s chunk, and with ≤ 4 requests per rank
it rarely bound. Where it did bind (the warmup bursts), it pushed rows into later steps: median TTFT fell, the tail
grew, and 53 requests were scored instead of 67.

**The conditional bound.** While any replica decodes, each rank adds at most one prefill row of b tokens per mixed
step. For a time target P*, b = (P* − p0 − δ) / c(ctx). On top of L2 the period is max_r(p0 + b·c) + δ, not
d + R·p, so the stall itself shrinks; decoder-free periods stay unbounded.

**Arithmetic [A].**
* δ = 6-9 ms [M `071747-mx1`]. p0, a small round's fixed cost (all experts plus history gathers), is assumed to be
  40 ms.
* Today (c = 0.43 ms/token), P* = 3d or 4d gives b = 115 or 190 tokens. The rank prefills 1.2k or 1.5k instead of
  2.2k tok/s (−45% or −33%).
* At parity: b = 510 or 840 (−38% or −23%).
* With u ≈ 0.92-0.96, p90 ≈ 3.51 / P* = 27-37. Mean TTFT goes 6.4 → 12-18 s.

**What it doesn't fix.** The coupling and the prefill speed. The bound pays only while u ≈ 1; at parity (c)+(a)
loses to (c) alone (43-45 vs 60-65).

**Size S** on the DP2 step, whose vote already carries each rank's rows.

## 3. (b) L3: two EP pipelines on the same GPUs

**Design.** Each GPU runs two step loops over one copy of the weights, one KV pool with disjoint pages (handed to
decode after the last chunk, no copy) and the host tier:
* a decode loop: the captured DSpark graph on a high-priority stream
* a prefill loop: breakable regions on a second stream

**Collectives.** Each loop has its own EP domain: process group, workspaces and control votes.
* Decode: 3 draft + 40 main all-to-all pairs per step.
* Prefill: R x 40 pairs, with idle ranks joining empty.

The decode loop never meets a prefill exchange, so its cadence is the slowest decode step under contention. Separate
groups are mandatory, because transports are cached per (group, capacity).

**Memory [A].** +1-3 GB/GPU against a 35.6 GB cache budget [M]: second transports (~0.1 GB) and unshared graph pools.
A chunk's [rows x history] buffers alone are ~0.6 GB at 300k.

**SM sharing [A], the key unknown.** A prefill GEMM holds every SM for milliseconds, and stream priority acts only
at block boundaries. So the ~500-700 short decode kernels need green contexts or an SM-budgeted prefill.
* Decode on 1/3-1/2 of the SMs is assumed at 1.2-1.5 d. It runs at 2-3x its 10-14 ms bandwidth floor
  [M `time_accounting.md`], and prefill uses only 2-8% of HBM bandwidth.
* Prefill is assumed 20-35% slower.

**Result.** P = 38-48 ms at any prefill speed, so p90 is 73-91.

**What it doesn't fix.** One GPU per chunk (cold TTFT), and the quiet step.

**Size XL:** two drivers per rank around a one-loop Rust engine, a second vote channel, SM partitioning, split graph
pools. **Risk high:** a rank-local error between exchanges hangs two domains.

## 4. (c) Change the mesh: all four GPUs on every chunk

The two meshes:
* **TP4 attention** (vLLM's): 16 heads per GPU, KV latent replicated, experts TP.
* **CP4**: chunk rows split over ranks, KV replicated, decode rows partitioned as under DP.

A chunk takes p/4 plus collectives. The stall is set by the mixed step's token budget, as in vLLM.

**Arithmetic.**
* Budget 4,096: P = 2 (p/4 + 10 ms) + δ = 0.49 s today, 0.15 s at parity [A].
* u: 0.52-0.55 today (from 0.78) and 0.19-0.20 at parity (from 0.46) [A].
* TP all-reduce [P]: two per layer, ~50 µs per layer at decode sizes, i.e. 2.0-2.3 ms per step (the same as EP's
  all-to-all) and ~10 ms per chunk.
* TP4's decode step is 0.85x ours (34.3 vs 40.1 ms), since dense weights aren't replicated [P].

**KV per GPU [P].** Replicated: 36.4 GB/GPU, ~23M tokens for the whole node, vs 4 x 17.5M under DP (measured 22.5M
per rank [M]). c16 needs 5.6 GB. c128 (~45 GB) needs the host tier; vLLM TP4 collapsed there [M published].

**Size.**
* TP4 is L. The runner rejects attention TP (`requires attn_tp=1`, `model.py:332`). It needs head-split projections,
  replicated KV writes, and K1/K2 at h16 (vLLM's h16 prefill attention: 4.3x per token [M]).
* CP4 is M-L. The runner declares `cp=True`, but our harness has never run it.

**What it doesn't fix.** At today's prefill the stall is still ~0.5 s per step.

## 5. (d) Prefill/decode disaggregation inside 4 GPUs

It does not fit. An engine needs 307.5 GB (11.5 dense + 296.0 routed [P]; Engram on host; we load 87.0 GB per rank
under ADP4 [M]). That rules out a 1-GPU prefill engine, and 2+2 needs 154-160 GB/GPU against 141 GB. Transfer would
have been cheap: 0.35 GB per 150k session = 1.1 ms over NVLink [P/A]. Inside 4 GPUs, prefill and decode can only be
separated in SMs over shared weights, which is (b).

## 6. Recommendation

**Land L2 with the conditional bound on 4x now.** It is small and sits on DP2 work that passes parity. Expected p90
is ~27-37 tok/s/user (from 2.63), at a cost in TTFT.

Confirm with one c16 fast point with the step tap, recording each rank's prefill tokens per step, the period and
per-request ITL. Expect:
* a period of ≤ 4d (~130 ms) while prefilling
* p90 ITL of 27-36 ms
* TTFT p50 up 50-80%

**Make (b)+(c) the direction: two pipelines, with the prefill loop splitting each chunk over four GPUs.** CP4 first;
TP4 for c ≤ 32 later. Why:
* Decode stays at 1.2-1.5 d at any prefill speed, the best p90 here.
* Cold TTFT is 4x shorter than (b) alone.
* With decode kernels at vLLM's 18.5 ms step, it is the one structure that passes vLLM's p90:
  3.51 / (1.2 x 18.5 ms) = 158 vs 116 [A].

(c)+(a) does not dominate: at parity it loses p90 to (c) unbounded.

**Go/no-go for L3.** On the 1x H200 truncated bench, replay the c16 decode graph on a high-priority stream while a
2,048-token chunk runs on another. Run it unpartitioned and with green-context splits (decode on 1/4, 1/3 or 1/2 of
the SMs). Go if decode stays ≤ 1.5x its solo step and prefill keeps ≥ 65% of its solo rate.
