# Quality gate

## What passes today (the owner's rule, Dec 3 2026; code: `arc/accuracy.py` and `judge()` in `arc/orchestrator.py`)

**A change passes when its benchmark scores are at most 0.5 percentage points below the reference's, on the same
questions.** Higher has no limit.

- **Which benchmarks:** GSM8K (all 1,319 questions by default) and every eval the run lists. Each one must pass.
- **How the scores are compared:** the two scores as measured, with no statistical margin. On GSM8K one question is 0.08
  points, so a change may get at most 6 more questions wrong than the reference does.
- **No score, no pass.** If the reference or the change has no score on a required benchmark, or the run requires no
  benchmark, the change cannot pass, and the verdict says so.
- **These also reject:**
  - NaN in the engine's logprobs; empty answers where the reference has none; an engine that answers no question;
    a load that produced no tokens
  - a failed leak probe, when one is on record (no engine job runs one yet)
  - an engine failure during a measured load
  - breaking the run's speed targets (SLO) where the baseline met them, or being clearly slower
  - lossy numerics (quantized weights, a narrower KV cache) that the owner has not allowed
- **These are reported, with an alert, and never reject:** KL, top-1 agreement, fixed-position checks and token parity.
  They say how close the numbers are to the reference's, not whether the answers got worse.

**What the rule can't see.** A harmless change answers about 8% of GSM8K questions differently from the reference. By
chance alone it then scores more than 0.5 points lower about one time in four (26%), even on all 1,319 questions. The
plan shows this rate before a run. The other way round, a real bug that moves few answers can pass. That is what the KL
alert is for.

Everything below is the record of how KL was measured and judged before this rule. It is still how KL is measured.

# Fidelity measurement: per-token KL against vLLM (lane A protocol)

The earlier gate (PLAN.md, user 2026-12-01) was: with all kernel optimizations in, per-token KL between our engine and
vLLM below 1e-5, FP8 and FP4 paths alike.

## Protocol

1. **Sequences.** The 21 oracle prompts (`bench/oracle_prompts.jsonl`; up to 113,953 tokens) as vLLM tokenized
   them, each followed by vLLM's own greedy continuation (re-encoded; accepted only when the per-token strings match,
   19/21 rows), teacher-forced on both engines. AgentX-like long contexts: the 8k/32k/114k rows (code + docs);
   more AgentX trace prefixes can be added to the same files.
2. **Reference passes** (`infra/h200/vllm_fidelity.py`, app `arc-vllm-fidelity`): vLLM v0.33.0 (InferenceX image), TP4
   on 4x H200, the oracle's serve arguments (chunked prefill 4,096, max-num-seqs 16, Engram CPU offload) plus
   `--max-logprobs 64` and no prefix caching. One request at a time, `prompt_logprobs=64`. The whole set is scored
   twice in the same server (runs A and B): A vs B is vLLM's own noise floor under identical chunking and batch 1.
   vLLM has no SWA-replay mode; ours runs `swa_replay_mode=off` (full history), the same semantics.
3. **Our pass** (`arc_v41_harness.run_fidelity`, Engine API): the same token ids, `prompt_top_logprobs=64` and
   `prompt_target_logprobs` = vLLM run A's top-64 ids at every position, so our probabilities on vLLM's support are
   exact (Resin's HTTP `prompt_logprobs` is a bool, hence the Engine API).
4. **Metrics** (`infra/h200/kl_report.py`):
   - KL(P_vLLM || Q_ours) per position on bins = vLLM's top-64 tokens + one tail bin. By the data-processing
     inequality this is a lower bound on the true KL and is exact up to the tail bin (tail mass reported).
   - vLLM A vs B: bins = intersection of the two top-64 sets + tail.
   - Mean, p50, p99, max, fraction below 1e-5; prompt and continuation positions separately; per row.
   - k3 (Schulman, (r-1) - log r, r = q(x)/p(x)) on the sequence's actual next tokens, as an RL trainer estimates it.
   - Top-1 agreement.
5. **Discrete choices** (`ARC_DISCRETE_PROBE=1`, eager paths only): for every index layer, the top-512 set selected
   from BF16 logits (the reference einsum's precision) vs from FP32 logits on the same FP4 q/k, and the number of
   exact ties at the 512th boundary; for the MoE gate (when it runs eagerly) FP32 routing vs an FP64 recomputation.
   vLLM's internal choices are not exposed; an instrumented vLLM run is the next step if KL is dominated by flips.

6. **Decode path.** Prompt scoring runs every row in both engines (vLLM keeps all rows for `prompt_logprobs`;
   Resin: "prompt-scoring requests execute every row"), so it never sees SWA replay. The decode path is measured
   separately: greedy generation of 128 tokens from each prompt with top-64 logprobs per generated token, vLLM twice
   (gen A/B floor) and ours once per engine variant, compared on the positions where both histories are identical
   (through the first differing token). Bins are the intersection of the two top-64 sets plus a tail bin.

## What the reference actually runs (settled 2026-12-01 from vLLM v0.33.0's source and our server logs)

Both vLLM servers we calibrate against, the oracle (`vllm_ref/20261201-200057-oracle-c1/server.log`, no
speculation) and the AgentX bar (`vllm_ref/20261201-214625-agentx-c16/server.log`, DSpark 5), log the same choices.
vLLM on H200 departs from the checkpoint's reference math (`ckpt_text/inference/model.py`) in four places:

| Point | Checkpoint reference | vLLM v0.33.0 on H200 | Ours today (stage-1 stand-ins) |
| --- | --- | --- | --- |
| SWA in prefill (decode-path tokens) | full history | **bounded replay**: "layer 20 writes its KV for every token, and the rest of it and layers 21-39 run on each request's last 128 tokens only" (`models/deepseek_v41/nvidia/model.py:885`, on in both servers) | `swa_replay_mode=off` (full history); Resin's own default is compact replay of 140 |
| MoE activations | MXFP8: E4M3, UE8M0 scale per 32 | "Running checkpoint MXFP8 MoE activations as block FP8 (group 128) on Hopper" (`fused_moe/oracle/mxfp4.py:526`, Humming W4A8, fp32 scale per 128) | MXFP8-32 on the input; intermediate not rounded (FlashInfer W4A16) |
| `wo_a` (grouped output projection) | o rounded to FP8 first | BMM path picks `EmulationMxfp8LinearKernel`: weights dequantized to BF16 at load, o **not** rounded | FP8 fake-quant of o, BF16 `wo_a` |
| Indexer key cache | FP4 (68 B rows) | "Using FP8 indexer cache for Lightning Indexer" | FP4 (checkpoint layout) |
| Dense MXFP8 linears | MXFP8-32 activations | Humming W8A8, input schema `kMxfp8Dynamic` (same) | TileLang act_quant + fp8_gemm (same) |
| KV cache | FP8 main / FP4 compressed | `fp8_ds_mla` | checkpoint layout |

Consequences for the gate:
* "KL vs vLLM < 1e-5" and "KL vs the checkpoint's reference math < 1e-5" are different targets on H200. A
  checkpoint-faithful engine is bounded below by vLLM's own departure from the checkpoint; an engine that copies
  vLLM's Hopper choices inherits them. The queued variants measure each term: SWA replay off vs compact-128 (decode
  path), MoE input MXFP8-32 vs FP8-128 vs none (all positions). The indexer FP8-vs-FP4 cache is not yet a variant.
* Bounded replay is part of the served reference in both calibrations, so an engine that matches vLLM's decode-path
  semantics must run compact replay with 128 tokens (Resin's default is 140, which is a different approximation).
  It is also a prefill lever: layers 21-39 skip all but the last 128 prompt tokens.

## Results

### Starting point: stage 1, from data already recorded (`infra/h200/kl_stage1.py`, CPU only)

The stage-1 parity pass (full run `20261201-210645`, 21 oracle rows) kept our logprob of every actual next token and
our top-1; the vLLM oracle kept vLLM's logprob of the actual token. That bounds the per-token KL from below on the
two-bin partition {actual token, everything else}. The vLLM floor comes from the oracle's 6 duplicate prompts
(`*_off` / `*_on`, identical ids, sent twice to the same server).

| comparison | positions | KL (two-bin lower bound) mean | p50 | p99 | max | share < 1e-5 |
| --- | --- | --- | --- | --- | --- | --- |
| ours vs vLLM, all prompt positions | 152,722 | 2.77e-2 | 3.3e-4 | 0.53 | 14.5 | 24.8% |
| ours vs vLLM, the 6 duplicate prompts | 630 | **6.39e-3** | 3.5e-4 | 0.095 | 0.33 | 26.3% |
| **vLLM vs vLLM**, the same 6 prompts | 315 | **6.48e-3** | 2.9e-4 | 0.088 | 0.45 | 26.3% |
| ours vs vLLM, teacher-forced continuation | 4,672 | 5.3e-3 | 1.5e-4 | 0.074 | 0.43 | 39.0% |

By context position (ours vs vLLM, prompt): 0-1 k 1.2e-2, 1-8 k 4.2e-2, 8-32 k 4.1e-2, 32-114 k 1.7e-2 (mean).
k3 on the actual token: continuation mean 4.2e-3 (p50 5.3e-6); on prompt tokens k3 is not a KL estimate (prompt
tokens are not samples from p; mean 159, from tokens vLLM gives ~1e-9 that we give more).

Reading: **vLLM's own floor is about 650x the 1e-5 target**, and on the prompts where both are measured our stage-1
engine sits as close to vLLM as vLLM sits to itself. The oracle server had prefix caching on, so the second copy of a
duplicate may have reused the first one's KV (a different code path, not pure run-to-run noise). The clean floor (no
prefix caching, batch 1, identical chunking, top-64 bins, prompt and decode path) is run `fid1-k64`.

### vLLM's own noise floor, clean (`fid1-k64`: no prefix caching, batch 1, identical chunking, top-64 bins)

Two passes over the same 21 sequences in one vLLM v0.33.0 server (TP4, 4x H200), then two greedy generations of 128
tokens per prompt:

| vLLM A vs vLLM B | positions | KL mean | p50 | p99 | max | share < 1e-5 | top-1 agree |
| --- | --- | --- | --- | --- | --- | --- | --- |
| prompt scoring, all positions | 157,394 | **7.08e-2** | 4.9e-3 | 1.26 | 17.6 | 17.2% | 91.7% |
| prompt positions only | 152,722 | 7.28e-2 | 5.2e-3 | 1.28 | 17.6 | 16.5% | |
| teacher-forced continuation | 4,672 | 5.6e-3 | 2.9e-4 | 0.062 | 0.24 | 39.3% | |
| decode path (greedy, shared history) | 824 | **5.0e-3** | 5.5e-5 | 0.060 | 0.11 | 45.5% | |

* vLLM is not deterministic at batch 1: only 21 of 157,415 scored positions have bit-identical top-64 logprobs across
  the two passes, and none of the 21 greedy generations repeats over 128 tokens (first differing token: median 26,
  minimum 3). By row, the long contexts are the noisiest (8 k: 9.8e-2, 32 k: 1.18e-1, 114 k: 5.9e-2 mean KL).
* k3 on the actual next token (continuation): mean 2.8e-3, p50 7.4e-7.
* **The 1e-5 target is 500x (decode path) to 7,000x (prompt scoring) below vLLM's agreement with itself.** No
  engine can be measured below 1e-5 against this reference; vLLM's own run-to-run noise dominates.

### Adopted gate (user via lead, 2026-12-02: "don't chase KL below 1e-5 for now; just don't ruin the numerics")

Part 1 below, plus GSM8K at or above the floor, plus the op tests. Parts 2 and 3 are not pursued for now (the
reference forward in `infra/h200/ckpt_ref/` is written but not run).

#### Proposal as written

1. **Relative gate against vLLM (every merge):** on the fid1-k64 positions, KL(vLLM || ours) must sit inside vLLM's own
   A/B band: mean and p99 no larger than vLLM A-vs-B on the same position class (prompt, continuation, decode path),
   and top-1 agreement no lower. "Indistinguishable from vLLM re-running itself."
2. **Absolute gate at 1e-5 against the checkpoint's reference math** (what PLAN.md's "score in reference precision"
   asks for): every kernel swap is op-tested against an FP64 implementation of `inference/model.py` (lanes K and M
   already do this per op), and an end-to-end teacher-forced pass of the engine against an FP32/FP64 reference forward
   on short contexts (to build: a slow layer-by-layer dequantized reference on the same token ids). Our engine is
   bit-deterministic at a fixed batch shape, so this gate is measurable.
3. **Optional cheap check:** one more vLLM pass with `VLLM_BATCH_INVARIANT=1` (`vllm_fidelity --batch-invariant`,
   ~$7): if it makes vLLM deterministic, a pinned deterministic vLLM becomes a usable absolute reference, though it
   still carries vLLM's Hopper departures from the checkpoint (MoE FP8-128, BF16 `wo_a`, FP8 indexer cache, replay).


### Gate batch 1 (lane-m@2b7eb02 + lane-k@1074b06: lane M decode fusions, K1 interim kernel, index-Q RoPE fix)

Before/after on the same estimator (two-bin KL vs the vLLM oracle, all 21 rows incl. the 114k row):

| | stage 1 | batch 1 | vLLM vs vLLM (duplicate prompts) |
| --- | --- | --- | --- |
| prompt positions (152,722): mean / p50 / p99 | 2.77e-2 / 3.3e-4 / 0.530 | 2.95e-2 / 3.3e-4 / 0.554 | 6.5e-3 / 2.9e-4 / 0.088 (315 positions) |
| teacher-forced continuation (4,672): mean / p99 | 5.30e-3 / 0.074 | 5.44e-3 / 0.080 | |

Top-64 protocol, rows 0-18 (attempt 3, before the long rows; same intersection-bin estimator on both sides):

| class | ours (batch 1) mean / p50 / p99 | vLLM A vs B mean / p50 / p99 | ratio of means |
| --- | --- | --- | --- |
| prompt (8,237) | 0.126 / 2.5e-2 / 1.63 | 0.093 / 1.5e-2 / 1.44 | 1.36x |
| continuation (4,288) | 1.05e-2 / 7.6e-4 / 0.106 | 5.6e-3 / 2.9e-4 / 0.061 | 1.9x |
| top-1 agreement | 89.4% | 91.6% | |

Reading:
* Batch 1 sits where stage 1 sat (+6% prompt mean, +3% continuation mean on the same estimator): it does not ruin
  the numerics.
* Neither is inside vLLM's own A/B band. A checkpoint-faithful engine carries the recipe difference on top of vLLM's
  noise (vLLM rounds MoE activations per 128 with FP32 scales, uses BF16 `wo_a`, an FP8 indexer cache, and replay), so
  KL(vLLM || ours) is about noise + recipe gap. The band test as written cannot pass for any engine that follows the
  checkpoint rather than vLLM's Hopper recipe. Proposal: gate on "no worse than the current `main` on the same
  estimator" (tolerance: within vLLM's run-to-run spread), and keep the vLLM band as the reported context.
* Top-64 scoring with 64 target ids per position is far slower than top-1 scoring on this engine (7.5 k row 137 s,
  30 k row > 17 min and superlinear), so the long rows are covered by the two-bin metric until that path is profiled.

Merge-gate estimator (top-64 KL vs vLLM run A, rows of 8k tokens or less), stage 1 (`main` 18689ec) vs batch 1:

| class | stage 1 mean / p99 | batch 1 mean / p99 | change |
| --- | --- | --- | --- |
| prompt (8,237) | 0.1524 / 2.169 | 0.1549 / 2.171 | +1.6% |
| continuation (4,288) | 9.77e-3 / 0.099 | 1.048e-2 / 0.106 | +7% |
| decode path (623 / 755 shared-history positions) | 8.24e-3 / 0.095 | 7.88e-3 / 0.102 | -4% |
| first divergence from vLLM's greedy path (median) | 25 tokens | 27 tokens | |
| top-1 agreement | 89.72% | 89.43% | -0.3 pp |

Batch 1 merged into `main` (22dad08). GSM8K full set 0.9689 +- 0.0048 (stage 1 0.9682).
### Bounded SWA replay, 140 tokens (`main` 8c2c101 with lane M's becb90f fix), same estimator

| class | batch 1 (replay off) mean / p99 | replay compact 140 mean / p99 | change |
| --- | --- | --- | --- |
| prompt (8,237) | 0.1549 / 2.171 | 0.1512 / 2.144 | -2.4% |
| continuation (4,288) | 1.048e-2 / 0.106 | 9.85e-3 / 0.105 | -6% |
| decode path (761 shared-history positions) | 7.88e-3 / 0.102 | 8.50e-3 / 0.112 | +8% |
| first divergence from vLLM's greedy path (median) | 27 tokens | 30 tokens | |
| top-1 agreement | 89.43% | 89.34% | -0.1 pp |

GSM8K full set 0.9674 +- 0.0049 (4.6 min vs 6.0). Parity covered all 21 rows, including the 114k row (greedy
19.8 s vs 38.8 s). Every class is within 10% of the last accepted engine.

### Our own run-to-run determinism (2026-12-02, host-tier control in the c16 run, ADP4/EP4, DSpark K=5)

Two fresh greedy runs of the same 7,286-token prompt (oracle row 18, 32 tokens, no prefix hit either time) gave
different greedy tokens. Each DP rank ran the same request in lockstep. So our engine is not bit-deterministic across
repeats under ADP4 on a long prompt. This matches the long-row non-determinism the fidelity gate already handles:
long rows are scored by parity top-1, and the merge gate compares against the last accepted engine within a
tolerance, not by exact equality. Consequence: a KV-cache control cannot ask "restore vs GPU hit tokens equal
exactly". It checks the bytes (a checksum at store and after load, plus a corrupting wrapper as its negative control)
and compares teacher-forced suffix logprobs, restore vs fresh, against a measured fresh-vs-fresh floor on several
prompts.

### Amended decode-path rule (lead, 2026-12-02 ~11:10, after gate batch 3)

The old check compared the decode-path means of two engines on different position sets: each engine is scored up to
its own first divergence from vLLM's greedy path, so an engine that agrees with vLLM longer adds later positions.
Gate batch 3 agreed longer (median first divergence 35 tokens vs 27) and its full-set mean rose 13.9% (8.98e-3 on
814 positions vs 7.88e-3 on 755), failing a 10% tolerance that sits inside the estimator's own noise.

Rule now (`infra/h200/decode_common.py`, used by `gate_verdict.py`):
* compare the two engines on the **common positions**: per row, the shorter of the two shared-history windows;
* judge the ratio of means with a **row bootstrap** (4,000 resamples, 95% interval): **fail only if the interval's
  lower bound is above 1.10**;
* fewer than **300 common positions**: inconclusive (reported, does not fail the gate).
Prompt and continuation classes keep the 10% rule (same positions in both runs by construction).

Batch 3 on the 503 common positions: 7.92e-3 vs batch 1's 8.10e-3, ratio 0.97 [0.75, 1.24] (rerun in gate_verdict:
0.98 [0.73, 1.24]); p99 0.096 vs 0.124. vLLM's own B vs A on the decode path: 5.05e-3 (824 positions).

Every past gate re-judged under the amended rule (no verdict flips):

| gate | common positions | after / before mean | ratio [95% CI] | amended | original |
| --- | --- | --- | --- | --- | --- |
| batch 1 vs stage 1 | 396 | 7.89e-3 / 6.58e-3 | 1.20 [0.98, 1.45] | pass | pass (full set -4%) |
| replay 140 vs batch 1 | 719 | 8.55e-3 / 8.08e-3 | 1.06 [0.97, 1.17] | pass | pass (full set +8%) |
| batch 3 vs batch 1 | 503 | 7.92e-3 / 8.10e-3 | 0.98 [0.73, 1.24] | pass | FAIL (full set +13.9%) |

Batch 1 is the closest call: on common positions it is 20% above stage 1 with an interval reaching 1.45. The selection
effect ran the other way there (stage 1 agreed with vLLM for fewer tokens), so the old full-set comparison showed an
improvement. Its lower bound (0.98) keeps it a pass under the amended rule.

### Anchor drift check (lead, 2026-12-02 ~11:20)

Per-gate relative checks can ratchet: each step passes against its predecessor while the total drifts. Every gate
now also runs the common-position decode check against a fixed anchor, **stage 1's fidelity run** (`main` 18689ec,
app ap-8EX3AB65cQJSDi4VcEhHIx), with the same bootstrap and a bound of **1.25** on the interval's lower bound.
Reported as information on every gate now (`anchor_drift_info` in gate_done); **enforced from gate batch 4**
(`gate_verdict --enforce-anchor`, check `d_anchor_drift`).

Current engines vs the anchor (decode path, common positions with stage 1):

| engine | common positions | mean vs stage 1 | ratio [95% CI] | anchor rule |
| --- | --- | --- | --- | --- |
| batch 1 | 396 | 7.89e-3 / 6.58e-3 | 1.20 [0.98, 1.45] | pass |
| replay 140 (on batch 1) | 396 | 8.37e-3 / 6.58e-3 | 1.27 [1.03, 1.55] | pass |
| batch 3 | 452 | 7.68e-3 / 7.62e-3 | 1.01 [0.81, 1.33] | pass |

Ratios do not chain across gates: each pair is compared on its own common positions, so batch 3 vs stage 1 (1.01) is
not batch 1 vs stage 1 (1.20) times batch 3 vs batch 1 (0.98). Replay 140 sits closest to the bound; when it becomes
the default, the anchor check on the next gate measures it directly.

### Rule fixes after review (lead, 2026-12-02 ~11:40)

The review of 88088c0 found the statistics correct but the rule too permissive. Changes (`decode_common.py`,
`gate_verdict.py`):
* **Inconclusive blocks.** Fewer than 300 common positions, or fewer than 15 rows with at least 5 common positions
  each, or no usable bootstrap resample: the check fails unless the owner passes an explicit, recorded override
  (`gate_verdict --override-inconclusive "<reason>"`).
* **Early divergence fails.** Diverging from vLLM earlier is a regression and shrinks the common positions until the
  KL check cannot fail. The candidate's mean shared window over the accepted engine's: fail if the ratio is below
  0.8 and the bootstrap interval's upper bound is below 1.0 (the reviewer's probe, divergence at token 3 on every row,
  now fails).
* **Power.** KL fails if the ratio of means is above 1.10 **and** the interval's lower bound is above 1.00 (was: lower
  bound above 1.10). Synthetic rows with row-to-row spread, +20% KL: caught 29/40 at 19 rows and 36/40 at 60 rows,
  0/40 false alarms at equal quality in both (test_decode_common.py measures this over seeds).
* **Missing rows block**, and the row set is checked against the reference: every vLLM row with a prompt of at most
  8,192 tokens (19 of the 21; the two long rows are judged by parity top-1) must be present in both runs.
* The anchor check uses the same rule with 1.25 in place of 1.10.
* A zero KL sum for the accepted engine is handled explicitly (identical if the candidate is also zero, otherwise a
  regression) instead of dividing by zero.
* The real limit is rows: 19 rows (12 of them short chat pairs). At least 40 more short rows (<= 8k; chat, code, math,
  long instructions) with a regenerated vLLM reference join the next fidelity run (batch 4), with stage 1 and batch 3
  scored on them so the anchor carries over.

Every gate re-judged under the fixed rule (decode path; prompt and continuation unchanged):

| comparison | common positions (rows >= 5) | KL ratio [95% CI] | shared window ratio [95% CI] | verdict |
| --- | --- | --- | --- | --- |
| batch 1 vs stage 1 | 396 (18) | 1.20 [0.98, 1.47] | 1.21 [0.67, 2.20] | pass (narrowly: lower bound 0.98) |
| replay 140 vs batch 1 | 719 (18) | 1.06 [0.97, 1.18] | 1.01 [0.89, 1.20] | pass |
| batch 3 vs batch 1 | 503 (18) | 0.98 [0.74, 1.24] | 1.08 [0.68, 1.80] | pass |
| anchor: batch 3 vs stage 1 | 452 (19) | 1.01 [0.81, 1.32] | 1.31 [0.81, 2.26] | pass |
| anchor: replay 140 vs stage 1 | 396 (18) | **1.27 [1.03, 1.55]** | 1.22 [0.71, 2.17] | **fail** (information now; enforced from batch 4) |

No per-gate verdict flips. Under the anchor rule, replay 140 (measured on `main` 8c2c101 = batch 1 + fixes) sits
above the 1.25 drift bound against stage 1; the anchor check on the post-batch-3 engine with replay on decides whether
the replay default holds once the anchor is enforced.

### Final rule changes after the re-check (lead, 2026-12-02 ~12:00)

* **Window ratio.** Early divergence fails when the candidate's mean shared window over the accepted engine's is
  below 0.7 (hard floor; real engine pairs span 0.83-1.31), or below 0.8 with the interval's upper bound at or below
  1.0 (was strictly below 1.0: with 3 or fewer affected rows the bootstrap leaves them all out often enough to pin the
  upper bound at exactly 1.0; the reviewer's probe, divergence at token 1 on the 3 longest rows, passed).
* **Per-row windows are not used.** The proposed per-row window rule (down by more than half and at least 32 tokens)
  fired on every real gate: per-row first divergence swings on near-tie flips (row 10: 11 / 4 / 115 tokens for
  stage 1 / batch 1 / batch 3; row 11: 16 / 128 / 16; vLLM's own B vs A row 5: 6, row 15: 114).
* **Per-row check on fixed positions** (new, `fixed_position_check`): prompt plus vLLM's forced continuation, the
  same positions in both runs. Fails if any independent row's mean KL rises more than 3x and by at least 0.05.
  Calibration over all 19 short rows and 9 engine pairs: the largest ratio outside chat02 is 1.22; chat02 (rows 2
  and 14) is 5.9x / 4.6x for batch 1 and batch 3 against stage 1. Positions above 5 nats where the accepted engine was
  under 1 nat are reported as information only: the 7.3k-token row has 2-12 of them for every pair in both
  directions (vLLM's own B vs A has 8 positions above 5 nats), even with a filter on vLLM's own stability.
* **Independent rows.** Rows whose vLLM continuations agree on at least 80% of positions are one unit for the
  bootstrap and the row minimum: [3, 15] and [5, 17] merge, 17 units from 19 rows.
* **Overrides** are separate (`--override-decode`, `--override-anchor`) and appear in the gate summary line.
* **Power on the real 19-row pools** (reviewer's measurement, resampling real rows): about 0.23 / 0.41 / 0.98 to
  catch a +20% KL regression depending on the pool (median about 0.4), with 1-4% false alarms. The synthetic numbers
  above (29/40 at 19 rows, 36/40 at 60 rows) are information; the 44 new short rows (`bench/fidelity_prompts_v2.jsonl`)
  are what raise the real power.

**The chat02 position-33 fault.** The fixed-position check finds a fault that batch 1 brought in and every class mean
missed: on the 69-token prompt of rows 2 and 14, position 33 scores 12.6 / 11.1 nats (batch 1) and 12.8 / 11.3 (batch
3) against 0.02 / 0.00 for stage 1; our distribution there predicts the token being scored (logprob -1.94 vs vLLM's
-6.31), the signature of a causal leak or a one-position shift. Replay 140 does not show it (a different prefill
path). Open, with a dedicated debugging agent; the replay default waits for its fix.

Re-judged under the final rule:

| gate | fixed positions (max row ratio) | decode path KL ratio [CI] | window ratio | per-gate verdict |
| --- | --- | --- | --- | --- |
| batch 1 vs stage 1 | **fail**: rows 2, 14 (5.9x, 4.6x) | 1.20 [0.97, 1.48] | 1.21 | **fail** (flips: chat02 fault) |
| replay 140 vs batch 1 | pass (1.08) | 1.06 [0.97, 1.16] | 1.01 | pass |
| batch 3 vs batch 1 | pass (1.07) | 0.98 [0.70, 1.22] | 1.08 | pass |
| anchor: batch 3 vs stage 1 | fail: rows 2, 14 (the known chat02 fault) | 1.01 [0.81, 1.39] | 1.31 | information until batch 4 |
| anchor: replay 140 vs stage 1 | pass | 1.27 [1.02, 1.57]: fail | 1.22 | information until batch 4 |

### Final rule (lead, 2026-12-02 ~12:15; no further review round)

Fixed-position check, final form:
* the row rule applies **per row** (merged on/off units are kept only for the bootstrap and the row minimum: a
  prefix-cache or KV-reuse fault can hit exactly one row of a pair, and averaging over the unit dilutes 3.5-5x to
  2.2-2.9x);
* absolute floor **+0.02** (accepted row means are 0.015-0.025; the largest natural rise over all 12 ordered pairs of
  the four engines, outside the chat02 fault, is 0.0078, replay 140 vs stage 1);
* the position rule (> 5 nats where the accepted engine was < 1 nat) **gates on short rows** (at most 2,048 scored
  positions; no such spike on the 18 short rows in any pair without the chat02 fault) and stays information on longer
  rows. **Row 18 (7.3k tokens) is blind to localized faults under both rules**; the longer new rows add coverage;
* a row without finite positions blocks.

All 12 ordered pairs of stage 1, batch 1, replay 140 and batch 3 under the final fixed-position check: every pair
whose candidate carries the chat02 fault against a baseline without it fails (batch 1 or batch 3 vs stage 1 or
replay 140: rows 2 and 14, positions 33); all other pairs pass (max row ratio 1.47, max rise 0.0078).

Re-judged gates, final:

| gate | fixed positions | decode path KL ratio [CI] | window ratio | per-gate verdict | anchor (information until batch 4) |
| --- | --- | --- | --- | --- | --- |
| batch 1 vs stage 1 | **fail**: rows 2, 14 (5.9x, +0.19); positions (2, 33), (14, 33) | 1.20 [0.97, 1.48] | 1.21 | **fail** (chat02 fault) | same comparison |
| replay 140 vs batch 1 | pass (max 1.08) | 1.06 [0.97, 1.16] | 1.01 | pass | fixed pass; decode 1.27 [1.02, 1.57] fail |
| batch 3 vs batch 1 | pass (max 1.07) | 0.98 [0.70, 1.22] | 1.08 | pass | fixed fail (the known chat02 fault); decode 1.01 [0.81, 1.39] pass |
