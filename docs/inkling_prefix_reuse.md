# Prefix reuse short of a prompt's end: repeated prompts and shared system prompts

Measured (the bench lane's e2e A/B, a fixed 4,096-in / 512-out load at 16 users, one run each; sched_loop pair): our
prefix cache made 0 hits in 1,018 lookups while holding 183 entries on average; vLLM hit 0.956 on the same load. The
load re-sends 100 distinct prompts (no shared prefix between them) about 10 times each. TTFT p50 306 ms against 81.

## What the code says (before any test)

- A lookup uses at most the prompt's length minus one, rounded down to the alignment (crates/resin-core/src/resources/
  prefix.rs find, match_len): a prompt must keep at least one token to compute. An entry at the prompt's own length is
  never usable by the same prompt.
- Layouts with per-sequence state (Inkling: a STATE group) publish only materialized state snapshots
  (paged_kv.rs publish refuses live state; publish_ready_prefixes publishes ready snapshot reservations). A prefill
  step reserves a snapshot only at its own end, and only when that end is aligned (paged_kv.rs reserve_state_snapshots);
  decode steps reserve at the aligned boundaries they cross. So a prompt that fits one prefill chunk gets at most one
  snapshot from its prefill, at its own end: a repeat of it can never use it; a prompt sharing only its first S tokens
  can use a snapshot only if one of the first prompt's step ends is an aligned point at or below S (a chunk end:
  multiples of the 8,192-token chunk).
- Conversation turns (AgentX) do match: the next turn's prompt extends the last, and the last turn's decode steps left
  snapshots inside the reply. That is why the fixed benchmark's hit rates are equal (0.208 against 0.216).
- Layouts without state publish at aligned resident lengths (paged_kv.rs publish), so whether a repeat hits depends on
  where publication happens relative to length - 1: the reproducer measures it for both kinds.

## The reproducer (CPU, engine/resin/tests/test_prefix_reuse_points.py): predictions before running

Toy layouts with alignment 2: full context; full context + a STATE group (as Inkling: state_tracking_interval 2). One
request completes, then the second is submitted; the measure is the second's cached tokens.

| Case | Full context | With state (Inkling-like) |
|---|---|---|
| the same 9-token prompt again, one chunk | 8 | 0 |
| the same 8-token prompt again, one chunk | 6 | 0 |
| 20 shared tokens + 3 different, one chunk (64) | 0 | 0 |
| 20 shared tokens + 3 different, chunks of 8 | 16 | 16 |

Wrong if: the state layout's repeat hits (then the cap is not the cause on Inkling), or the chunk-8 shared case misses
(then chunk ends do not snapshot as read).

### Measured, first run (Modal CPU, lane-inkling-loop, uncommitted test as above)

| Case | Full context | With state |
|---|---|---|
| the same 9-token prompt again | 8 (predicted 8) | **8 (predicted 0)** |
| the same 8-token prompt again | 6 (6) | 0 (0) |
| 20 shared + 3 different, one chunk | 0 (0) | 0 (0) |
| 20 shared + 3 different, chunks of 8 | 16 (16) | **0 (predicted 16)** |

Two predictions wrong, and they point at one mechanism I had missed (paged_kv.rs cache_prefix): a published prefix is
**retained** only for full-history layouts, a key another request already shares, or a multiple of the checkpoint
interval (`retain = full_history || is_shared || len % checkpoint_interval == 0`); otherwise it is transient, and a
request's newer prefix removes its older one (latest_prefixes / remove_transient). So with state (or any window
retention) each request keeps only its latest snapshot: the chunk-end snapshots at 8 and 16 were dropped when the
request moved on (0, not 16), and the repeat of 9 tokens found the request's last snapshot at 8 (8, not 0). The repeat
of 8 finds only the snapshot at 8, the prompt's own end, which a lookup capped at 7 cannot use. On the e2e load the
latest snapshot sits past the prompt, in the reply, so a re-sent prompt never matches: 0 of 1,018.

### Second run: predictions (written before it), sliding-window layout (DeepSeek's kind) and the checkpoint interval

| Case | Window (no state) | State |
|---|---|---|
| the same 9-token prompt again | 8 | 8 |
| the same 8-token prompt again | 0 | 0 |
| 20 shared + 3 different, chunks of 8 | 0 | 0 |
| the same, checkpoint interval 8 | 16 | 16 |
| the same 8-token prompt again after a 4-token reply | 0 | 0 |

### Second run, measured: every prediction held

Window (no state): 8, 0, 0, 16, 0; state: 8, 0, 0, 16, 0 (the rows above, in order). The window layout (DeepSeek's
kind) behaves exactly as the state layout (Inkling's): both keep only a request's latest snapshot.

## The whole mechanism, from the code and the two runs

1. The planner already cuts a prompt's last prefill step at the last aligned point strictly below its end (planning.rs
   schedule_rows: "a cached request must replay at least one token", on unless RESIN_STACK_NO_TAIL_SPLIT=1), so a
   snapshot is reserved there (the repeat of 9 tokens finds it at 8).
2. That snapshot is **transient**: cache_prefix retains a published prefix only for full-history layouts, a key another
   request already shares, or a multiple of prefix_cache_checkpoint_interval; any later snapshot of the same request
   (the prompt's own aligned end, every aligned point its reply crosses) removes it. The repeat of 8 tokens loses the
   one at 6 to the one at 8 (its own end, which a lookup capped at 7 cannot use); after a reply, the reply's snapshots
   remove it: 0.
3. The engine switch that retains mid-prompt snapshots exists on main: prefix_cache_checkpoint_interval (Engine
   keyword; named settings' `checkpoint_interval`, passed by resin_worker; DeepSeek's frozen-1203 sets 131,072).
   The planner also cuts prefill steps at its multiples, so a multiple below the prompt's end is snapshotted and kept
   (shared 20 with chunks of 8 and interval 8: 16). Inkling's release does not set it. The earlier fix 9d03acda
   (lane-inkling-reuse, "snapshots every N prompt tokens, off by default") is not on main; the switch it describes is.

So on Inkling's e2e load (prompts of about 4,100 tokens, replies of 512): every prompt's tail-split snapshot is removed
by its reply's snapshots, and no interval is set: 0 of 1,018.

## Fix design

- **Repeats and retries (A):** retain the tail-split snapshot, one per prompt: the prompt boundary (the last aligned
  point below the prompt's end) published with retention, like a checkpoint multiple. A repeat then re-reads at most
  the alignment (256 tokens on Inkling: state_tracking_interval's default 256) instead of the whole prompt. Engine change:
  paged_kv.rs cache_prefix's retain rule plus the request's prompt boundary; the xfail tests in
  test_prefix_reuse_points.py flip. Cost: one retained state snapshot per prompt (state pages; the attention history
  pages are the prompt's own, shared).
- **Shared system prompts (B):** the existing interval, as a setting: checkpoint_interval c on Inkling's release. A
  prompt sharing its first S tokens with an earlier one resumes at the last multiple of c at or below S. Cost: prefill
  steps cut at multiples of c (with c = 2,048 and 8,192-token chunks, a long prompt takes 4x the prefill steps), and a
  retained snapshot per multiple. Pick c from measured traffic; gate it like any setting.
- **Mid-chunk snapshots (C, later):** the runner materializes state at interior points without cutting the step; per
  model, no step-count cost.

DeepSeek: the same rules apply (window layout = transient; find's cap); its interval 131,072 retains only every 131,072
tokens, and its scored fixed benchmark is unaffected (AgentX turns continue), but repeats and shared system prompts in
real traffic are.

## The fix (A), built: lane-inkling-loop 5360272c and the eviction order after it

A snapshot published from a prefill step that does not sample is inside the prompt; each request keeps its newest such
snapshot as a candidate, and when it publishes its first snapshot past the prompt, the candidate is retained instead of
removed (paged_kv.rs prompt_boundaries). Chunk ends inside the prompt still give way, so a prompt pins one boundary.
Retained boundaries are LRU entries that live allocations evict on demand (allocate_with_eviction), and they are placed
first in line to evict (prefix.rs retain_evicting_first): a boundary helps only a repeat of its prompt, so under
pressure it goes before any conversation's newer snapshot, and a hit moves it back up.

### Pool cost per retained boundary on Inkling (prediction, before any GPU run)

Inkling-2-Mini (runs/inkling-2-mini-h200x1-1203-120912/artifacts/model_config.json): 24 layers looped to 48 visits (6 +
12 x 3 + 6), 20 of 24 layers local with a 1,024-token window, KV 8 heads x 128 dims, bf16: 4 KiB per token per visit.
A boundary B shares its global pages with the request's newer snapshot; what it pins alone is its local window
[B - 1023, B] where the newer snapshot's window no longer covers it, plus one state block (the 4-tap convolution
state, under 1 MiB) and the drafter's local window.
- A reply of r tokens after the prompt leaves min(1,024, r + up to 256) tokens of B's window unshared: with 512-token
  replies about 768 tokens x 40 local visits x 4 KiB = **about 120 MiB per boundary (about 3 parents of 40 MiB)**;
  with replies of 1,024 tokens or more, the whole window, about 160 MiB (4 parents).
- The e2e load's 100 distinct prompts: about 12 GiB, about 300 of the 2,545 parents (12%), against 16 live requests
  of about 4.6k tokens each; it fits, and live work evicts boundaries first.
- AgentX at 16 users is eviction-bound: boundaries are evicted first, so its hit rate should move by at most 0.02.

| Load | Measure | Prediction | Wrong if |
|---|---|---|---|
| e2e 4,096/512 at 16 users | our hit rate | 0.90-0.96 (vLLM 0.956) | under 0.8 |
| e2e | TTFT p50 | 0.08-0.15 s (from 0.306) | over 0.2 s |
| e2e | prefix entries held | up to about 100 boundaries + latest snapshots | |
| fixed benchmark (AgentX) at 16 users | hit rate | 0.19-0.23 (release 0.208) | under 0.18 |

### The fix's quality gate: prediction (committed 2026-12-04 00:26:39 PST in 75d27af5, after the sessions were queued, before
any result)

Engine b49eb730 + the fix (lane-inkling-reuse-release 7e2422c6), setting release, main ba0b84ba's launcher
(arc.steps chain, drivers/gate-reuse-release.log): GSM8K + MATH-500, HumanEval at 32k, the 68 long prompts, GSM8K over
HTTP. The gate is greedy; the fix only changes which prefixes a request resumes from, so differences come from
resumed against recomputed state, within the engine's run-to-run spread (tonight: HumanEval 152-155 of 164 on one
config; long prompts 59-64 across orders on main's engine, s.d. about 2).

| Check | Prediction | Wrong if |
|---|---|---|
| GSM8K | 96.3-97.0 (release 96.74) | under 95.8 |
| MATH-500 | 95.8-97.0 (release 96.8) | under 95.1 |
| HumanEval at 32k | 152-156 of 164 | under 150 |
| 68 long prompts | 58-64 | under 57 |
| GSM8K over HTTP | 96.2-97.0 | under 95.8 |
