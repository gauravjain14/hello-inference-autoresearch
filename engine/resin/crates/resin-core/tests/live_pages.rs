//! A decoding request's own pages stay its own across state snapshots (docs/inkling_acceptance.md, "the decode bug").
//!
//! Inkling-2-Mini's decode disagreed with a fresh prefill of the same text by up to 37 nats after 256-token state
//! checkpoints. The cause: a checkpoint published after the request had already written past it (a verify block, or a
//! continuation, crossed it) froze the sliding-window ring page holding those positions; the request's next write then
//! copied that page on write into a fresh page, and nothing copies a replaced page's contents, so the positions were
//! lost. This drives the engine's cache through Inkling-like layouts (128-token pages; full-context KV, a sliding
//! window of window + chunk - 1 tokens read 1,024 back, the drafter's full and windowed groups, recurrent state; 256-token
//! state tracking) over a sweep of prompt lengths around page and 256-token boundaries, one token or 8-token blocks a
//! step, with and without overlapped continuations, one request or four sharing a prefix; after every step: no two of a
//! row's logical blocks share an address, no snapshot destination is a live address, and a block the row has written
//! part of keeps its address (a ring page replaced before its block is written loses nothing). Debug builds also check
//! the planner's invariant (`CachePoolError::LiveBlockCopy`) at every write.
//!
//! Checkpoints share only their read window (`CachePool::share_request_window`): the rest of the ring names a
//! placeholder page, so no checkpoint is dropped for a part-written block and a cached checkpoint pins its window, not
//! the whole ring. Also swept: accepted lengths varying 1-8 a step, a second turn resuming from a decode checkpoint, a
//! drafter window unlike the target's, and a retracted request's readmission.

use resin_core::engine::{
    EngineCore, Error, ExecutionPlan, OwnedTokenRows, Runner, RunnerConfig, SchedulerConfig, Submission,
};
use resin_core::resources::kv::{KvGroupFamily, KvGroupLayout, KvLayout, KvRetention};
use std::collections::HashMap;
use std::num::NonZeroU32;

const PAGE: u32 = 128;
const CHUNK: u32 = 8192;
const WINDOW: u32 = 1024;

/// Echoes `accepted` next tokens a decode row (1 for each prefill row), and reports every state checkpoint the step
/// reached, interior ones included (as Inkling's runner does).
#[derive(Default)]
struct Model {
    plans: Vec<ExecutionPlan<&'static str>>,
    checkpoints: Vec<u64>,
    accepted: usize,
    /// When set, the tokens a decode row accepts cycle through it, one entry a row-step (as speculative decoding
    /// varies), instead of `accepted`.
    pattern: Vec<usize>,
    calls: usize,
}

impl Runner<&'static str> for Model {
    fn forward(&mut self, plan: ExecutionPlan<&'static str>) -> Result<OwnedTokenRows, Error> {
        let mut ids = Vec::new();
        let mut offsets = vec![0u32];
        for (row, range) in plan.token_indptr.windows(2).enumerate() {
            let last = plan.token_ids[range[1] as usize - 1];
            let n = if plan.row_phases[row] != resin_core::Phase::Decode {
                1
            } else if self.pattern.is_empty() {
                self.accepted.max(1)
            } else {
                self.calls += 1;
                self.pattern[self.calls % self.pattern.len()].max(1)
            };
            ids.extend((1..=n as u32).map(|k| last + k));
            offsets.push(ids.len() as u32);
        }
        self.checkpoints.clear();
        for group in plan.cache_groups.iter() {
            if let Some(state) = &group.state {
                for slot in &state.checkpoint_slots {
                    let row = slot.row as usize;
                    let input = plan.token_indptr[row + 1] - plan.token_indptr[row];
                    let emitted = offsets[row + 1] - offsets[row];
                    let decode = plan.row_phases[row] == resin_core::Phase::Decode;
                    let valid = plan.context_lengths[row] + input + if decode { emitted - 1 } else { 0 };
                    if plan.context_lengths[row] < slot.prefix_length
                        && slot.prefix_length <= valid
                        && !self.checkpoints.contains(&slot.reservation_id)
                    {
                        self.checkpoints.push(slot.reservation_id);
                    }
                }
            }
        }
        self.plans.push(plan);
        Ok(OwnedTokenRows::new(ids, offsets).unwrap())
    }
    fn state_checkpoints(&self) -> &[u64] {
        &self.checkpoints
    }
    fn release(&mut self, _ids: &[u64]) -> Result<(), Error> {
        Ok(())
    }
}

fn window(read: u32, packing: u32) -> KvGroupLayout {
    // Inkling's ring: the read window plus a prefill chunk (resin_models_cuda/inkling2/cache.py).
    KvGroupLayout::new(PAGE, packing, KvRetention::SlidingWindow { tokens: NonZeroU32::new(read + CHUNK - 1).unwrap() })
        .unwrap()
        .with_read_window_tokens(read)
        .unwrap()
}

/// One engine setting of the sweep.
#[derive(Clone, Debug)]
struct Shape {
    accepted: u32,
    /// Accepted tokens a decode row-step, cycled (empty: always `accepted`).
    pattern: Vec<usize>,
    overlap: bool,
    drafter: bool,
    /// The drafter's read window (Inkling's equals the target's; a different one checks per-group windows).
    draft_window: u32,
    /// Cache slabs (8,192 by default: no pressure).
    capacity: u32,
    retract_restore: bool,
}

impl Shape {
    fn new(accepted: u32, overlap: bool, drafter: bool) -> Self {
        Self {
            accepted,
            pattern: Vec::new(),
            overlap,
            drafter,
            draft_window: WINDOW,
            capacity: 8192,
            retract_restore: false,
        }
    }

    /// Per cache group (layout order), the read window (None: full context or recurrent state).
    fn windows(&self) -> Vec<Option<u32>> {
        if self.drafter {
            vec![None, Some(WINDOW), None, Some(self.draft_window), None]
        } else {
            vec![None, Some(WINDOW), None]
        }
    }
}

/// Inkling's five groups (target full and local, drafter full and local, recurrent state) with uneven packings, or
/// the three-group core (`drafter` false).
fn inkling_like_engine(shape: &Shape) -> EngineCore<&'static str> {
    let accepted = shape.accepted.max(shape.pattern.iter().copied().max().unwrap_or(0) as u32);
    let mut groups = vec![KvGroupLayout::new(PAGE, 4, KvRetention::FullContext).unwrap(), window(WINDOW, 1)];
    if shape.drafter {
        groups.push(KvGroupLayout::new(PAGE, 32, KvRetention::FullContext).unwrap());
        groups.push(window(shape.draft_window, 32));
    }
    groups.push(KvGroupLayout::new_with_family(PAGE, 16, KvRetention::FullContext, KvGroupFamily::State).unwrap());
    let mut engine = EngineCore::new(
        RunnerConfig {
            cache_layout: Some(KvLayout::new(shape.capacity, groups).unwrap()),
            continuation_prefill: true,
            max_accepted_per_step: accepted,
            ..Default::default()
        },
        4,
        1 << 20,
        SchedulerConfig {
            prefill_chunk_size: NonZeroU32::new(CHUNK).unwrap(),
            schedule_conservativeness: if shape.capacity < 8192 { 0.0 } else { SchedulerConfig::default().schedule_conservativeness },
            ..Default::default()
        },
        true,
    )
    .unwrap();
    engine.set_retract_restore(shape.retract_restore);
    engine.enable_metrics().unwrap();
    engine
}

/// Every live address of `row` in every non-state group: (group, logical block) -> (slab, slot). Live: a block holding
/// a position the step's queries can read (within the group's read window of the row's context) or will write; the
/// older blocks a sliding-window ring still lists are never read, and a window-only snapshot names one placeholder at
/// all of them.
fn live_blocks(
    plan: &ExecutionPlan<&'static str>,
    row: usize,
    windows: &[Option<u32>],
) -> HashMap<(usize, u32), (u32, u32)> {
    let mut out = HashMap::new();
    let context = plan.context_lengths[row];
    for (g, group) in plan.cache_groups.iter().enumerate() {
        if group.state.is_some() {
            continue;
        }
        let first_read = windows.get(g).copied().flatten().map_or(0, |read| (context + 1).saturating_sub(read));
        let (lo, hi) = (group.block_indptr[row] as usize, group.block_indptr[row + 1] as usize);
        let first = group.block_table_start_indices[row];
        for (k, i) in (lo..hi).enumerate() {
            let logical = first + k as u32;
            if (logical + 1) * PAGE > first_read {
                out.insert((g, logical), (group.block_slab_ids[i], group.block_slotnums[i]));
            }
        }
    }
    out
}

/// After one step's plan: per row, no shared addresses between its blocks, no snapshot on a live address, and every
/// block it kept since its previous step at the same address.
fn check_plan(
    plan: &ExecutionPlan<&'static str>,
    kept: &mut HashMap<u64, HashMap<(usize, u32), (u32, u32)>>,
    step: usize,
    windows: &[Option<u32>],
) -> Result<(), String> {
    for (row, &sequence) in plan.sequence_ids.iter().enumerate() {
        let live = live_blocks(plan, row, windows);
        let context = plan.context_lengths[row];
        let mut seen: HashMap<(u32, u32), (usize, u32)> = HashMap::new();
        for (&key, &addr) in &live {
            if let Some(other) = seen.insert(addr, key) {
                return Err(format!("step {step} row {row} (context {context}): blocks {other:?} and {key:?} share {addr:?}"));
            }
        }
        for group in plan.cache_groups.iter() {
            if let Some(state) = &group.state {
                for slot in state.checkpoint_slots.iter().filter(|slot| slot.row as usize == row) {
                    let addr = (slot.destination_slab_id, slot.destination_slotnum);
                    if seen.contains_key(&addr) {
                        return Err(format!(
                            "step {step} row {row} (context {context}): snapshot for prefix {} on live address {addr:?}",
                            slot.prefix_length
                        ));
                    }
                }
            }
        }
        if let Some(before) = kept.get(&sequence) {
            for (&key, &addr) in &live {
                // A ring page may be replaced (copied on write) before the row writes its block; once the row has
                // written positions of a block (context past the block's start), the block must stay where they are.
                if let Some(&was) = before.get(&key)
                    && was != addr
                    && context > key.1 * PAGE
                {
                    return Err(format!(
                        "step {step} row {row} (context {context}): block {key:?} moved from {was:?} to {addr:?}"
                    ));
                }
            }
        }
        kept.insert(sequence, live);
    }
    Ok(())
}

/// State checkpoints over one run: published, dropped because they would freeze a ring page written past them,
/// dropped because a wide lease may have overwritten their read window.
#[derive(Clone, Copy, Debug, Default)]
struct Checkpoints {
    published: u64,
    dropped_ring: u64,
    dropped_window: u64,
    window_only: u64,
}

/// Decode `reply` tokens after each prompt (all submitted together), checking every step's plan.
fn run(prompts: &[Vec<u32>], reply: usize, accepted: u32, overlap: bool, drafter: bool) -> Result<(), String> {
    run_counting(prompts, reply, accepted, overlap, drafter).map(|_| ())
}

fn run_counting(
    prompts: &[Vec<u32>],
    reply: usize,
    accepted: u32,
    overlap: bool,
    drafter: bool,
) -> Result<Checkpoints, String> {
    run_shape(prompts, reply, &Shape::new(accepted, overlap, drafter)).map(|(c, _)| c)
}

/// `run_counting` for any shape; also returns the engine's metrics.
fn run_shape(
    prompts: &[Vec<u32>],
    reply: usize,
    shape: &Shape,
) -> Result<(Checkpoints, resin_core::metrics::EngineMetricsSnapshot), String> {
    let mut engine = inkling_like_engine(shape);
    let mut model = Model { accepted: shape.accepted as usize, pattern: shape.pattern.clone(), ..Default::default() };
    let mut kept = HashMap::new();
    let mut step = 0;
    let requests = submit(&mut engine, prompts, reply);
    drive(&mut engine, &mut model, &mut kept, &mut step, shape)?;
    for request in requests {
        request.take_result().map_err(|e| format!("{e}"))?;
    }
    finish(engine, model)
}

fn submit(
    engine: &mut EngineCore<&'static str>,
    prompts: &[Vec<u32>],
    reply: usize,
) -> Vec<resin_core::engine::RequestHandle> {
    prompts
        .iter()
        .map(|prompt| {
            let mut submission = Submission::new(prompt.clone(), "inkling-like");
            submission.max_output_tokens = Some(reply);
            engine.submit(submission).unwrap()
        })
        .collect()
}

/// Step the engine until it drains, checking every step's plan.
fn drive(
    engine: &mut EngineCore<&'static str>,
    model: &mut Model,
    kept: &mut HashMap<u64, HashMap<(usize, u32), (u32, u32)>>,
    step: &mut usize,
    shape: &Shape,
) -> Result<(), String> {
    let windows = shape.windows();
    let overlap = shape.overlap;
    let limit = *step + 100_000;
    while engine.has_work() {
        *step += 1;
        let step_now = *step;
        if step_now > limit {
            return Err(format!("no progress: still working after {} steps", step_now - (limit - 100_000)));
        }
        let decode = engine.next_phase().map_err(|e| format!("{e}"))? == Some(resin_core::Phase::Decode);
        if !(overlap && decode) {
            engine.step(model).map_err(|e| format!("step {step_now}: {e}"))?;
            if let Some(plan) = model.plans.last() {
                check_plan(plan, kept, step_now, &windows)?;
            }
            continue;
        }
        let Some(plan) = engine.prepare_overlap_step(model, None).map_err(|e| format!("step {step_now}: {e}"))? else {
            continue;
        };
        if engine.retain_continuation(&plan) {
            let successor = engine.continuation_plan().map_err(|e| format!("step {step_now}: {e}"))?;
            let output = model.forward(plan).unwrap();
            check_plan(model.plans.last().unwrap(), kept, step_now, &windows)?;
            engine
                .complete_continuing_step_with(model, Ok(output.view()), Ok)
                .map_err(|e| format!("step {step_now} (continuing): {e}"))?;
            if let Some(successor) = successor {
                *step += 1;
                let step_now = *step;
                let output = model.forward(successor).unwrap();
                check_plan(model.plans.last().unwrap(), kept, step_now, &windows)?;
                engine
                    .complete_step_with(model, Ok(output.view()), Ok)
                    .map_err(|e| format!("step {step_now}: {e}"))?;
            }
        } else {
            let output = model.forward(plan).unwrap();
            check_plan(model.plans.last().unwrap(), kept, step_now, &windows)?;
            engine
                .complete_step_with(model, Ok(output.view()), Ok)
                .map_err(|e| format!("step {step_now}: {e}"))?;
        }
    }
    Ok(())
}

fn finish(
    mut engine: EngineCore<&'static str>,
    mut model: Model,
) -> Result<(Checkpoints, resin_core::metrics::EngineMetricsSnapshot), String> {
    let metrics = engine.prefix_cache_metrics().unwrap_or_default();
    if metrics.live_block_copies != 0 || metrics.live_block_evictions != 0 {
        return Err(format!(
            "{} copy-on-write replacements and {} guard evictions of written pages",
            metrics.live_block_copies, metrics.live_block_evictions
        ));
    }
    let snapshot = engine.metrics_snapshot().ok_or("engine metrics are enabled")?;
    engine.close(&mut model).map_err(|e| format!("{e}"))?;
    Ok((
        Checkpoints {
            published: metrics.state_checkpoints_published,
            dropped_ring: metrics.state_checkpoints_dropped_ring,
            dropped_window: metrics.state_checkpoints_dropped_window,
            window_only: metrics.state_checkpoints_window_only,
        },
        snapshot,
    ))
}

fn prompt(length: u32, salt: u32) -> Vec<u32> {
    (0..length).map(|t| 1000 + salt * 100_000 + t).collect()
}

#[test]
fn prompt_with_a_short_last_chunk_keeps_its_live_pages() {
    // Prompt 1 of the GPU check: 16,460 tokens (chunks 8,192 / 8,192 / 76). Before the fix, 8-token blocks crossed the
    // 16,640 checkpoint before it was published: block (1, 130) moved after 16,640..16,643 were written.
    for (accepted, overlap) in [(1, false), (8, false), (1, true), (8, true)] {
        run(&[prompt(16_460, 0)], 600, accepted, overlap, true)
            .unwrap_or_else(|e| panic!("accepted {accepted}, overlap {overlap}: {e}"));
    }
}

#[test]
fn a_sweep_of_prompt_lengths_keeps_live_pages() {
    for base in [16_384u32, 16_640] {
        for offset in [-130i32, -129, -128, -2, -1, 0, 1, 2, 76, 127, 128, 129, 255, 256] {
            let length = (base as i32 + offset) as u32;
            for (accepted, overlap) in [(1, false), (8, false), (1, true), (8, true)] {
                for drafter in [false, true] {
                    run(&[prompt(length, 0)], 600, accepted, overlap, drafter).unwrap_or_else(|e| {
                        panic!("prompt {length}, accepted {accepted}, overlap {overlap}, drafter {drafter}: {e}")
                    });
                }
            }
        }
    }
}

#[test]
fn four_requests_sharing_a_prefix_keep_their_live_pages() {
    // The first 16,384 tokens shared, tails of 76, 261, 317 and 0 tokens (the GPU check's prompts 1-3 and an aligned
    // one), decoded together.
    let shared = prompt(16_384, 0);
    let prompts: Vec<Vec<u32>> = [76u32, 261, 317, 0]
        .iter()
        .enumerate()
        .map(|(salt, &tail)| {
            let mut p = shared.clone();
            p.extend(prompt(tail, salt as u32 + 1));
            p.push(7 + salt as u32);
            p
        })
        .collect();
    for (accepted, overlap) in [(1, false), (8, false), (1, true), (8, true)] {
        run(&prompts, 600, accepted, overlap, true)
            .unwrap_or_else(|e| panic!("accepted {accepted}, overlap {overlap}: {e}"));
    }
}

#[test]
fn checkpoint_publication_share_by_shape() {
    // Not an assertion on the share: the record of how many 256-token checkpoints each shape publishes and drops
    // (printed with --nocapture as "test checkpoints:" lines), prefill chunks included, over a 2,048-token reply.
    for length in [16_319u32, 16_384, 16_460, 16_645, 16_701, 40_000] {
        for (accepted, overlap) in [(1, false), (8, false), (1, true), (8, true)] {
            let c = run_counting(&[prompt(length, 0)], 2048, accepted, overlap, true)
                .unwrap_or_else(|e| panic!("prompt {length}, accepted {accepted}, overlap {overlap}: {e}"));
            println!(
                "test checkpoints: prompt {length} accepted {accepted} overlap {overlap}: published {} dropped_ring {} \
                 dropped_window {} window_only {}",
                c.published, c.dropped_ring, c.dropped_window, c.window_only
            );
        }
    }
}

/// Speculative decoding's accepted lengths vary step to step (1 to 8 here, cycled), so a checkpoint is usually crossed
/// part-way through a block. Every checkpoint is still published, sharing only its read window, and no live page moves.
/// (Without overlap: this test model's checkpoint receipts assume the planned acceptance, which an overlapped successor
/// planned before its predecessor's varied acceptance is known does not match; overlap is swept at fixed acceptance.)
#[test]
fn varied_accepted_lengths_publish_every_checkpoint_and_keep_live_pages() {
    let pattern = vec![3, 8, 1, 5, 2, 7, 4, 6, 8, 1, 2];
    for length in [16_319u32, 16_460, 16_701, 40_000] {
        for overlap in [false] {
            let shape = Shape { pattern: pattern.clone(), ..Shape::new(8, overlap, true) };
            let (c, _) = run_shape(&[prompt(length, 0)], 1100, &shape)
                .unwrap_or_else(|e| panic!("prompt {length}, overlap {overlap}: {e}"));
            println!(
                "test checkpoints: prompt {length} varied overlap {overlap}: published {} dropped_ring {} \
                 dropped_window {} window_only {}",
                c.published, c.dropped_ring, c.dropped_window, c.window_only
            );
            assert_eq!(c.dropped_ring, 0, "prompt {length}, overlap {overlap}: {c:?}");
            assert_eq!(c.window_only, c.published, "prompt {length}, overlap {overlap}: {c:?}");
            assert!(c.published >= 4, "prompt {length}, overlap {overlap}: decode checkpoints published: {c:?}");
        }
    }
}

/// A conversation's second turn (the first turn's prompt and reply plus 300 new tokens) resumes from the last decode
/// checkpoint of the first turn, past its prompt, then decodes across the next checkpoints; no live page moves in
/// either turn.
#[test]
fn a_second_turn_resumes_from_a_decode_checkpoint_and_keeps_live_pages() {
    for overlap in [false, true] {
        // Overlapped continuations at a fixed 8 accepted (see the varied-length test).
        let pattern = if overlap { Vec::new() } else { vec![3, 8, 1, 5, 2, 7, 4, 6] };
        let shape = Shape { pattern, ..Shape::new(8, overlap, true) };
        let mut engine = inkling_like_engine(&shape);
        let mut model = Model { accepted: 8, pattern: shape.pattern.clone(), ..Default::default() };
        let (mut kept, mut step) = (HashMap::new(), 0);
        let first = prompt(16_460, 0);
        let turn = submit(&mut engine, std::slice::from_ref(&first), 700);
        drive(&mut engine, &mut model, &mut kept, &mut step, &shape).unwrap_or_else(|e| panic!("turn 1: {e}"));
        let reply = turn[0].take_result().unwrap();
        let mut second = first.clone();
        second.extend(&reply);
        second.extend(prompt(300, 9));
        let before = engine.metrics_snapshot().unwrap().cached_tokens;
        let turn = submit(&mut engine, std::slice::from_ref(&second), 700);
        drive(&mut engine, &mut model, &mut kept, &mut step, &shape).unwrap_or_else(|e| panic!("turn 2: {e}"));
        turn[0].take_result().unwrap();
        let resumed = engine.metrics_snapshot().unwrap().cached_tokens - before;
        let history = (first.len() + reply.len()) as u64;
        println!("test second turn: overlap {overlap}: prompt {} reply {} resumed {resumed}", first.len(), reply.len());
        assert!(
            resumed > first.len() as u64 && resumed > history - 256 - 1,
            "overlap {overlap}: turn 2 resumed at {resumed}, turn 1 ended at {history} (prompt {})",
            first.len()
        );
        finish(engine, model).unwrap_or_else(|e| panic!("overlap {overlap}: {e}"));
    }
}

/// The drafter's windowed group reads a shorter window than the target's: each group's checkpoint share follows its
/// own read window.
#[test]
fn a_drafter_window_unlike_the_target_window_keeps_live_pages() {
    for draft_window in [512u32, 2048] {
        for length in [16_460u32, 16_701] {
            for overlap in [false, true] {
                let pattern = if overlap { Vec::new() } else { vec![2, 8, 5, 1, 7] };
                let shape = Shape { pattern, draft_window, ..Shape::new(8, overlap, true) };
                let (c, _) = run_shape(&[prompt(length, 0)], 900, &shape).unwrap_or_else(|e| {
                    panic!("draft window {draft_window}, prompt {length}, overlap {overlap}: {e}")
                });
                assert_eq!(c.dropped_ring, 0, "draft window {draft_window}: {c:?}");
            }
        }
    }
}

/// Two decoding requests outgrow a small pool: one is retracted mid-decode and readmitted (RESIN_RETRACT_RESTORE on);
/// no live page moves before or after. Under this pressure the pool evicts every cached checkpoint before it retracts,
/// so the readmission finds none to restore and replays from token 0 (the restore itself is covered by
/// tests/engine.rs, the_readmission_restore_changes_no_output_and_replays_no_more).
#[test]
fn a_retracted_request_restores_and_keeps_live_pages() {
    let (mut retracted, mut restored) = (0u64, 0u64);
    for capacity in (196u32..=236).step_by(4) {
        let shape = Shape {
            pattern: vec![3, 8, 1, 5, 2, 7],
            capacity,
            retract_restore: true,
            ..Shape::new(8, false, true)
        };
        let (_, m) = run_shape(&[prompt(10_000, 1), prompt(10_000, 2)], 3000, &shape)
            .unwrap_or_else(|e| panic!("capacity {capacity}: {e}"));
        println!(
            "test retraction: capacity {capacity}: retracted {} restored {} history {} cached {}",
            m.retracted_requests, m.retraction_restored_device_tokens, m.retraction_history_tokens, m.cached_tokens
        );
        retracted += m.retracted_requests;
        restored += m.retraction_restored_device_tokens;
    }
    assert!(retracted > 0, "the sweep retracts: {retracted} (restored {restored})");
}

/// A finished request's cached checkpoints pin their sliding-window read windows, not whole rings: the target's
/// windowed group holds at most 9 pages per cached checkpoint (8 read + the block a consumer starts writing is never
/// held) plus one placeholder, where a whole-ring share held up to 73.
#[test]
fn window_only_checkpoints_pin_their_read_window() {
    let shape = Shape { pattern: vec![3, 8, 1, 5, 2, 7, 4, 6], ..Shape::new(8, false, true) };
    let mut engine = inkling_like_engine(&shape);
    let mut model = Model { accepted: 8, pattern: shape.pattern.clone(), ..Default::default() };
    let (mut kept, mut step) = (HashMap::new(), 0);
    let turn = submit(&mut engine, &[prompt(40_000, 0)], 1100);
    drive(&mut engine, &mut model, &mut kept, &mut step, &shape).unwrap();
    turn[0].take_result().unwrap();
    let metrics = engine.cache_metrics().unwrap();
    let entries = metrics.prefix.as_ref().unwrap().entries;
    let local = metrics.groups[1].occupied_blocks;
    println!("test window pin: {entries} cached checkpoints, target window group holds {local} blocks");
    assert!(entries > 0);
    assert!(local <= entries * 9 + 1, "{local} blocks for {entries} checkpoints");
    finish(engine, model).unwrap();
}
