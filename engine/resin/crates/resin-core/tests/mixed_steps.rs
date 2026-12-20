//! Mixed steps (`SchedulerConfig::mixed_steps`): admitted decoders run inside
//! prefill steps.
use resin_core::Phase;
use resin_core::engine::{
    EngineCore, Error, ErrorKind, ExecutionPlan, OwnedTokenRows, RequestHandle, Runner,
    RunnerConfig, SchedulerConfig, Submission,
};
use resin_core::resources::kv::{KvGroupLayout, KvLayout, KvRetention};
use std::num::NonZeroU32;

/// One executed row: (sequence, row phase, context, scheduled tokens, sample).
type Row = (u64, Phase, u32, Vec<u32>, bool);

/// Echo model: a prefill row returns its last input + 1; a decode row accepts
/// `accept` speculative tokens continuing that sequence.
#[derive(Default)]
struct Model {
    plans: Vec<(Phase, Vec<Row>)>,
    accept: u32,
}

impl Runner<&'static str> for Model {
    fn forward(&mut self, plan: ExecutionPlan<&'static str>) -> Result<OwnedTokenRows, Error> {
        plan.validate()?;
        let mut rows = Vec::new();
        let mut output = Vec::new();
        let mut offsets = vec![0];
        for row in 0..plan.sequence_ids.len() {
            let range = plan.token_indptr[row] as usize..plan.token_indptr[row + 1] as usize;
            let tokens = plan.token_ids[range].to_vec();
            let last = *tokens.last().unwrap();
            let phase = plan.row_phases[row];
            let accepted = if phase == Phase::Decode {
                self.accept.max(1)
            } else {
                1
            };
            output.extend((1..=accepted).map(|offset| last + offset));
            offsets.push(output.len() as u32);
            rows.push((
                plan.sequence_ids[row],
                phase,
                plan.context_lengths[row],
                tokens,
                plan.sampling_mask[row],
            ));
        }
        self.plans.push((plan.phase, rows));
        OwnedTokenRows::new(output, offsets)
    }
}

impl Model {
    fn phases(&self) -> Vec<Phase> {
        self.plans.iter().map(|(phase, _)| *phase).collect()
    }

    /// Every executed prefill row, in execution order.
    fn prefill_rows(&self) -> Vec<Row> {
        self.plans
            .iter()
            .flat_map(|(_, rows)| rows.iter().cloned())
            .filter(|row| row.1 == Phase::Prefill)
            .collect()
    }
}

fn layout(capacity: u32, block_tokens: u32) -> KvLayout {
    KvLayout::new(
        capacity,
        vec![KvGroupLayout::new(block_tokens, 1, KvRetention::FullContext).unwrap()],
    )
    .unwrap()
}

fn engine(
    mixed: bool,
    max_batch_tokens: Option<u32>,
    chunk: u32,
    accepted: u32,
    prefix_cache: bool,
) -> EngineCore<&'static str> {
    let engine = EngineCore::new(
        RunnerConfig {
            cache_layout: Some(layout(64, 4)),
            continuation_prefill: true,
            max_accepted_per_step: accepted,
            mixed_steps: true,
            ..Default::default()
        },
        4,
        256,
        SchedulerConfig {
            max_batch_tokens: max_batch_tokens.and_then(NonZeroU32::new),
            prefill_chunk_size: NonZeroU32::new(chunk).unwrap(),
            mixed_steps: mixed,
            ..Default::default()
        },
        prefix_cache,
    )
    .unwrap();
    assert_eq!(engine.mixed_steps(), mixed);
    engine
}

fn input(tokens: Vec<u32>, limit: usize) -> Submission<&'static str> {
    let mut input = Submission::new(tokens, "payload");
    input.max_output_tokens = Some(limit);
    input
}

fn drain(engine: &mut EngineCore<&'static str>, model: &mut Model) {
    for _ in 0..256 {
        if !engine.has_work() {
            return;
        }
        engine.step(model).unwrap();
    }
    panic!("engine did not drain");
}

/// A decodes alone, then B (six tokens, chunk 4) arrives.
fn decoder_then_prefill(mixed: bool) -> (Model, RequestHandle, RequestHandle) {
    let mut engine = engine(mixed, None, 4, 1, false);
    let mut model = Model::default();
    let a = engine.submit(input(vec![1, 2, 3], 4)).unwrap();
    engine.step(&mut model).unwrap();
    let b = engine
        .submit(input(vec![10, 11, 12, 13, 14, 15], 2))
        .unwrap();
    drain(&mut engine, &mut model);
    assert_eq!(engine.cache_free_parent_count(), Some(64));
    (model, a, b)
}

#[test]
fn mixed_steps_off_keeps_upstream_prefill_first_plans() {
    let (model, a, b) = decoder_then_prefill(false);
    let (ia, ib) = (a.id(), b.id());
    let (prefill, decode) = (Phase::Prefill, Phase::Decode);
    assert_eq!(
        model.plans,
        [
            (prefill, vec![(ia, prefill, 0, vec![1, 2, 3], true)]),
            (prefill, vec![(ib, prefill, 0, vec![10, 11, 12, 13], false)]),
            (prefill, vec![(ib, prefill, 4, vec![14, 15], true)]),
            (
                decode,
                vec![
                    (ia, decode, 3, vec![4], true),
                    (ib, decode, 6, vec![16], true)
                ]
            ),
            (decode, vec![(ia, decode, 4, vec![5], true)]),
            (decode, vec![(ia, decode, 5, vec![6], true)]),
        ]
    );
    assert_eq!(a.take_result().unwrap(), [4, 5, 6, 7]);
    assert_eq!(b.take_result().unwrap(), [16, 17]);
}

#[test]
fn mixed_steps_run_admitted_decoders_beside_the_prefill_cohort() {
    let (model, a, b) = decoder_then_prefill(true);
    let (ia, ib) = (a.id(), b.id());
    let (prefill, decode, mixed) = (Phase::Prefill, Phase::Decode, Phase::Mixed);
    assert_eq!(
        model.plans,
        [
            (prefill, vec![(ia, prefill, 0, vec![1, 2, 3], true)]),
            (
                mixed,
                vec![
                    (ia, decode, 3, vec![4], true),
                    (ib, prefill, 0, vec![10, 11, 12, 13], false)
                ]
            ),
            // B's final chunk samples; B is a decode row from the next step.
            (
                mixed,
                vec![
                    (ia, decode, 4, vec![5], true),
                    (ib, prefill, 4, vec![14, 15], true)
                ]
            ),
            (
                decode,
                vec![
                    (ia, decode, 5, vec![6], true),
                    (ib, decode, 6, vec![16], true)
                ]
            ),
        ]
    );
    // Results are unchanged; only the step structure differs.
    assert_eq!(a.take_result().unwrap(), [4, 5, 6, 7]);
    assert_eq!(b.take_result().unwrap(), [16, 17]);
}

#[test]
fn mixed_plan_lists_decode_rows_first_with_their_write_lookahead() {
    let layout = layout(64, 4);
    let mut engine = engine(true, None, 4, 3, false);
    let mut model = Model::default();
    let a = engine.submit(input(vec![1, 2, 3], 8)).unwrap();
    engine.step(&mut model).unwrap();
    let b = engine
        .submit(input(vec![10, 11, 12, 13, 14, 15], 2))
        .unwrap();
    assert_eq!(engine.next_phase().unwrap(), Some(Phase::Mixed));
    let plan = engine.prepare_step(&mut model, None).unwrap().unwrap();
    assert_eq!(engine.next_phase().unwrap(), Some(Phase::Mixed));
    plan.validate().unwrap();
    assert_eq!(plan.phase, Phase::Mixed);
    assert_eq!(plan.row_phases, [Phase::Decode, Phase::Prefill]);
    assert_eq!(plan.num_decode_rows(), 1);
    assert_eq!(plan.sequence_ids, [a.id(), b.id()]);
    assert_eq!(plan.context_lengths, [3, 0]);
    assert_eq!(plan.prefill_lengths, [3, 6]);
    assert_eq!(plan.token_ids, [4, 10, 11, 12, 13]);
    assert_eq!(plan.token_indptr, [0, 1, 5]);
    assert_eq!(plan.sampling_mask, [true, false]);
    assert_eq!(plan.payloads, ["payload", "payload"]);
    // The decode row leases blocks for positions 3..6 (1 token + lookahead 2);
    // the prefill row exactly its chunk. One append slot per scheduled token.
    let group = &plan.cache_groups[0];
    assert_eq!(group.block_indptr, [0, 2, 3]);
    assert_eq!(group.append_block_offsets, [3, 0, 1, 2, 3]);
    plan.validate_cache_layout(&layout, 2).unwrap();
    // The same plan read as homogeneous decode or prefill does not validate.
    let mut wrong = plan.batch.clone();
    wrong.phase = Phase::Decode;
    assert!(wrong.validate().is_err());
    wrong.phase = Phase::Mixed;
    wrong.row_phases = vec![Phase::Prefill, Phase::Decode];
    assert!(wrong.validate().is_err());
    wrong.row_phases = vec![Phase::Decode, Phase::Mixed];
    assert!(wrong.validate().is_err());
    // Wire transport keeps the row phases.
    let restored = resin_core::BatchPlan::decode_wire(&plan.encode_wire().unwrap()).unwrap();
    assert_eq!(restored.phase, Phase::Mixed);
    assert_eq!(restored.row_phases, plan.row_phases);
    let output = model.forward(plan).unwrap();
    engine
        .complete_step_with(&mut model, Ok(output.view()), Ok)
        .unwrap();
}

#[test]
fn decode_rows_count_against_the_shared_token_budget() {
    for (mixed, budget, expected) in [
        // Two decode rows leave 2 of 4 tokens for the prefill chunk.
        (true, 4, vec![Phase::Prefill, Phase::Mixed]),
        // Upstream gives the prefill step the whole budget.
        (false, 4, vec![Phase::Prefill, Phase::Prefill]),
    ] {
        let mut engine = engine(mixed, Some(budget), 8, 1, false);
        let mut model = Model::default();
        let a = engine.submit(input(vec![1], 3)).unwrap();
        let c = engine.submit(input(vec![5], 3)).unwrap();
        engine.step(&mut model).unwrap();
        let b = engine.submit(input((10..20).collect(), 1)).unwrap();
        engine.step(&mut model).unwrap();
        assert_eq!(model.phases(), expected);
        let (_, rows) = model.plans.last().unwrap();
        let tokens: u32 = rows.iter().map(|row| row.3.len() as u32).sum();
        assert_eq!(tokens, budget);
        let prefill = rows.iter().find(|row| row.0 == b.id()).unwrap();
        assert_eq!(prefill.3.len(), if mixed { 2 } else { 4 });
        drain(&mut engine, &mut model);
        assert_eq!(a.take_result().unwrap(), [2, 3, 4]);
        assert_eq!(c.take_result().unwrap(), [6, 7, 8]);
        assert_eq!(b.take_result().unwrap(), [20]);
    }
}

#[test]
fn mixed_steps_are_off_by_default_and_follow_the_scheduler_config() {
    let runner = RunnerConfig {
        cache_layout: Some(layout(64, 4)),
        continuation_prefill: true,
        mixed_steps: true,
        ..Default::default()
    };
    let make = |config| EngineCore::<&'static str>::new(runner.clone(), 4, 256, config, false);
    let mut default = make(SchedulerConfig::default()).unwrap();
    assert!(!default.mixed_steps());
    default.set_mixed_steps(true);
    assert!(default.mixed_steps());
    let mut configured = make(SchedulerConfig {
        mixed_steps: true,
        ..Default::default()
    })
    .unwrap();
    assert!(configured.mixed_steps());
    configured.set_mixed_steps(false);
    assert!(!configured.mixed_steps());
    // The reported settings carry the effective value, not the requested one.
    assert!(!configured.scheduler_config().mixed_steps);
    assert!(default.scheduler_config().mixed_steps);
}

#[test]
fn scheduler_config_reports_the_settings_in_effect() {
    let nz = |value| NonZeroU32::new(value).unwrap();
    let engine = EngineCore::<&'static str>::new(
        RunnerConfig {
            cache_layout: Some(layout(64, 4)),
            continuation_prefill: true,
            max_batch_tokens: Some(nz(48)),
            prefill_chunk_size: Some(nz(8)),
            max_accepted_per_step: 4,
            mixed_steps: true,
            ..RunnerConfig::default()
        },
        4,
        256,
        SchedulerConfig {
            max_batch_tokens: Some(nz(64)),
            prefill_chunk_size: nz(16),
            mixed_steps: true,
            ..Default::default()
        },
        false,
    )
    .unwrap();
    // The runner's limits cap the requested budget and chunk; the decode-row
    // charge defaults to max_accepted_per_step.
    let config = engine.scheduler_config();
    assert_eq!(config.max_batch_tokens, Some(nz(48)));
    assert_eq!(config.prefill_chunk_size, nz(8));
    assert!(config.mixed_steps);
    assert_eq!(config.mixed_decode_cost, Some(nz(4)));
}

#[test]
fn mixed_steps_need_a_runner_that_declares_them() {
    let mut engine = EngineCore::new(
        RunnerConfig {
            cache_layout: Some(layout(64, 4)),
            continuation_prefill: true,
            ..Default::default()
        },
        4,
        256,
        SchedulerConfig {
            mixed_steps: true,
            ..Default::default()
        },
        false,
    )
    .unwrap();
    assert!(!engine.mixed_steps());
    // Requested, but the runner does not declare them: the reported settings say off.
    assert!(!engine.scheduler_config().mixed_steps);
    engine.set_mixed_steps(true);
    assert!(!engine.mixed_steps());
    assert!(!engine.scheduler_config().mixed_steps);
    let mut model = Model::default();
    engine.submit(input(vec![1, 2, 3], 4)).unwrap();
    engine.step(&mut model).unwrap();
    engine.submit(input(vec![10, 11, 12], 2)).unwrap();
    drain(&mut engine, &mut model);
    assert!(!model.phases().contains(&Phase::Mixed));
}

#[test]
fn decode_rows_are_charged_their_verify_rows_by_default() {
    // max_accepted_per_step = 3 (two drafted tokens): each decoder costs 3 of
    // the 8 budget tokens, leaving 2 for the prefill chunk.
    let mut engine = engine(true, Some(8), 8, 3, false);
    let mut model = Model::default();
    engine.submit(input(vec![1], 3)).unwrap();
    engine.submit(input(vec![5], 3)).unwrap();
    engine.step(&mut model).unwrap();
    let b = engine.submit(input((10..20).collect(), 1)).unwrap();
    engine.step(&mut model).unwrap();
    let (phase, rows) = model.plans.last().unwrap();
    assert_eq!(*phase, Phase::Mixed);
    let prefill = rows.iter().find(|row| row.0 == b.id()).unwrap();
    assert_eq!(prefill.3, [10, 11]);
}

#[test]
fn a_configured_decode_cost_replaces_the_verify_row_charge() {
    // Same step as above, with each decoder charged 1 token instead of 3:
    // 6 of the 8 budget tokens remain for the prefill chunk.
    let mut engine = EngineCore::new(
        RunnerConfig {
            cache_layout: Some(layout(64, 4)),
            continuation_prefill: true,
            max_accepted_per_step: 3,
            mixed_steps: true,
            ..Default::default()
        },
        4,
        256,
        SchedulerConfig {
            max_batch_tokens: NonZeroU32::new(8),
            prefill_chunk_size: NonZeroU32::new(8).unwrap(),
            mixed_steps: true,
            mixed_decode_cost: NonZeroU32::new(1),
            ..Default::default()
        },
        false,
    )
    .unwrap();
    let mut model = Model::default();
    engine.submit(input(vec![1], 3)).unwrap();
    engine.submit(input(vec![5], 3)).unwrap();
    engine.step(&mut model).unwrap();
    let b = engine.submit(input((10..20).collect(), 1)).unwrap();
    engine.step(&mut model).unwrap();
    let (phase, rows) = model.plans.last().unwrap();
    assert_eq!(*phase, Phase::Mixed);
    let prefill = rows.iter().find(|row| row.0 == b.id()).unwrap();
    assert_eq!(prefill.3, (10..16).collect::<Vec<_>>());
}

#[test]
fn every_decoder_advances_when_decoders_exceed_the_budget() {
    // Three decoders at 3 tokens each exceed the 4-token budget: all three
    // still advance in every step, and only the prefill row waits.
    let mut engine = engine(true, Some(4), 8, 3, false);
    let mut model = Model::default();
    let decoders: Vec<_> = [1, 5, 9]
        .into_iter()
        .map(|token| engine.submit(input(vec![token], 3)).unwrap())
        .collect();
    engine.step(&mut model).unwrap();
    let late = engine.submit(input(vec![20, 21], 1)).unwrap();
    assert_eq!(engine.next_phase().unwrap(), Some(Phase::Mixed));
    engine.step(&mut model).unwrap();
    let (phase, rows) = model.plans.last().unwrap();
    assert_eq!(*phase, Phase::Decode);
    let ids: Vec<_> = rows.iter().map(|row| row.0).collect();
    let expected: Vec<_> = decoders.iter().map(RequestHandle::id).collect();
    assert_eq!(ids, expected);
    drain(&mut engine, &mut model);
    for (decoder, first) in decoders.iter().zip([2, 6, 10]) {
        assert_eq!(
            decoder.take_result().unwrap(),
            [first, first + 1, first + 2]
        );
    }
    assert_eq!(late.take_result().unwrap(), [22]);
}

#[test]
fn decoders_that_consume_the_budget_defer_prefill_until_they_finish() {
    let mut engine = engine(true, Some(2), 8, 1, false);
    let mut model = Model::default();
    let a = engine.submit(input(vec![1], 3)).unwrap();
    let c = engine.submit(input(vec![5], 3)).unwrap();
    engine.step(&mut model).unwrap();
    let b = engine.submit(input(vec![10, 11, 12], 1)).unwrap();
    // The cohort is mixed, but planning leaves no budget for the prefill row.
    assert_eq!(engine.next_phase().unwrap(), Some(Phase::Mixed));
    drain(&mut engine, &mut model);
    assert_eq!(
        model.phases(),
        [
            Phase::Prefill,
            Phase::Decode,
            Phase::Decode,
            Phase::Prefill,
            Phase::Prefill
        ]
    );
    assert_eq!(a.take_result().unwrap(), [2, 3, 4]);
    assert_eq!(c.take_result().unwrap(), [6, 7, 8]);
    assert_eq!(b.take_result().unwrap(), [13]);
}

#[test]
fn prefill_rows_keep_upstream_chunks_and_checkpoints_inside_mixed_steps() {
    // With prefix caching, chunks stop at the last checkpoint before the prompt
    // end; the prefill row ranges must not depend on the step structure.
    let mut runs = Vec::new();
    for mixed in [false, true] {
        let mut engine = engine(mixed, None, 6, 1, true);
        let mut model = Model::default();
        let a = engine.submit(input(vec![1, 2, 3], 6)).unwrap();
        engine.step(&mut model).unwrap();
        let b = engine.submit(input((10..23).collect(), 2)).unwrap();
        let c = engine.submit(input((30..40).collect(), 2)).unwrap();
        drain(&mut engine, &mut model);
        assert_eq!(model.phases().contains(&Phase::Mixed), mixed);
        let mut rows = model.prefill_rows();
        rows.sort_by_key(|row| (row.0, row.2));
        // Chunk 6 rounds down to the 4-token checkpoint; the final row samples.
        let b_rows: Vec<_> = rows
            .iter()
            .filter(|row| row.0 == b.id())
            .map(|row| (row.2, row.3.len(), row.4))
            .collect();
        assert_eq!(
            b_rows,
            [(0, 4, false), (4, 4, false), (8, 4, false), (12, 1, true)]
        );
        runs.push(rows);
        assert_eq!(a.take_result().unwrap(), [4, 5, 6, 7, 8, 9]);
        assert_eq!(b.take_result().unwrap(), [23, 24]);
        assert_eq!(c.take_result().unwrap(), [40, 41]);
    }
    assert_eq!(runs[0], runs[1]);
}

#[test]
fn mixed_commit_advances_each_row_by_its_phase() {
    let mut engine = engine(true, None, 4, 3, false);
    engine.enable_metrics().unwrap();
    let mut model = Model {
        accept: 3,
        ..Model::default()
    };
    let a = engine.submit(input(vec![1, 2, 3], 10)).unwrap();
    engine.step(&mut model).unwrap();
    let b = engine
        .submit(input(vec![10, 11, 12, 13, 14, 15], 4))
        .unwrap();
    let prefill_before = engine.metrics_snapshot().unwrap().prefill_compute_tokens;

    // Mixed step 1: A accepts 3 speculative tokens; B advances 4 resident tokens silently.
    let events = engine.step(&mut model).unwrap();
    assert_eq!(
        events
            .iter()
            .map(|event| (event.request_id, event.token_id, event.index))
            .collect::<Vec<_>>(),
        [(a.id(), 5, 1), (a.id(), 6, 2), (a.id(), 7, 3)]
    );
    assert_eq!(
        engine.metrics_snapshot().unwrap().prefill_compute_tokens,
        prefill_before + 4
    );

    // Mixed step 2: A continues from its accepted depth; B's last chunk samples.
    let events = engine.step(&mut model).unwrap();
    let (phase, rows) = model.plans.last().unwrap();
    assert_eq!(*phase, Phase::Mixed);
    assert_eq!(
        rows,
        &[
            (a.id(), Phase::Decode, 6, vec![7], true),
            (b.id(), Phase::Prefill, 4, vec![14, 15], true),
        ]
    );
    assert_eq!(
        events
            .iter()
            .map(|event| (event.request_id, event.token_id))
            .collect::<Vec<_>>(),
        [(a.id(), 8), (a.id(), 9), (a.id(), 10), (b.id(), 16)]
    );

    // B finished its prefill and is now a decode row; no prefill is left.
    assert_eq!(engine.next_phase().unwrap(), Some(Phase::Decode));
    engine.step(&mut model).unwrap();
    let (phase, rows) = model.plans.last().unwrap();
    assert_eq!(*phase, Phase::Decode);
    assert_eq!(
        rows,
        &[
            (a.id(), Phase::Decode, 9, vec![10], true),
            (b.id(), Phase::Decode, 6, vec![16], true),
        ]
    );
    drain(&mut engine, &mut model);
    assert_eq!(a.take_result().unwrap(), (4..14).collect::<Vec<_>>());
    assert_eq!(b.take_result().unwrap(), [16, 17, 18, 19]);
    assert_eq!(engine.cache_free_parent_count(), Some(64));
}

#[test]
fn phase_gates_select_the_parts_of_a_mixed_cohort() {
    for mixed in [false, true] {
        let mut engine = engine(mixed, None, 8, 1, false);
        let mut model = Model::default();
        let a = engine.submit(input(vec![1, 2], 4)).unwrap();
        engine.step(&mut model).unwrap();
        let b = engine.submit(input(vec![10, 11], 2)).unwrap();
        assert_eq!(
            engine.next_phase().unwrap(),
            Some(if mixed { Phase::Mixed } else { Phase::Prefill })
        );
        for (gate, expected) in [
            (Some(Phase::Prefill), Some((Phase::Prefill, vec![b.id()]))),
            (
                Some(Phase::Decode),
                mixed.then(|| (Phase::Decode, vec![a.id()])),
            ),
            (
                Some(Phase::Mixed),
                Some(if mixed {
                    (Phase::Mixed, vec![a.id(), b.id()])
                } else {
                    (Phase::Prefill, vec![b.id()])
                }),
            ),
            (
                None,
                Some(if mixed {
                    (Phase::Mixed, vec![a.id(), b.id()])
                } else {
                    (Phase::Prefill, vec![b.id()])
                }),
            ),
        ] {
            let plan = engine.prepare_step(&mut model, gate).unwrap();
            assert_eq!(
                plan.as_ref()
                    .map(|plan| (plan.phase, plan.sequence_ids.clone())),
                expected,
                "mixed={mixed} gate={gate:?}"
            );
            if plan.is_some() {
                let error = engine
                    .complete_step_with(&mut model, Err(Error::rejected("probe")), Ok)
                    .unwrap_err();
                assert_eq!(error.kind, ErrorKind::Rejected);
            }
        }
        drain(&mut engine, &mut model);
        assert_eq!(a.take_result().unwrap(), [3, 4, 5, 6]);
        assert_eq!(b.take_result().unwrap(), [12, 13]);
    }
}

#[test]
fn mixed_plans_are_never_overlapped_or_continued() {
    let mut engine = engine(true, None, 8, 4, false);
    let mut model = Model {
        accept: 4,
        ..Model::default()
    };
    let a = engine.submit(input(vec![1], 40)).unwrap();
    engine.step(&mut model).unwrap();
    let b = engine.submit(input(vec![10, 11, 12], 40)).unwrap();
    let free = engine.cache_free_parent_count().unwrap();
    let plan = engine
        .prepare_overlap_step(&mut model, None)
        .unwrap()
        .unwrap();
    assert_eq!(plan.phase, Phase::Mixed);
    assert!(engine.has_in_flight_step());
    assert!(!engine.has_continuation());
    assert!(!engine.retain_continuation(&plan));
    assert!(engine.continuation_plan().unwrap().is_none());
    // Only the ordinary decode lookahead is leased (positions 1..5: 1 + 3 tokens),
    // not the engine-sized overlap envelope: A grows to two blocks, B takes one.
    assert_eq!(plan.cache_groups[0].block_indptr, [0, 2, 3]);
    assert_eq!(engine.cache_free_parent_count(), Some(free - 2));
    let output = model.forward(plan).unwrap();
    engine
        .complete_step_with(&mut model, Ok(output.view()), Ok)
        .unwrap();
    assert!(!engine.has_in_flight_step());
    // Once only decoders remain, overlap admission resumes for decode plans.
    let plan = engine
        .prepare_overlap_step(&mut model, None)
        .unwrap()
        .unwrap();
    assert_eq!(plan.phase, Phase::Decode);
    assert_eq!(plan.sequence_ids, [a.id(), b.id()]);
    assert!(engine.retain_continuation(&plan));
    let output = model.forward(plan).unwrap();
    engine
        .complete_step_with(&mut model, Ok(output.view()), Ok)
        .unwrap();
}

#[test]
fn kv_pressure_retracts_from_a_mixed_cohort_and_defers_unfit_prefill() {
    let mut engine = EngineCore::new(
        RunnerConfig {
            cache_layout: Some(layout(6, 1)),
            continuation_prefill: true,
            mixed_steps: true,
            ..Default::default()
        },
        4,
        16,
        SchedulerConfig {
            schedule_conservativeness: 0.0,
            mixed_steps: true,
            ..Default::default()
        },
        false,
    )
    .unwrap();
    engine.enable_metrics().unwrap();
    let mut model = Model::default();
    let a = engine.submit(input(vec![1, 2], 4)).unwrap();
    let b = engine.submit(input(vec![5, 6], 4)).unwrap();
    engine.step(&mut model).unwrap();
    // C fits the admission estimate but not beside A's and B's decode growth:
    // the step defers C and runs the decoders alone, retracting nothing.
    let c = engine.submit(input(vec![20], 1)).unwrap();
    engine.step(&mut model).unwrap();
    assert_eq!(
        model.plans.last().unwrap(),
        &(
            Phase::Decode,
            vec![
                (a.id(), Phase::Decode, 2, vec![3], true),
                (b.id(), Phase::Decode, 2, vec![7], true),
            ]
        )
    );
    assert_eq!(engine.metrics_snapshot().unwrap().retracted_requests, 0);
    assert!(!c.done());
    // Next, A's decode growth fails inside the cohort: retraction frees A's
    // pages, after which B and C run as one mixed step.
    drain(&mut engine, &mut model);
    assert_eq!(a.take_result().unwrap(), [3, 4, 5, 6]);
    assert_eq!(b.take_result().unwrap(), [7, 8, 9, 10]);
    assert_eq!(c.take_result().unwrap(), [21]);
    let metrics = engine.metrics_snapshot().unwrap();
    assert!(metrics.retracted_requests >= 1);
    assert!(
        model.phases().contains(&Phase::Mixed),
        "{:?}",
        model.phases()
    );
    assert_eq!(engine.cache_free_parent_count(), Some(6));
}
