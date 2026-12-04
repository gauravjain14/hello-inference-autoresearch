//! `SchedulerConfig::prefill_budget_while_decoding`: a cap on each step's
//! prefill tokens while decoders are present.
use resin_core::Phase;
use resin_core::engine::{
    EngineCore, Error, ExecutionPlan, OwnedTokenRows, RequestHandle, Runner, RunnerConfig,
    SchedulerConfig, Submission,
};
use resin_core::resources::kv::{KvGroupLayout, KvLayout, KvRetention};
use std::num::NonZeroU32;

/// One executed plan: its phase and, per row, (sequence, row phase, scheduled tokens).
type Plan = (Phase, Vec<(u64, Phase, u32)>);

/// Echo model: every row returns its last input token + 1.
#[derive(Default)]
struct Model {
    plans: Vec<Plan>,
}

impl Runner<&'static str> for Model {
    fn forward(&mut self, plan: ExecutionPlan<&'static str>) -> Result<OwnedTokenRows, Error> {
        plan.validate()?;
        let mut rows = Vec::new();
        let mut output = Vec::new();
        let mut offsets = vec![0];
        for row in 0..plan.sequence_ids.len() {
            let (start, end) = (plan.token_indptr[row], plan.token_indptr[row + 1]);
            output.push(plan.token_ids[end as usize - 1] + 1);
            offsets.push(output.len() as u32);
            rows.push((plan.sequence_ids[row], plan.row_phases[row], end - start));
        }
        self.plans.push((plan.phase, rows));
        OwnedTokenRows::new(output, offsets)
    }
}

impl Model {
    /// Each executed plan's prefill rows: their scheduled tokens, in row order.
    fn prefill_chunks(&self) -> Vec<Vec<u32>> {
        self.plans
            .iter()
            .map(|(_, rows)| {
                rows.iter()
                    .filter(|row| row.1 == Phase::Prefill)
                    .map(|row| row.2)
                    .collect::<Vec<_>>()
            })
            .filter(|chunks| !chunks.is_empty())
            .collect()
    }
}

fn engine_with(config: SchedulerConfig) -> EngineCore<&'static str> {
    EngineCore::new(
        RunnerConfig {
            cache_layout: Some(
                KvLayout::new(
                    64,
                    vec![KvGroupLayout::new(4, 1, KvRetention::FullContext).unwrap()],
                )
                .unwrap(),
            ),
            continuation_prefill: true,
            mixed_steps: true,
            ..Default::default()
        },
        4,
        256,
        config,
        false,
    )
    .unwrap()
}

fn new_engine(mixed: bool, budget: Option<u32>, chunk: u32) -> EngineCore<&'static str> {
    engine_with(SchedulerConfig {
        prefill_chunk_size: NonZeroU32::new(chunk).unwrap(),
        mixed_steps: mixed,
        prefill_budget_while_decoding: budget.and_then(NonZeroU32::new),
        ..Default::default()
    })
}

fn submit(engine: &mut EngineCore<&'static str>, prompt: u32, outputs: usize) -> RequestHandle {
    let mut input = Submission::new((100..100 + prompt).collect(), "payload");
    input.max_output_tokens = Some(outputs);
    engine.submit(input).unwrap()
}

fn drain(engine: &mut EngineCore<&'static str>, model: &mut Model) {
    for _ in 0..256 {
        if !engine.has_work() {
            assert_eq!(engine.cache_free_parent_count(), Some(64));
            return;
        }
        engine.step(model).unwrap();
    }
    panic!("engine did not drain");
}

/// A decodes (4 output tokens); B (10 tokens) arrives once A decodes.
fn decoder_then_prompt(mixed: bool, budget: Option<u32>) -> Model {
    let mut engine = new_engine(mixed, budget, 8);
    let mut model = Model::default();
    submit(&mut engine, 3, 4);
    assert!(!engine.has_running_decoders());
    engine.step(&mut model).unwrap();
    assert!(engine.has_running_decoders());
    submit(&mut engine, 10, 1);
    drain(&mut engine, &mut model);
    assert!(!engine.has_running_decoders());
    model
}

#[test]
fn the_budget_caps_prefill_only_while_decoders_are_present() {
    // A's own prefill ran with no decoder present: uncapped (3 tokens).
    // Prefill-first steps keep A waiting, so B is capped in every chunk.
    assert_eq!(
        decoder_then_prompt(false, Some(2)).prefill_chunks(),
        [vec![3], vec![2], vec![2], vec![2], vec![2], vec![2]]
    );
    // Mixed steps: A decodes beside B's chunks and finishes after three of
    // them; with no decoder left, B's last chunk is uncapped.
    assert_eq!(
        decoder_then_prompt(true, Some(2)).prefill_chunks(),
        [vec![3], vec![2], vec![2], vec![2], vec![4]]
    );
    // Without a budget the chunk size alone limits B.
    for mixed in [false, true] {
        assert_eq!(
            decoder_then_prompt(mixed, None).prefill_chunks(),
            [vec![3], vec![8], vec![2]]
        );
    }
}

#[test]
fn every_decoder_runs_in_each_mixed_step_however_small_the_budget() {
    let mut engine = new_engine(true, Some(1), 8);
    let mut model = Model::default();
    let decoders: Vec<_> = (0..3).map(|_| submit(&mut engine, 2, 12)).collect();
    engine.step(&mut model).unwrap();
    submit(&mut engine, 5, 1);
    drain(&mut engine, &mut model);
    let mixed: Vec<_> = model
        .plans
        .iter()
        .filter(|(phase, _)| *phase == Phase::Mixed)
        .collect();
    assert_eq!(mixed.len(), 5); // the prompt's 5 tokens, one per step
    for (_, rows) in mixed {
        let decode: Vec<_> = rows
            .iter()
            .filter(|row| row.1 == Phase::Decode)
            .map(|row| (row.0, row.2))
            .collect();
        let expected: Vec<_> = decoders.iter().map(|lease| (lease.id(), 1)).collect();
        assert_eq!(decode, expected);
        assert_eq!(rows.len(), 4);
        assert_eq!(rows[3].1, Phase::Prefill);
        assert_eq!(rows[3].2, 1);
    }
    for lease in decoders {
        assert_eq!(lease.take_result().unwrap().len(), 12);
    }
}

/// A decodes throughout; three 5-token prompts arrive together.
fn three_prompts_beside_a_decoder(mut engine: EngineCore<&'static str>) -> Model {
    let mut model = Model::default();
    submit(&mut engine, 3, 40);
    engine.step(&mut model).unwrap();
    for _ in 0..3 {
        submit(&mut engine, 5, 1);
    }
    drain(&mut engine, &mut model);
    model
}

fn decoder_then_three_prompts(mixed: bool, budget: Option<u32>) -> Model {
    three_prompts_beside_a_decoder(new_engine(mixed, budget, 8))
}

#[test]
fn the_budget_caps_the_total_of_several_prefill_rows() {
    for mixed in [false, true] {
        let chunks = decoder_then_three_prompts(mixed, Some(6)).prefill_chunks();
        assert_eq!(
            chunks,
            [vec![3], vec![5, 1], vec![4, 2], vec![3]],
            "mixed {mixed}"
        );
        // Without a budget, one step takes all three prompts.
        let chunks = decoder_then_three_prompts(mixed, None).prefill_chunks();
        assert_eq!(chunks, [vec![3], vec![5, 5, 5]], "mixed {mixed}");
    }
}

#[test]
fn none_leaves_every_plan_unchanged_whatever_the_trigger() {
    for mixed in [false, true] {
        let default = engine_with(SchedulerConfig {
            prefill_chunk_size: NonZeroU32::new(8).unwrap(),
            mixed_steps: mixed,
            ..Default::default()
        });
        assert_eq!(
            default.scheduler_config().prefill_budget_while_decoding,
            None
        );
        let upstream = three_prompts_beside_a_decoder(default).plans;
        // A coordinator's override has nothing to cap without a budget.
        let mut engine = new_engine(mixed, None, 8);
        engine.set_decoders_present(Some(true));
        assert_eq!(three_prompts_beside_a_decoder(engine).plans, upstream);
        // The budget changes the plans of exactly this workload.
        assert_ne!(decoder_then_three_prompts(mixed, Some(6)).plans, upstream);
    }
}

#[test]
fn an_override_replaces_the_engines_own_decoders() {
    // Decoders elsewhere (a coordinator's override): capped without local decoders.
    let mut engine = new_engine(false, Some(2), 8);
    let mut model = Model::default();
    engine.set_decoders_present(Some(true));
    submit(&mut engine, 5, 1);
    drain(&mut engine, &mut model);
    assert_eq!(model.prefill_chunks(), [vec![2], vec![2], vec![1]]);
    // No decoders anywhere: uncapped despite a local decoder.
    let mut engine = new_engine(false, Some(2), 8);
    let mut model = Model::default();
    submit(&mut engine, 3, 20);
    engine.step(&mut model).unwrap();
    engine.set_decoders_present(Some(false));
    submit(&mut engine, 5, 1);
    drain(&mut engine, &mut model);
    assert_eq!(model.prefill_chunks(), [vec![3], vec![5]]);
}

#[test]
fn a_decode_step_in_flight_counts_as_running_decoders() {
    let mut engine = new_engine(false, Some(2), 8);
    let mut model = Model::default();
    submit(&mut engine, 3, 4);
    engine.step(&mut model).unwrap();
    let plan = engine.prepare_step(&mut model, None).unwrap().unwrap();
    assert_eq!(plan.phase, Phase::Decode);
    assert_eq!(engine.ready_request_count(), 0); // the decoder is in the batch
    assert!(engine.has_running_decoders());
    let output = model.forward(plan).unwrap();
    engine
        .complete_step_with(&mut model, Ok(output.view()), Ok)
        .unwrap();
    assert!(engine.has_running_decoders());
    drain(&mut engine, &mut model);
    assert!(!engine.has_running_decoders());
}

#[test]
fn the_budget_can_change_between_workloads() {
    // One engine serves the same workload three times: budget 6, then 4, then
    // none. Each run plans exactly as a fresh engine with that budget would.
    for mixed in [false, true] {
        let mut engine = new_engine(mixed, Some(6), 8);
        let mut model = three_prompts_beside_a_decoder_on(&mut engine);
        assert_eq!(
            model.prefill_chunks(),
            decoder_then_three_prompts(mixed, Some(6)).prefill_chunks()
        );
        for budget in [Some(4), None] {
            engine.set_prefill_budget_while_decoding(budget.and_then(NonZeroU32::new));
            assert_eq!(
                engine.scheduler_config().prefill_budget_while_decoding,
                budget.and_then(NonZeroU32::new)
            );
            model = three_prompts_beside_a_decoder_on(&mut engine);
            assert_eq!(
                model.prefill_chunks(),
                decoder_then_three_prompts(mixed, budget).prefill_chunks(),
                "mixed {mixed}, budget {budget:?}"
            );
        }
    }
}

/// `three_prompts_beside_a_decoder` on an engine the caller keeps.
fn three_prompts_beside_a_decoder_on(engine: &mut EngineCore<&'static str>) -> Model {
    let mut model = Model::default();
    submit(engine, 3, 40);
    engine.step(&mut model).unwrap();
    for _ in 0..3 {
        submit(engine, 5, 1);
    }
    drain(engine, &mut model);
    model
}

#[test]
fn scheduler_config_reports_the_budget_in_effect() {
    // Within the effective batch budget: the runner's 8-token limit caps a
    // larger budget; a smaller one and None are reported as set, also after a
    // change between workloads.
    let engine = |budget: Option<u32>| {
        EngineCore::<&'static str>::new(
            RunnerConfig {
                cache_layout: Some(
                    KvLayout::new(
                        64,
                        vec![KvGroupLayout::new(4, 1, KvRetention::FullContext).unwrap()],
                    )
                    .unwrap(),
                ),
                continuation_prefill: true,
                mixed_steps: true,
                max_batch_tokens: NonZeroU32::new(8),
                ..Default::default()
            },
            4,
            256,
            SchedulerConfig {
                prefill_budget_while_decoding: budget.and_then(NonZeroU32::new),
                ..Default::default()
            },
            false,
        )
        .unwrap()
    };
    let effective = |engine: &EngineCore<&'static str>| {
        engine
            .scheduler_config()
            .prefill_budget_while_decoding
            .map(NonZeroU32::get)
    };
    assert_eq!(effective(&engine(Some(64))), Some(8));
    assert_eq!(effective(&engine(Some(6))), Some(6));
    assert_eq!(effective(&engine(None)), None);
    let mut changed = engine(Some(6));
    changed.set_prefill_budget_while_decoding(NonZeroU32::new(32));
    assert_eq!(effective(&changed), Some(8));
    changed.set_prefill_budget_while_decoding(NonZeroU32::new(5));
    assert_eq!(effective(&changed), Some(5));
}
