use std::num::NonZeroU32;

use crate::{Phase, SequenceStep, TokenRange};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct PlanningConfig {
    pub max_batch_tokens: Option<NonZeroU32>,
    pub prefill_chunk_size: NonZeroU32,
    pub checkpoint_alignment: Option<NonZeroU32>,
    pub checkpoint_interval: u32,
    /// A further cap on the step's prefill tokens, all prefill rows together
    /// (`None`: none). Decode rows are outside it. If it cannot hold the first
    /// prefill row's atomic span, the rows are planned without it, so the cap
    /// never refuses or indefinitely defers a span the batch budget admits.
    pub prefill_token_cap: Option<NonZeroU32>,
    /// A cap on the step's prefill row count (`None`: unbounded). Applied
    /// independently of `prefill_token_cap`; decode rows are outside it.
    pub prefill_row_cap: Option<NonZeroU32>,
    /// The runner can materialize an interior state checkpoint inside a single
    /// prefill step, so the final chunk runs to `prefill_length` without
    /// splitting off a separate tail step.
    pub interior_prefill_checkpoints: bool,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct RequestProgress {
    pub phase: Phase,
    pub prefill_length: u32,
    pub logical_context: u32,
    pub sample_at_prefill_end: bool,
    /// Half-open token ranges which must be processed in one prefill row.
    pub atomic_prefill_spans: Vec<(u32, u32)>,
    /// A detected common prompt boundary whose exact state should be retained.
    pub shared_prefix: u32,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, thiserror::Error)]
pub enum PlanningError {
    #[error("scheduler selected requests from different phases")]
    MixedPhases,
    #[error("a mixed step must place every decode row before its prefill rows")]
    MixedPhaseOrder,
    #[error("a scheduled row must be a prefill or decode row")]
    InvalidRowPhase,
    #[error("prefill cursor must be before prompt length")]
    InvalidPrefillProgress,
    #[error("an atomic prefill span exceeds the current row token budget")]
    AtomicPrefillSpanExceedsBudget,
    #[error("scheduled token range overflows u32")]
    TokenRangeOverflow,
}

/// Choose the token range for each request in the current dispatch.
///
pub fn schedule_ready_prefix(
    requests: &[RequestProgress],
    config: PlanningConfig,
) -> Result<Vec<SequenceStep>, PlanningError> {
    let Some(first) = requests.first() else {
        return Ok(Vec::new());
    };
    if requests.iter().any(|request| request.phase != first.phase) {
        return Err(PlanningError::MixedPhases);
    }
    if first.phase == Phase::Prefill {
        return schedule_prefill_rows(requests, config);
    }
    schedule_rows(requests, config)
}

/// Choose the token ranges of a mixed step.
///
/// Every decode row (listed first) schedules its one token whatever the
/// budget, so no decoder waits behind prefill work or behind older decoders.
/// Each decode row is charged `decode_row_cost` tokens of the batch budget;
/// the prefill rows that follow are chunked within what remains, and within
/// the prefill token cap, under exactly the checkpoint, alignment and
/// atomic-span rules of a prefill step. Prefill rows that no longer fit are
/// left unscheduled.
pub fn schedule_mixed_prefix(
    requests: &[RequestProgress],
    config: PlanningConfig,
    decode_row_cost: NonZeroU32,
) -> Result<Vec<SequenceStep>, PlanningError> {
    if requests
        .windows(2)
        .any(|pair| pair[0].phase != Phase::Decode && pair[1].phase == Phase::Decode)
    {
        return Err(PlanningError::MixedPhaseOrder);
    }
    let decoders = requests
        .iter()
        .take_while(|request| request.phase == Phase::Decode)
        .count();
    let (decode_rows, prefill_rows) = requests.split_at(decoders);
    let unbounded = PlanningConfig {
        max_batch_tokens: None,
        ..config
    };
    let mut steps = schedule_rows(decode_rows, unbounded)?;
    let charged = u32::try_from(decoders)
        .unwrap_or(u32::MAX)
        .saturating_mul(decode_row_cost.get());
    let prefill_budget = match config.max_batch_tokens {
        None => None,
        Some(budget) => match NonZeroU32::new(budget.get().saturating_sub(charged)) {
            Some(remaining) => Some(remaining),
            None => return Ok(steps),
        },
    };
    let prefill_config = PlanningConfig {
        max_batch_tokens: prefill_budget,
        ..config
    };
    match schedule_prefill_rows(prefill_rows, prefill_config) {
        Ok(prefill) => steps.extend(prefill),
        // Unlike a prefill step, the decode rows keep the step runnable.
        Err(PlanningError::AtomicPrefillSpanExceedsBudget) if !steps.is_empty() => {}
        Err(error) => return Err(error),
    }
    Ok(steps)
}

/// Prefill rows within the batch budget, `prefill_row_cap`, and `prefill_token_cap`.
///
/// `prefill_row_cap` applies independently of `prefill_token_cap`. Only a first
/// row whose atomic span exceeds `prefill_token_cap` makes the token-capped plan
/// fail; those rows are then planned under the batch budget alone.
fn schedule_prefill_rows(
    requests: &[RequestProgress],
    config: PlanningConfig,
) -> Result<Vec<SequenceStep>, PlanningError> {
    let requests = match config.prefill_row_cap {
        Some(limit) => &requests[..requests.len().min(limit.get() as usize)],
        None => requests,
    };
    let Some(cap) = config.prefill_token_cap else {
        return schedule_rows(requests, config);
    };
    let capped = PlanningConfig {
        max_batch_tokens: Some(
            config
                .max_batch_tokens
                .map_or(cap, |budget| budget.min(cap)),
        ),
        ..config
    };
    match schedule_rows(requests, capped) {
        Err(PlanningError::AtomicPrefillSpanExceedsBudget) => schedule_rows(requests, config),
        planned => planned,
    }
}

/// Whether a prompt's last chunk stops at its final checkpoint and reads the
/// few tokens after it in a step of their own (the default). With
/// `RESIN_STACK_NO_TAIL_SPLIT=1` the last chunk runs to the prompt end in one
/// step; the checkpoint before the prompt end is then not retained, only the
/// earlier (chunk, periodic) ones and the one at the end of the generation.
fn splits_prompt_tail() -> bool {
    static SPLIT: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *SPLIT.get_or_init(|| {
        std::env::var("RESIN_STACK_NO_TAIL_SPLIT").map_or(true, |value| value != "1")
    })
}

fn schedule_rows(
    requests: &[RequestProgress],
    config: PlanningConfig,
) -> Result<Vec<SequenceStep>, PlanningError> {
    let mut remaining_batch_tokens = config.max_batch_tokens.map(NonZeroU32::get);
    let mut steps = Vec::with_capacity(requests.len());
    for request in requests {
        if remaining_batch_tokens == Some(0) {
            break;
        }
        let desired = match request.phase {
            Phase::Prefill => request
                .prefill_length
                .checked_sub(request.logical_context)
                .filter(|remaining| *remaining != 0)
                .ok_or(PlanningError::InvalidPrefillProgress)?
                .min(config.prefill_chunk_size.get()),
            Phase::Decode => 1,
            Phase::Mixed => return Err(PlanningError::InvalidRowPhase),
        };
        let count = remaining_batch_tokens.map_or(desired, |budget| desired.min(budget));
        let hard_end = request
            .logical_context
            .checked_add(count)
            .ok_or(PlanningError::TokenRangeOverflow)?;
        let mut end = hard_end;
        if request.phase == Phase::Prefill
            && let Some(alignment) = config.checkpoint_alignment
        {
            // A cached request must replay at least one token to recover its
            // logits. At prompt end, therefore stop at the final checkpoint
            // strictly before the input boundary. Intermediate chunks merely
            // round down to a checkpoint without forcing tiny per-block calls.
            let checkpoint_limit = if hard_end == request.prefill_length {
                hard_end.saturating_sub(1)
            } else {
                hard_end
            };
            let checkpoint_end = checkpoint_limit / alignment * alignment.get();
            if checkpoint_end > request.logical_context
                && checkpoint_end < hard_end
                && ((!(config.interior_prefill_checkpoints && request.sample_at_prefill_end)
                    && splits_prompt_tail())
                    || hard_end != request.prefill_length)
            {
                end = checkpoint_end;
            }
        }
        if request.phase == Phase::Prefill {
            let periodic = if config.checkpoint_interval == 0 {
                None
            } else {
                request
                    .logical_context
                    .checked_div(config.checkpoint_interval)
                    .and_then(|block| block.checked_add(1))
                    .and_then(|block| block.checked_mul(config.checkpoint_interval))
            };
            for checkpoint in periodic.into_iter().chain([request.shared_prefix]) {
                if request.logical_context < checkpoint
                    && checkpoint < end
                    && !request
                        .atomic_prefill_spans
                        .iter()
                        .any(|&(start, end)| start < checkpoint && checkpoint < end)
                {
                    end = checkpoint;
                }
            }
            for &(span_start, span_end) in &request.atomic_prefill_spans {
                if span_start < end && end < span_end {
                    if span_end <= hard_end {
                        end = span_end;
                    } else if span_start > request.logical_context {
                        end = span_start;
                    } else if steps.is_empty() {
                        return Err(PlanningError::AtomicPrefillSpanExceedsBudget);
                    } else {
                        return Ok(steps);
                    }
                    break;
                }
            }
        }
        let count = NonZeroU32::new(end - request.logical_context)
            .expect("atomic spans preserve positive request work");
        steps.push(SequenceStep {
            phase: request.phase,
            tokens: TokenRange {
                start: request.logical_context,
                count,
            },
            sample: request.phase == Phase::Decode
                || (request.sample_at_prefill_end && end == request.prefill_length),
        });
        if let Some(remaining) = &mut remaining_batch_tokens {
            *remaining -= count.get();
        }
    }
    Ok(steps)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn prefill(prefill_length: u32, logical_context: u32) -> RequestProgress {
        RequestProgress {
            phase: Phase::Prefill,
            prefill_length,
            logical_context,
            sample_at_prefill_end: true,
            atomic_prefill_spans: Vec::new(),
            shared_prefix: 0,
        }
    }

    #[test]
    fn token_budget_and_chunk_limit_compose() {
        let steps = schedule_ready_prefix(
            &[prefill(4, 0), prefill(4, 0)],
            PlanningConfig {
                max_batch_tokens: NonZeroU32::new(3),
                prefill_chunk_size: NonZeroU32::new(2).unwrap(),
                checkpoint_alignment: None,
                checkpoint_interval: 0,
                prefill_token_cap: None,
                prefill_row_cap: None,
                interior_prefill_checkpoints: false,
            },
        )
        .unwrap();
        assert_eq!(steps.len(), 2);
        assert_eq!(steps[0].tokens.count.get(), 2);
        assert_eq!(steps[1].tokens.count.get(), 1);
        assert!(!steps[0].sample);
        assert!(!steps[1].sample);
    }

    #[test]
    fn token_budget_is_consumed_in_request_order() {
        let steps = schedule_ready_prefix(
            &[prefill(4, 0), prefill(4, 0)],
            PlanningConfig {
                max_batch_tokens: NonZeroU32::new(4),
                prefill_chunk_size: NonZeroU32::new(8).unwrap(),
                checkpoint_alignment: None,
                checkpoint_interval: 0,
                prefill_token_cap: None,
                prefill_row_cap: None,
                interior_prefill_checkpoints: false,
            },
        )
        .unwrap();
        assert_eq!(steps.len(), 1);
        assert_eq!(steps[0].tokens.count.get(), 4);
        assert!(steps[0].sample);
    }

    #[test]
    fn prefills_are_not_limited_by_cache_page_boundaries() {
        let steps = schedule_ready_prefix(
            &[prefill(100, 30)],
            PlanningConfig {
                max_batch_tokens: None,
                prefill_chunk_size: NonZeroU32::new(50).unwrap(),
                checkpoint_alignment: None,
                checkpoint_interval: 0,
                prefill_token_cap: None,
                prefill_row_cap: None,
                interior_prefill_checkpoints: false,
            },
        )
        .unwrap();
        assert_eq!(steps[0].tokens.count.get(), 50);
    }

    #[test]
    fn recurrent_prefill_stops_once_at_the_last_checkpoint_before_prompt_end() {
        let first = schedule_ready_prefix(
            &[prefill(10, 0)],
            PlanningConfig {
                max_batch_tokens: None,
                prefill_chunk_size: NonZeroU32::new(32).unwrap(),
                checkpoint_alignment: NonZeroU32::new(4),
                checkpoint_interval: 0,
                prefill_token_cap: None,
                prefill_row_cap: None,
                interior_prefill_checkpoints: false,
            },
        )
        .unwrap();
        assert_eq!(first[0].token_end(), Some(8));
        assert!(!first[0].sample);

        let suffix = schedule_ready_prefix(
            &[prefill(10, 8)],
            PlanningConfig {
                max_batch_tokens: None,
                prefill_chunk_size: NonZeroU32::new(32).unwrap(),
                checkpoint_alignment: NonZeroU32::new(4),
                checkpoint_interval: 0,
                prefill_token_cap: None,
                prefill_row_cap: None,
                interior_prefill_checkpoints: false,
            },
        )
        .unwrap();
        assert_eq!(suffix[0].token_end(), Some(10));
        assert!(suffix[0].sample);

        let exact = schedule_ready_prefix(
            &[prefill(8, 0)],
            PlanningConfig {
                max_batch_tokens: None,
                prefill_chunk_size: NonZeroU32::new(32).unwrap(),
                checkpoint_alignment: NonZeroU32::new(4),
                checkpoint_interval: 0,
                prefill_token_cap: None,
                prefill_row_cap: None,
                interior_prefill_checkpoints: false,
            },
        )
        .unwrap();
        assert_eq!(exact[0].token_end(), Some(4));
        assert!(!exact[0].sample);
    }

    #[test]
    fn checkpoint_rounding_never_splits_an_atomic_prefill_span() {
        let mut request = prefill(284, 0);
        request.atomic_prefill_spans = vec![(14, 280)];
        let first = schedule_ready_prefix(
            &[request],
            PlanningConfig {
                max_batch_tokens: NonZeroU32::new(4096),
                prefill_chunk_size: NonZeroU32::new(4096).unwrap(),
                checkpoint_alignment: NonZeroU32::new(64),
                checkpoint_interval: 0,
                prefill_token_cap: None,
                prefill_row_cap: None,
                interior_prefill_checkpoints: false,
            },
        )
        .unwrap();

        assert_eq!(first[0].tokens.start, 0);
        assert_eq!(first[0].token_end(), Some(280));
        assert!(!first[0].sample);
    }

    #[test]
    fn replay_prefill_does_not_sample_an_already_generated_token() {
        let steps = schedule_ready_prefix(
            &[RequestProgress {
                phase: Phase::Prefill,
                prefill_length: 6,
                logical_context: 0,
                sample_at_prefill_end: false,
                atomic_prefill_spans: Vec::new(),
                shared_prefix: 0,
            }],
            PlanningConfig {
                max_batch_tokens: None,
                prefill_chunk_size: NonZeroU32::new(8).unwrap(),
                checkpoint_alignment: None,
                checkpoint_interval: 0,
                prefill_token_cap: None,
                prefill_row_cap: None,
                interior_prefill_checkpoints: false,
            },
        )
        .unwrap();
        assert_eq!(steps[0].token_end(), Some(6));
        assert!(!steps[0].sample);
    }

    #[test]
    fn phases_must_be_homogeneous() {
        let decode = RequestProgress {
            phase: Phase::Decode,
            prefill_length: 4,
            logical_context: 4,
            sample_at_prefill_end: false,
            atomic_prefill_spans: Vec::new(),
            shared_prefix: 0,
        };
        assert_eq!(
            schedule_ready_prefix(
                &[prefill(4, 0), decode],
                PlanningConfig {
                    max_batch_tokens: None,
                    prefill_chunk_size: NonZeroU32::new(4).unwrap(),
                    checkpoint_alignment: None,
                    checkpoint_interval: 0,
                    prefill_token_cap: None,
                    prefill_row_cap: None,
                    interior_prefill_checkpoints: false,
                },
            ),
            Err(PlanningError::MixedPhases)
        );
    }

    fn decode(context: u32) -> RequestProgress {
        RequestProgress {
            phase: Phase::Decode,
            prefill_length: context,
            logical_context: context,
            sample_at_prefill_end: false,
            atomic_prefill_spans: Vec::new(),
            shared_prefix: 0,
        }
    }

    fn rows(steps: &[SequenceStep]) -> Vec<(Phase, u32, u32, bool)> {
        steps
            .iter()
            .map(|step| {
                (
                    step.phase,
                    step.tokens.start,
                    step.tokens.count.get(),
                    step.sample,
                )
            })
            .collect()
    }

    fn budgeted(budget: Option<u32>, chunk: u32) -> PlanningConfig {
        PlanningConfig {
            max_batch_tokens: budget.and_then(NonZeroU32::new),
            prefill_chunk_size: NonZeroU32::new(chunk).unwrap(),
            checkpoint_alignment: None,
            checkpoint_interval: 0,
            prefill_token_cap: None,
            prefill_row_cap: None,
            interior_prefill_checkpoints: false,
        }
    }

    #[test]
    fn mixed_decode_rows_take_one_token_and_share_the_batch_budget() {
        let requests = [decode(5), decode(9), prefill(20, 0)];
        let steps =
            schedule_mixed_prefix(&requests, budgeted(Some(6), 8), NonZeroU32::MIN).unwrap();
        assert_eq!(
            rows(&steps),
            [
                (Phase::Decode, 5, 1, true),
                (Phase::Decode, 9, 1, true),
                (Phase::Prefill, 0, 4, false),
            ]
        );
        // Charging verify rows (cost K+1) shrinks only the prefill share.
        let steps =
            schedule_mixed_prefix(&requests, budgeted(Some(6), 8), NonZeroU32::new(2).unwrap())
                .unwrap();
        assert_eq!(rows(&steps)[2], (Phase::Prefill, 0, 2, false));
        // Decoders that consume the whole budget leave the prefill unscheduled.
        for (budget, cost) in [(2, 1), (6, 3), (5, 4)] {
            let steps = schedule_mixed_prefix(
                &requests,
                budgeted(Some(budget), 8),
                NonZeroU32::new(cost).unwrap(),
            )
            .unwrap();
            assert_eq!(
                rows(&steps),
                [(Phase::Decode, 5, 1, true), (Phase::Decode, 9, 1, true)]
            );
        }
        // Without a budget the chunk limit alone bounds the prefill row.
        let steps = schedule_mixed_prefix(&requests, budgeted(None, 8), NonZeroU32::MIN).unwrap();
        assert_eq!(rows(&steps)[2], (Phase::Prefill, 0, 8, false));
    }

    #[test]
    fn mixed_steps_schedule_every_decoder_even_beyond_the_budget() {
        // More decoders than budget tokens (1 per row) or than budget / (K+1):
        // every decoder still advances, and only the prefill row waits.
        let mut requests: Vec<_> = (0..5).map(|row| decode(10 + row)).collect();
        requests.push(prefill(20, 0));
        for (budget, cost) in [(3, 1), (8, 4), (19, 4), (1, 1)] {
            let steps = schedule_mixed_prefix(
                &requests,
                budgeted(Some(budget), 8),
                NonZeroU32::new(cost).unwrap(),
            )
            .unwrap();
            let decoders: Vec<_> = (0..5)
                .map(|row| (Phase::Decode, 10 + row, 1, true))
                .collect();
            assert_eq!(rows(&steps), decoders, "budget {budget} cost {cost}");
        }
        // The prefill row takes whatever the decoders leave: 21 - 5 x 4 = 1 token.
        let steps = schedule_mixed_prefix(
            &requests,
            budgeted(Some(21), 8),
            NonZeroU32::new(4).unwrap(),
        )
        .unwrap();
        assert_eq!(steps.len(), 6);
        assert_eq!(rows(&steps)[5], (Phase::Prefill, 0, 1, false));
    }

    #[test]
    fn prefill_rows_inside_a_mixed_step_keep_chunking_and_checkpoint_rules() {
        let mut spanned = prefill(284, 0);
        spanned.atomic_prefill_spans = vec![(14, 280)];
        let mut inside_span = prefill(284, 14);
        inside_span.atomic_prefill_spans = vec![(14, 280)];
        let mut shared = prefill(100, 10);
        shared.shared_prefix = 37;
        let cohorts = [
            vec![prefill(10, 0)],
            vec![prefill(10, 8)],
            vec![prefill(8, 0)],
            vec![spanned],
            vec![inside_span],
            vec![shared, prefill(50, 3)],
            vec![prefill(4, 0), prefill(4, 0)],
        ];
        let configs = [
            (None, 32, Some(4), 0),
            (Some(4096), 4096, Some(64), 0),
            (Some(13), 8, None, 16),
            (Some(300), 64, Some(16), 32),
            (Some(40), 32, Some(4), 0),
        ];
        let decoders = [decode(3), decode(7)];
        for prefills in &cohorts {
            for (budget, chunk, alignment, interval) in configs {
                let config = PlanningConfig {
                    max_batch_tokens: budget.and_then(NonZeroU32::new),
                    prefill_chunk_size: NonZeroU32::new(chunk).unwrap(),
                    checkpoint_alignment: alignment.and_then(NonZeroU32::new),
                    checkpoint_interval: interval,
                    prefill_token_cap: None,
                    prefill_row_cap: None,
                    interior_prefill_checkpoints: false,
                };
                // The prefill rows see the budget left after one token per decoder.
                let alone_config = PlanningConfig {
                    max_batch_tokens: budget.and_then(|budget| NonZeroU32::new(budget - 2)),
                    ..config
                };
                let mut requests = decoders.to_vec();
                requests.extend(prefills.iter().cloned());
                let mixed = schedule_mixed_prefix(&requests, config, NonZeroU32::MIN).unwrap();
                assert_eq!(
                    rows(&mixed[..2]),
                    [(Phase::Decode, 3, 1, true), (Phase::Decode, 7, 1, true)]
                );
                match schedule_ready_prefix(prefills, alone_config) {
                    Ok(alone) => assert_eq!(mixed[2..], alone[..], "{prefills:?} {config:?}"),
                    // Unlike a prefill step, decoders keep the step runnable.
                    Err(PlanningError::AtomicPrefillSpanExceedsBudget) => {
                        assert_eq!(mixed.len(), 2)
                    }
                    Err(error) => panic!("unexpected {error:?}"),
                }
            }
        }
    }

    #[test]
    fn mixed_rows_must_list_decoders_first_and_never_a_mixed_row() {
        let config = budgeted(None, 8);
        assert_eq!(
            schedule_mixed_prefix(&[prefill(4, 0), decode(4)], config, NonZeroU32::MIN),
            Err(PlanningError::MixedPhaseOrder)
        );
        let mut mixed_row = decode(4);
        mixed_row.phase = Phase::Mixed;
        assert_eq!(
            schedule_mixed_prefix(&[mixed_row.clone()], config, NonZeroU32::MIN),
            Err(PlanningError::InvalidRowPhase)
        );
        assert_eq!(
            schedule_ready_prefix(&[mixed_row], config),
            Err(PlanningError::InvalidRowPhase)
        );
        // Homogeneous inputs plan identically through either entry point.
        for requests in [
            vec![decode(4), decode(6)],
            vec![prefill(9, 0), prefill(3, 1)],
        ] {
            assert_eq!(
                schedule_mixed_prefix(&requests, budgeted(Some(7), 4), NonZeroU32::MIN),
                schedule_ready_prefix(&requests, budgeted(Some(7), 4))
            );
        }
    }

    fn capped(budget: Option<u32>, chunk: u32, cap: u32) -> PlanningConfig {
        PlanningConfig {
            prefill_token_cap: NonZeroU32::new(cap),
            ..budgeted(budget, chunk)
        }
    }

    #[test]
    fn the_prefill_cap_bounds_all_prefill_rows_of_a_step_together() {
        let requests = [prefill(20, 0), prefill(9, 0), prefill(30, 4)];
        // The second row gets what the first leaves of the cap; the third none.
        assert_eq!(
            rows(&schedule_ready_prefix(&requests, capped(None, 8, 10)).unwrap()),
            [(Phase::Prefill, 0, 8, false), (Phase::Prefill, 0, 2, false)]
        );
        // The batch budget still applies where it is the smaller limit.
        assert_eq!(
            rows(&schedule_ready_prefix(&requests, capped(Some(6), 8, 10)).unwrap()),
            [(Phase::Prefill, 0, 6, false)]
        );
        // Decode cohorts are outside the cap.
        let decoders = [decode(5), decode(9), decode(3)];
        assert_eq!(
            schedule_ready_prefix(&decoders, capped(None, 8, 1)),
            schedule_ready_prefix(&decoders, budgeted(None, 8))
        );
    }

    #[test]
    fn the_prefill_cap_leaves_every_decode_row_of_a_mixed_step_outside_it() {
        let mut requests: Vec<_> = (0..3).map(|row| decode(10 + row)).collect();
        requests.extend([prefill(20, 0), prefill(9, 0)]);
        let decoders: Vec<_> = (0..3)
            .map(|row| (Phase::Decode, 10 + row, 1, true))
            .collect();
        let cost = NonZeroU32::new(4).unwrap();
        // Decode rows are charged to the batch budget only (20 - 3 x 4 = 8
        // left), and the prefill rows together take at most the cap.
        let steps = schedule_mixed_prefix(&requests, capped(Some(20), 8, 5), cost).unwrap();
        assert_eq!(rows(&steps[..3]), decoders);
        assert_eq!(rows(&steps[3..]), [(Phase::Prefill, 0, 5, false)]);
        let steps = schedule_mixed_prefix(&requests, capped(None, 8, 11), cost).unwrap();
        assert_eq!(rows(&steps[..3]), decoders);
        assert_eq!(
            rows(&steps[3..]),
            [(Phase::Prefill, 0, 8, false), (Phase::Prefill, 0, 3, false)]
        );
        // A one-token cap still schedules every decoder.
        let steps = schedule_mixed_prefix(&requests, capped(None, 8, 1), cost).unwrap();
        assert_eq!(rows(&steps[..3]), decoders);
        assert_eq!(rows(&steps[3..]), [(Phase::Prefill, 0, 1, false)]);
        // Decoders that use up the batch budget leave no prefill, as without a cap.
        let steps = schedule_mixed_prefix(&requests, capped(Some(12), 8, 5), cost).unwrap();
        assert_eq!(rows(&steps), decoders);
    }

    #[test]
    fn an_atomic_span_longer_than_the_cap_runs_under_the_batch_budget() {
        let mut spanned = prefill(284, 14);
        spanned.atomic_prefill_spans = vec![(14, 280)];
        let uncapped = schedule_ready_prefix(&[spanned.clone()], budgeted(Some(300), 300));
        assert_eq!(
            rows(&uncapped.clone().unwrap()),
            [(Phase::Prefill, 14, 270, true)]
        );
        assert_eq!(
            schedule_ready_prefix(&[spanned.clone()], capped(Some(300), 300, 16)),
            uncapped
        );
        // In a mixed step too, instead of waiting until no decoder is left.
        let mixed = schedule_mixed_prefix(
            &[decode(3), spanned.clone()],
            capped(Some(300), 300, 16),
            NonZeroU32::MIN,
        )
        .unwrap();
        assert_eq!(rows(&mixed[1..]), [(Phase::Prefill, 14, 270, true)]);
        // A row that can stop before its span keeps the cap.
        spanned.logical_context = 0;
        assert_eq!(
            rows(&schedule_ready_prefix(&[spanned], capped(Some(300), 300, 16)).unwrap()),
            [(Phase::Prefill, 0, 14, false)]
        );
    }

    #[test]
    fn prefill_row_cap_bounds_rows_independently_of_token_cap() {
        let requests = [prefill(500, 0), prefill(600, 0), prefill(700, 0)];
        // Without a row cap, all rows pack normally.
        let unbounded = schedule_ready_prefix(&requests, budgeted(Some(8192), 8192)).unwrap();
        assert_eq!(unbounded.len(), 3);
        // With prefill_row_cap=1 and prefill_token_cap=None (default SchedulerConfig),
        // only one prefill row runs.
        let row_capped_only = PlanningConfig {
            prefill_row_cap: NonZeroU32::new(1),
            ..budgeted(Some(8192), 8192)
        };
        assert_eq!(
            rows(&schedule_ready_prefix(&requests, row_capped_only).unwrap()),
            [(Phase::Prefill, 0, 500, true)]
        );
        // With both prefill_row_cap=1 and prefill_token_cap=8192, still one row.
        let both_capped = PlanningConfig {
            prefill_row_cap: NonZeroU32::new(1),
            ..capped(Some(8192), 8192, 8192)
        };
        assert_eq!(
            rows(&schedule_ready_prefix(&requests, both_capped).unwrap()),
            [(Phase::Prefill, 0, 500, true)]
        );
        // Mixed steps keep all decode rows and cap only prefill rows.
        let mixed_requests = [decode(5), decode(9), prefill(500, 0), prefill(600, 0)];
        let mixed =
            schedule_mixed_prefix(&mixed_requests, row_capped_only, NonZeroU32::MIN).unwrap();
        assert_eq!(
            rows(&mixed),
            [
                (Phase::Decode, 5, 1, true),
                (Phase::Decode, 9, 1, true),
                (Phase::Prefill, 0, 500, true),
            ]
        );
        // Empty input stays empty.
        assert!(schedule_ready_prefix(&[], row_capped_only).unwrap().is_empty());
    }

    #[test]
    fn interior_prefill_checkpoints_only_suppresses_tail_split_when_sampling() {
        let cfg = PlanningConfig {
            max_batch_tokens: NonZeroU32::new(1024),
            prefill_chunk_size: NonZeroU32::new(1024).unwrap(),
            checkpoint_alignment: NonZeroU32::new(128),
            checkpoint_interval: 0,
            prefill_token_cap: None,
            prefill_row_cap: None,
            interior_prefill_checkpoints: true,
        };
        // Normal sampling prompt runs in one step (no tail split).
        let sampling = prefill(300, 0);
        assert_eq!(
            rows(&schedule_ready_prefix(&[sampling], cfg).unwrap()),
            [(Phase::Prefill, 0, 300, true)]
        );
        // Prompt-only (max_output_tokens == 0, sample_at_prefill_end == false) still splits at 256
        // so its prompt boundary checkpoint is preserved.
        let mut prompt_only = prefill(300, 0);
        prompt_only.sample_at_prefill_end = false;
        assert_eq!(
            rows(&schedule_ready_prefix(&[prompt_only], cfg).unwrap()),
            [(Phase::Prefill, 0, 256, false)]
        );
    }
}
