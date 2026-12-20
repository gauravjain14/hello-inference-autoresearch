//! Inference transactions, independent of Python and device runtimes.
//!
//! The engine owns requests and cache leases; a runner only executes a frozen
//! plan and releases model-local state. Opaque payloads carry frontend metadata.

use crate::logprobs::DEFAULT_MAX_TOP_LOGPROBS;
pub use crate::logprobs::{LogprobView, TokenLogprobs};
use crate::metrics::{EngineMetricsSnapshot, EngineMetricsState, RequestMetricsState};
pub use crate::output::{OwnedTokenRows, TokenRows};
use crate::resources::kv::{KvGroupPlan, KvLayout};
use crate::resources::paged::{CachePoolError, RequestPages, WriterAccessLease};
use crate::resources::paged_kv::{
    CacheMetrics, PagedKvError, PagedKvResources, PrefixIdentity, PrefixKey, PrefixStorage,
    PrefixStorageErrors, PrefixStoragePolicy, RequestResourceRef,
};
use crate::{
    BatchPlan, Phase, PlanningConfig, PlanningError, RequestId, RequestProgress, Schedulable,
    Scheduler, Selection, SequenceStep, TokenRange, schedule_mixed_prefix, schedule_ready_prefix,
};
use std::cmp::Reverse;
use std::num::{NonZeroU32, NonZeroU64, NonZeroUsize};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Instant;

pub type Result<T> = std::result::Result<T, Error>;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ErrorKind {
    InvalidInput,
    Memory,
    Internal,
    Rejected,
    Execution,
    Storage,
}

#[derive(Clone, Debug, thiserror::Error)]
#[error("{message}")]
pub struct Error {
    pub kind: ErrorKind,
    message: String,
}
impl Error {
    pub fn invalid(message: impl Into<String>) -> Self {
        Self {
            kind: ErrorKind::InvalidInput,
            message: message.into(),
        }
    }
    pub fn memory(message: impl Into<String>) -> Self {
        Self {
            kind: ErrorKind::Memory,
            message: message.into(),
        }
    }
    pub fn internal(message: impl Into<String>) -> Self {
        Self {
            kind: ErrorKind::Internal,
            message: message.into(),
        }
    }
    /// Execution did not change persistent state, or all changes were rolled back.
    pub fn rejected(message: impl Into<String>) -> Self {
        Self {
            kind: ErrorKind::Rejected,
            message: message.into(),
        }
    }
    /// Execution changed state or its effects are unknown; resources are quarantined.
    pub fn execution(message: impl Into<String>) -> Self {
        Self {
            kind: ErrorKind::Execution,
            message: message.into(),
        }
    }
    /// A storage provider failed; its operation has released its pages.
    pub fn storage(message: impl Into<String>) -> Self {
        Self {
            kind: ErrorKind::Storage,
            message: message.into(),
        }
    }
}
impl From<CachePoolError> for Error {
    fn from(error: CachePoolError) -> Self {
        match error {
            CachePoolError::MetadataAllocation | CachePoolError::InsufficientCapacity { .. } => {
                Self::memory(error.to_string())
            }
            _ => Self::internal(error.to_string()),
        }
    }
}
impl From<PagedKvError> for Error {
    fn from(error: PagedKvError) -> Self {
        match error {
            PagedKvError::Cache(error) => error.into(),
            PagedKvError::Invalid(_) => Self::internal(error.to_string()),
            PagedKvError::Storage(message) => Self::storage(message),
        }
    }
}
impl From<PlanningError> for Error {
    fn from(error: PlanningError) -> Self {
        match error {
            PlanningError::TokenRangeOverflow | PlanningError::AtomicPrefillSpanExceedsBudget => {
                Self::invalid(error.to_string())
            }
            _ => Self::internal(error.to_string()),
        }
    }
}

static NEXT_ENGINE_ID: AtomicU64 = AtomicU64::new(1);
fn mint_engine_id() -> Result<u64> {
    NEXT_ENGINE_ID
        .try_update(Ordering::Relaxed, Ordering::Relaxed, |next| {
            next.checked_add(1)
        })
        .map_err(|_| Error::internal("engine id space is exhausted"))
}
fn core_request_id(id: u64) -> RequestId {
    RequestId::new(NonZeroU64::new(id).expect("positive request id"))
}

fn parse_max_prefill_rows_env(raw: Option<&str>) -> Result<Option<NonZeroU32>> {
    let Some(value) = raw else {
        return Ok(None);
    };
    let trimmed = value.trim();
    if trimmed.is_empty() || trimmed == "0" {
        return Ok(None);
    }
    trimmed
        .parse::<u32>()
        .ok()
        .and_then(NonZeroU32::new)
        .map(Some)
        .ok_or_else(|| {
            Error::invalid(
                "RESIN_SCHED_MAX_PREFILL_ROWS_WHILE_DECODING must be empty, 0, or a positive integer",
            )
        })
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SchedulerConfig {
    pub max_batch_tokens: Option<NonZeroU32>,
    pub prefill_chunk_size: NonZeroU32,
    pub schedule_conservativeness: f64,
    /// Mixed steps (default off): a prefill step also carries the admitted
    /// decoders with its batch key as one MIXED plan. Takes effect only for a
    /// runner that declares `RunnerConfig::mixed_steps`.
    pub mixed_steps: bool,
    /// Budget tokens charged per decode row of a mixed step. `None` charges the
    /// rows one verify forward carries per decoder (`max_accepted_per_step`,
    /// i.e. K+1 when drafting K).
    pub mixed_decode_cost: Option<NonZeroU32>,
    /// Cap on a step's total prefill tokens (every prefill row's chunk
    /// together) while decoders are present; `None` (default) never caps. It
    /// applies to the prefill rows of prefill and mixed steps, on top of
    /// `max_batch_tokens`; decode rows are outside it. "Decoders present" is
    /// this engine's own running decoders unless a coordinator overrides it
    /// per step (`EngineCore::set_decoders_present`). Like `max_batch_tokens`,
    /// a cap below a prompt's remaining length splits it into continuation
    /// chunks.
    pub prefill_budget_while_decoding: Option<NonZeroU32>,
}
const DEFAULT_PREFILL_CHUNK_SIZE: NonZeroU32 = NonZeroU32::new(8192).unwrap();
const INITIAL_NEW_TOKEN_RATIO: f64 = 0.7;
const MIN_NEW_TOKEN_RATIO_FACTOR: f64 = 0.14;
const NEW_TOKEN_RATIO_DECAY_STEPS: f64 = 600.0;
const RETRACTION_DECODE_HEADROOM: usize = 20;
impl Default for SchedulerConfig {
    fn default() -> Self {
        Self {
            max_batch_tokens: None,
            prefill_chunk_size: DEFAULT_PREFILL_CHUNK_SIZE,
            schedule_conservativeness: 1.0,
            mixed_steps: false,
            mixed_decode_cost: None,
            prefill_budget_while_decoding: None,
        }
    }
}
impl SchedulerConfig {
    fn initial_new_token_ratio(self) -> f64 {
        (INITIAL_NEW_TOKEN_RATIO * self.schedule_conservativeness).min(1.0)
    }
}

#[derive(Clone, Debug)]
pub struct RunnerConfig {
    pub max_batch_tokens: Option<NonZeroU32>,
    pub prefill_chunk_size: Option<NonZeroU32>,
    pub continuation_prefill: bool,
    /// Maximum accepted tokens from one decode invocation, before frontend
    /// stop and length filtering. This is 1 for non-speculative runners and
    /// N+1 when drafting N tokens with MTP.
    pub max_accepted_per_step: u32,
    pub cache_layout: Option<KvLayout>,
    /// The runner executes mixed plans (decode rows, then prefill rows). Mixed
    /// steps (`SchedulerConfig::mixed_steps`) are enabled only for runners declaring it.
    pub mixed_steps: bool,
    /// The runner can materialize an interior state checkpoint during a single
    /// prefill step, avoiding a separate tail-split prefill step.
    pub interior_prefill_checkpoints: bool,
}

impl Default for RunnerConfig {
    fn default() -> Self {
        Self {
            max_batch_tokens: None,
            prefill_chunk_size: None,
            continuation_prefill: false,
            max_accepted_per_step: 1,
            cache_layout: None,
            mixed_steps: false,
            interior_prefill_checkpoints: false,
        }
    }
}

impl RunnerConfig {
    fn decode_write_tokens(&self) -> Option<u32> {
        self.max_accepted_per_step.checked_add(
            self.cache_layout
                .as_ref()
                .map_or(0, KvLayout::decode_write_extra_tokens),
        )
    }

    fn decode_write_lookahead(&self) -> u32 {
        self.decode_write_tokens()
            .expect("validated decode write footprint")
            - 1
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum CompletionReason {
    Stop,
    Length,
}
impl CompletionReason {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Stop => "stop",
            Self::Length => "length",
        }
    }
}
#[derive(Clone, Debug)]
pub struct TokenEvent {
    pub request_id: u64,
    pub token_id: u32,
    pub index: usize,
    pub finished: bool,
    pub finish_reason: Option<CompletionReason>,
    pub logprobs: Option<TokenLogprobs>,
}

#[derive(Debug, Default)]
struct RequestLeaseState {
    done: bool,
    cancelled: bool,
    cached_tokens: u32,
    shared_prefix_tokens: u32,
    result: Option<Result<Vec<u32>>>,
    prompt_logprobs: Option<Vec<Option<TokenLogprobs>>>,
}
#[derive(Clone, Debug)]
pub struct RequestHandle {
    engine_id: u64,
    request_id: u64,
    state: Arc<Mutex<RequestLeaseState>>,
}
impl RequestHandle {
    pub fn prompt_logprobs(&self) -> Option<Vec<Option<TokenLogprobs>>> {
        self.state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .prompt_logprobs
            .clone()
    }
    pub fn id(&self) -> u64 {
        self.request_id
    }
    pub fn engine_id(&self) -> u64 {
        self.engine_id
    }
    pub fn done(&self) -> bool {
        self.state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .done
    }
    pub fn cancelled(&self) -> bool {
        self.state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .cancelled
    }
    pub fn cached_tokens(&self) -> u32 {
        self.state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .cached_tokens
    }
    /// The longest prefix of the prompt this engine had seen when it was submitted (in flight, or the ancestry of a
    /// cached snapshot), whether or not KV existed there; `cached_tokens` is what it could reuse.
    pub fn shared_prefix_tokens(&self) -> u32 {
        self.state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .shared_prefix_tokens
    }
    pub fn failure(&self) -> Option<Error> {
        self.state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .result
            .as_ref()
            .and_then(|result| result.as_ref().err().cloned())
    }
    pub fn take_result(&self) -> Result<Vec<u32>> {
        let mut state = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if !state.done {
            return Err(Error::internal("request has not completed yet"));
        }
        state
            .result
            .take()
            .ok_or_else(|| Error::internal("request result has already been consumed"))?
    }
}
fn complete_request_lease(
    state: &Arc<Mutex<RequestLeaseState>>,
    result: Result<Vec<u32>>,
    cancelled: bool,
) {
    let mut state = state
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    state.done = true;
    state.cancelled = cancelled;
    state.result = Some(result);
}

/// Frontends normalize media and sampling into token controls and an opaque payload.
#[derive(Clone, Debug)]
pub struct Submission<P> {
    pub prompt_logprobs: bool,
    pub prompt_top_logprobs: u32,
    pub prompt_target_logprobs: Option<Vec<Vec<u32>>>,
    pub token_ids: Vec<u32>,
    pub max_output_tokens: Option<usize>,
    pub priority: i32,
    pub batch_key: Option<u64>,
    pub stop_token_ids: Vec<u32>,
    pub cache_key: Option<Vec<u32>>,
    pub cache_salt: Option<String>,
    pub atomic_prefill_spans: Vec<(u32, u32)>,
    pub payload: P,
}
impl<P> Submission<P> {
    pub fn new(token_ids: Vec<u32>, payload: P) -> Self {
        Self {
            prompt_logprobs: false,
            prompt_top_logprobs: 0,
            prompt_target_logprobs: None,
            token_ids,
            payload,
            max_output_tokens: None,
            priority: 0,
            batch_key: None,
            stop_token_ids: Vec::new(),
            cache_key: None,
            cache_salt: None,
            atomic_prefill_spans: Vec::new(),
        }
    }
}

/// Owned execution plan plus opaque per-request frontend payloads.
#[derive(Clone, Debug)]
pub struct ExecutionPlan<P> {
    pub batch: BatchPlan,
    pub payloads: Vec<P>,
}

impl<P> std::ops::Deref for ExecutionPlan<P> {
    type Target = BatchPlan;

    fn deref(&self) -> &BatchPlan {
        &self.batch
    }
}

impl<P> std::ops::DerefMut for ExecutionPlan<P> {
    fn deref_mut(&mut self) -> &mut BatchPlan {
        &mut self.batch
    }
}

// Foreign/user callbacks can unwind as well as return errors. Once a callback
// may have changed model state, either failure must take the quarantine path.
fn execution_call<T>(stage: &str, call: impl FnOnce() -> Result<T>) -> Result<T> {
    catch_unwind(AssertUnwindSafe(call))
        .unwrap_or_else(|_| Err(Error::execution(format!("runner panicked during {stage}"))))
}

pub trait Runner<P> {
    fn forward(&mut self, plan: ExecutionPlan<P>) -> Result<OwnedTokenRows>;
    fn logprobs(&self) -> Option<LogprobView<'_>> {
        None
    }
    fn prompt_logprobs(&self) -> Option<LogprobView<'_>> {
        None
    }
    fn state_checkpoints(&self) -> &[u64] {
        &[]
    }
    fn release(&mut self, _request_ids: &[u64]) -> Result<()> {
        Ok(())
    }
}
#[derive(Debug)]
struct Request<P> {
    metrics: Option<RequestMetricsState>,
    prompt_logprobs: bool,
    prompt_top_logprobs: u32,
    prompt_target_logprobs: Option<Vec<Vec<u32>>>,
    id: u64,
    lease: Arc<Mutex<RequestLeaseState>>,
    priority: i32,
    batch_key: Option<u64>,
    turn_ordinal: u128,
    running: bool,
    prompt: Vec<u32>,
    cache_identity: Option<PrefixIdentity>,
    shared_prefix: u32,
    atomic_prefill_spans: Vec<(u32, u32)>,
    resident_tokens: u32,
    /// The device cache's match a request set aside to ask prefix storage for
    /// a longer one first; restored from the device if storage has no longer
    /// match. 0: none set aside.
    device_fallback: u32,
    /// Retracted with RESIN_RETRACT_RESTORE=1: look its prefix up again when it is next readmitted.
    relookup: bool,
    /// The storage ask (or its device fallback) in flight was made by that readmission lookup: its restore is
    /// counted as a retraction restore, not as a submission's cache hit.
    relooking: bool,
    /// Looked up again since it last made progress: a waiting victim (retracted holding pages it restored at
    /// submission, a host-tier restore most often) is looked up again once, not again until it computes.
    relooked: bool,
    /// RESIN_RESTORE_AT_ADMIT=1: the length of the prefix prefix storage holds for it, found when it arrived (or at a
    /// readmission lookup). It waits holding no pages for it; the load is started when admission selects it
    /// (`begin_admission_loads`). 0: none.
    host_ref: u32,
    /// Its pages were loaded from prefix storage for its admission: until it is scheduled, `retract_one` passes it
    /// over (a restore made for admission is never dropped before it is used).
    admit_restored: bool,
    generated: Vec<u32>,
    max_output_tokens: usize,
    stop_token_ids: Vec<u32>,
    payload: P,
    cache: Option<RequestPages>,
}

impl<P> Request<P> {
    fn prompt_score_range(&self, row: SequenceStep) -> std::ops::Range<usize> {
        if !self.prompt_logprobs || row.phase != Phase::Prefill {
            return 0..0;
        }
        let start = row.token_start() as usize;
        start..(row.token_end().unwrap() as usize).min(self.prompt.len().saturating_sub(1))
    }

    fn prompt_targets(&self, predecessor: usize) -> &[u32] {
        self.prompt_target_logprobs
            .as_ref()
            .map_or(&[], |rows| &rows[predecessor + 1])
    }

    fn prompt_length(&self) -> u32 {
        u32::try_from(self.prompt.len()).expect("submit bounds prompt length to u32")
    }

    fn prefill_length(&self) -> Result<u32> {
        let generated_inputs =
            u32::try_from(self.generated.len().saturating_sub(1)).map_err(|_| {
                Error::invalid("generated sequence length exceeds the u32 metadata range")
            })?;
        self.prompt_length()
            .checked_add(generated_inputs)
            .ok_or_else(|| Error::invalid("sequence position exceeds the u32 metadata range"))
    }

    fn logical_context(&self) -> Result<u32> {
        let prefill_length = self.prefill_length()?;
        if self.resident_tokens > prefill_length
            || (self.resident_tokens == prefill_length && self.generated.is_empty())
        {
            return Err(Error::internal(format!(
                "request {} has invalid resident progress {} for input length {prefill_length}",
                self.id, self.resident_tokens
            )));
        }
        Ok(self.resident_tokens)
    }

    fn sample_at_prefill_end(&self) -> bool {
        self.max_output_tokens > 0 && self.generated.is_empty()
    }

    /// Check the frozen row both before execution and before committing progress.
    fn validate_step(&self, scheduled: SequenceStep) -> Result<u32> {
        if scheduled.phase != self.phase() || scheduled.token_start() != self.logical_context()? {
            return Err(Error::internal(format!(
                "request {} progress changed after its row was scheduled",
                self.id
            )));
        }
        let token_end = scheduled
            .token_end()
            .ok_or_else(|| Error::invalid("scheduled token range overflows u32"))?;
        let expected_sample = match scheduled.phase {
            Phase::Prefill => {
                let prefill_length = self.prefill_length()?;
                if token_end > prefill_length {
                    return Err(Error::internal(
                        "scheduled prefill range exceeds the request replay input",
                    ));
                }
                self.sample_at_prefill_end() && token_end == prefill_length
            }
            Phase::Decode => {
                if scheduled.token_count().get() != 1 {
                    return Err(Error::internal(
                        "scheduled decode rows must contain exactly one token",
                    ));
                }
                true
            }
            Phase::Mixed => {
                return Err(Error::internal(
                    "a scheduled row must be a prefill or decode row",
                ));
            }
        };
        if scheduled.sample != expected_sample {
            return Err(Error::internal(
                "scheduled row sampling does not match its token range",
            ));
        }
        Ok(token_end)
    }
}

/// Whether a prefill step spends its token budget on the prompts with the fewest
/// tokens left first (`RESIN_STACK_SHORT_FIRST=1`; off: the oldest first). A long
/// prompt still gets what the short ones leave of every step's budget.
fn continuation_tail_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        std::env::var("RESIN_M_CONTINUATION_TAIL").is_ok_and(|value| value == "1")
    })
}

fn reads_short_prompts_first() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("RESIN_STACK_SHORT_FIRST").is_ok_and(|value| value == "1"))
}

impl<P> Schedulable for Request<P> {
    fn priority(&self) -> i32 {
        self.priority
    }

    fn batch_key(&self) -> Option<u64> {
        self.batch_key
    }

    fn phase(&self) -> Phase {
        let input_length = self.prompt.len() + self.generated.len().saturating_sub(1);
        if (self.resident_tokens as usize) < input_length {
            Phase::Prefill
        } else {
            Phase::Decode
        }
    }

    fn is_running(&self) -> bool {
        self.running
    }

    fn set_running(&mut self, running: bool) {
        self.running = running;
    }

    fn turn_ordinal(&self) -> u128 {
        self.turn_ordinal
    }

    fn set_turn_ordinal(&mut self, turn: u128) {
        self.turn_ordinal = turn;
    }
}

struct BatchRow<P> {
    request: Request<P>,
    scheduled: SequenceStep,
    // Logical completion may precede the already-enqueued step's retirement.
    // Keep its physical row and cache ownership until that step is harvested.
    terminal: bool,
}

struct PreparedProgress<'a> {
    resident_tokens: u32,
    sampled_tokens: &'a [u32],
}

struct Batch<P> {
    rows: Vec<BatchRow<P>>,
    continuation: Option<Continuation>,
    resources: Option<WriterAccessLease>,
    prepared_at: Option<Instant>,
}

struct Continuation {
    plan: BatchPlan,
    issued: Option<u64>,
    ready: OnceLock<bool>,
}

pub struct EngineCore<P> {
    metrics: Option<EngineMetricsState>,
    in_flight: Option<Batch<P>>,
    quarantined: Option<Batch<P>>,
    runner_config: RunnerConfig,
    scheduler: Scheduler<Request<P>>,
    storage_waiting: Vec<Request<P>>,
    /// RESIN_RETRACT_RESTORE=1: a retracted request restores its prefix at readmission (`relookup_retracted`)
    /// instead of replaying its whole history.
    retract_restore: bool,
    /// RESIN_RESTORE_AT_ADMIT=1: a prefix found in prefix storage is loaded when admission selects its request, not
    /// when the request arrives; a waiting request holds no pages for it (`begin_admission_loads`).
    restore_at_admit: bool,
    scheduler_config: SchedulerConfig,
    /// Opt-in cap on prefill rows per step while decoders are present
    /// (`RESIN_SCHED_MAX_PREFILL_ROWS_WHILE_DECODING`; `None` = unbounded).
    max_prefill_rows_while_decoding: Option<NonZeroU32>,
    /// Whether decoders are present, for `prefill_budget_while_decoding` and
    /// `max_prefill_rows_while_decoding`; `None`: this engine's own running
    /// decoders (`set_decoders_present`).
    decoders_present: Option<bool>,
    /// Whether a decode step may be continued ahead while only prompts wait
    /// (`set_continue_beside_prefill`).
    continue_beside_prefill: bool,
    new_token_ratio: f64,
    minimum_new_token_ratio: f64,
    new_token_ratio_decay: f64,
    context_length: NonZeroU32,
    max_top_logprobs: u32,
    engine_id: u64,
    next_request_id: u64,
    next_batch_id: u64,
    kv_resources: Option<PagedKvResources>,
    /// None until chosen; behaves as `Raise`, and a server may pick its own default.
    storage_errors: Option<PrefixStorageErrors>,
    poisoned_error: Option<String>,
    closed: bool,
}

/// Whether recurrent STATE groups are excluded from prefix-cache alignment while
/// keeping their `block_tokens` as the decode-phase checkpoint cadence
/// (`RESIN_DECOUPLE_STATE_ALIGNMENT=1`; default off).
fn decouple_state_alignment_from_env() -> Result<bool> {
    match std::env::var("RESIN_DECOUPLE_STATE_ALIGNMENT") {
        Ok(value) if value == "1" => Ok(true),
        Ok(value) if value == "0" || value.is_empty() => Ok(false),
        Ok(value) => Err(Error::invalid(format!(
            "RESIN_DECOUPLE_STATE_ALIGNMENT must be '0' or '1', got {value:?}"
        ))),
        Err(std::env::VarError::NotPresent) => Ok(false),
        Err(std::env::VarError::NotUnicode(_)) => Err(Error::invalid(
            "RESIN_DECOUPLE_STATE_ALIGNMENT must be valid UTF-8 ('0' or '1')",
        )),
    }
}

impl<P: Clone> EngineCore<P> {
    pub fn new(
        runner_config: RunnerConfig,
        max_running_requests: usize,
        context_length: u32,
        scheduler_config: SchedulerConfig,
        prefix_cache: bool,
    ) -> Result<Self> {
        let decouple_state_alignment = decouple_state_alignment_from_env()?;
        let max_running_requests = NonZeroUsize::new(max_running_requests)
            .ok_or_else(|| Error::invalid("max_running_requests must be positive"))?;
        let context_length = NonZeroU32::new(context_length)
            .ok_or_else(|| Error::invalid("context_length must be positive"))?;
        if !scheduler_config.schedule_conservativeness.is_finite()
            || scheduler_config.schedule_conservativeness < 0.0
        {
            return Err(Error::invalid(
                "schedule_conservativeness must be finite and non-negative",
            ));
        }
        if runner_config.max_accepted_per_step == 0 {
            return Err(Error::invalid("max_accepted_per_step must be positive"));
        }
        let write_tokens = runner_config
            .decode_write_tokens()
            .ok_or_else(|| Error::invalid("decode cache write footprint overflows u32"))?;
        let kv_resources = runner_config
            .cache_layout
            .as_ref()
            .map(|layout| {
                if prefix_cache {
                    let mut resources = PagedKvResources::with_prefix_cache(layout.clone())?;
                    resources.set_decouple_state_alignment(decouple_state_alignment);
                    resources.set_interior_prefill_checkpoints(
                        runner_config.interior_prefill_checkpoints,
                    );
                    resources.set_prefix_cache_policy(256, 0)?;
                    Ok(resources)
                } else {
                    PagedKvResources::new(layout.clone())
                }
            })
            .transpose()?;
        if let Some(limit) = kv_resources
            .as_ref()
            .and_then(PagedKvResources::max_write_tokens)
            && write_tokens > limit.get()
        {
            return Err(Error::invalid(
                "decode cache write footprint exceeds the Window read/write capacity",
            ));
        }
        let max_prefill_rows_while_decoding = parse_max_prefill_rows_env(
            match std::env::var("RESIN_SCHED_MAX_PREFILL_ROWS_WHILE_DECODING") {
                Err(std::env::VarError::NotPresent) => None,
                Err(std::env::VarError::NotUnicode(_)) => {
                    return Err(Error::invalid(
                        "RESIN_SCHED_MAX_PREFILL_ROWS_WHILE_DECODING must be valid UTF-8",
                    ));
                }
                Ok(value) => Some(value),
            }
            .as_deref(),
        )?;
        let new_token_ratio = scheduler_config.initial_new_token_ratio();
        let minimum_new_token_ratio = new_token_ratio * MIN_NEW_TOKEN_RATIO_FACTOR;
        let new_token_ratio_decay =
            (new_token_ratio - minimum_new_token_ratio) / NEW_TOKEN_RATIO_DECAY_STEPS;
        let mut scheduler = Scheduler::new(max_running_requests);
        scheduler.set_mixed_steps(scheduler_config.mixed_steps && runner_config.mixed_steps);
        Ok(Self {
            metrics: None,
            in_flight: None,
            quarantined: None,
            runner_config,
            scheduler,
            storage_waiting: Vec::new(),
            retract_restore: std::env::var("RESIN_RETRACT_RESTORE").is_ok_and(|value| value == "1"),
            restore_at_admit: std::env::var("RESIN_RESTORE_AT_ADMIT").is_ok_and(|value| value == "1"),
            scheduler_config,
            max_prefill_rows_while_decoding,
            decoders_present: None,
            continue_beside_prefill: false,
            new_token_ratio,
            minimum_new_token_ratio,
            new_token_ratio_decay,
            context_length,
            max_top_logprobs: DEFAULT_MAX_TOP_LOGPROBS,
            engine_id: mint_engine_id()?,
            next_request_id: 1,
            next_batch_id: 1,
            kv_resources,
            storage_errors: None,
            poisoned_error: None,
            closed: false,
        })
    }

    pub fn id(&self) -> u64 {
        self.engine_id
    }

    pub fn set_prefix_storage(
        &mut self,
        storage: Box<dyn PrefixStorage>,
        max_inflight: NonZeroUsize,
        policy: PrefixStoragePolicy,
    ) -> Result<()> {
        if self.prefix_alignment().is_none() {
            return Err(Error::invalid("storage requires prefix caching"));
        }
        let resources = self.kv_resources.as_mut().unwrap();
        resources.eviction_hints = storage.wants_eviction_hints();
        resources.storage = Some((storage, max_inflight, policy));
        Ok(())
    }

    /// Choose whether a storage provider failure is raised or detaches the
    /// tier. None leaves the choice unset, which behaves as `Raise`.
    pub fn set_prefix_storage_errors(&mut self, errors: Option<PrefixStorageErrors>) {
        self.storage_errors = errors;
    }

    pub fn prefix_storage_errors(&self) -> Option<PrefixStorageErrors> {
        self.storage_errors
    }

    fn storage_pending(&self) -> bool {
        self.kv_resources
            .as_ref()
            .is_some_and(|r| r.storage_pending())
    }

    /// Retire finished storage operations. A provider failure releases its
    /// pages and reschedules its waiting request, if any, without the restore.
    /// The first failure of the poll is then returned, or under
    /// `PrefixStorageErrors::Disable` the tier is detached and serving goes on.
    pub fn poll_storage(&mut self, wait: bool) -> Result<()> {
        self.raise_if_open()?;
        let Some(resources) = self.kv_resources.as_mut().filter(|r| r.storage_pending()) else {
            return Ok(());
        };
        let mut restored = Vec::new();
        let mut from_device = Vec::new();
        resources.defer_loads = self.restore_at_admit;
        let polled = resources.poll_storage(wait, |id, count, mut pages| {
            if let Some(index) = self.storage_waiting.iter().position(|r| r.id == id) {
                let mut request = self.storage_waiting.swap_remove(index);
                if request.device_fallback > 0 && count <= request.device_fallback {
                    // storage has nothing longer than the device: its pages go back, the device match is restored
                    from_device.push(id);
                    request.device_fallback = 0;
                    self.scheduler.restore_rejected(vec![request]);
                    return pages;
                }
                request.device_fallback = 0;
                if count != 0 && pages.is_none() {
                    // RESIN_RESTORE_AT_ADMIT: a lookup's reference, loaded when admission selects the request
                    request.host_ref = count;
                    self.scheduler.restore_rejected(vec![request]);
                    return None;
                }
                let relooking = std::mem::take(&mut request.relooking);
                if count != 0 {
                    restored.push(id);
                    std::mem::swap(&mut request.cache, &mut pages);
                    request.resident_tokens = count;
                    if relooking {
                        // a retracted request's readmission restore: not a submission's cache hit
                        if let Some(metrics) = self.metrics.as_mut() {
                            metrics.retraction_restored(count, true);
                        }
                    } else {
                        request.lease.lock().unwrap().cached_tokens = count;
                        if let Some((metrics, state)) =
                            self.metrics.as_mut().zip(request.metrics.as_mut())
                        {
                            metrics.restored(state, count);
                        }
                    }
                }
                self.scheduler.restore_rejected(vec![request]);
            }
            pages
        });
        let polled = match polled {
            Err(PagedKvError::Storage(_))
                if self.storage_errors == Some(PrefixStorageErrors::Disable) =>
            {
                resources.storage = None;
                Ok(())
            }
            polled => polled.map_err(Error::from),
        };
        self.publish_restored(&restored)?;
        self.restore_from_device(&from_device)?;
        polled
    }

    /// Restore from the device cache the requests that asked storage first and
    /// found nothing longer there (their device match was set aside at submit).
    fn restore_from_device(&mut self, ids: &[u64]) -> Result<()> {
        let Some(resources) = self.kv_resources.as_mut() else {
            return Ok(());
        };
        for &id in ids {
            let Some(index) = self.scheduler.position(|request| request.id == id) else {
                continue;
            };
            let mut request = self.scheduler.remove(index);
            let restored = match (&request.cache_identity, request.cache.as_mut()) {
                (Some(identity), Some(pages)) => resources.restore_prefix(pages, &identity.key()),
                _ => Ok(0),
            };
            let relooking = std::mem::take(&mut request.relooking);
            if let Ok(count) = restored {
                if count != 0 {
                    request.resident_tokens = count;
                    if relooking {
                        if let Some(metrics) = self.metrics.as_mut() {
                            metrics.retraction_restored(count, false);
                        }
                    } else {
                        request.lease.lock().unwrap().cached_tokens = count;
                        if let Some((metrics, state)) = self.metrics.as_mut().zip(request.metrics.as_mut()) {
                            metrics.restored_from_device(state, count);
                        }
                    }
                }
            }
            self.scheduler.restore(index, request);
            restored.map_err(Error::from)?;
        }
        Ok(())
    }

    /// Publish checkpoints restored from storage to the device prefix cache,
    /// as forward progress publishes computed ones, so a repeat finds them on
    /// the device instead of loading them again.
    fn publish_restored(&mut self, restored: &[u64]) -> Result<()> {
        let Some(resources) = self.kv_resources.as_mut() else {
            return Ok(());
        };
        for &id in restored {
            let Some(index) = self.scheduler.position(|request| request.id == id) else {
                continue;
            };
            let mut request = self.scheduler.remove(index);
            let published = match (&request.cache_identity, request.cache.as_mut()) {
                (Some(identity), Some(pages)) => resources
                    .publish_restored_prefix(pages, &identity.key(), request.resident_tokens)
                    .map(drop),
                _ => Ok(()),
            };
            self.scheduler.restore(index, request);
            published?;
        }
        Ok(())
    }

    /// Enable native accounting before submission, preserving cumulative totals.
    pub fn enable_metrics(&mut self) -> Result<()> {
        if self.metrics.is_some() {
            return Ok(());
        }
        self.raise_if_open()?;
        if self.next_request_id != 1 {
            return Err(Error::invalid(
                "metrics must be enabled before submitting requests",
            ));
        }
        self.metrics = Some(EngineMetricsState::new());
        Ok(())
    }

    pub fn metrics_enabled(&self) -> bool {
        self.metrics.is_some()
    }

    /// Copy observations without device synchronization or runner callbacks.
    pub fn metrics_snapshot(&self) -> Option<EngineMetricsSnapshot> {
        let mut snapshot = self.metrics.as_ref()?.snapshot();
        (snapshot.waiting_requests, snapshot.running_requests) = self.request_counts();
        Some(snapshot)
    }

    /// Requests waiting to run (including those waiting on cache storage) and requests running.
    pub fn request_counts(&self) -> (usize, usize) {
        let waiting = self
            .scheduler
            .iter()
            .filter(|request| !request.running)
            .count()
            + self.storage_waiting.len();
        let running = self
            .scheduler
            .iter()
            .filter(|request| request.running)
            .count()
            + self
                .in_flight
                .iter()
                .chain(&self.quarantined)
                .flat_map(|batch| &batch.rows)
                .filter(|row| !row.terminal)
                .count();
        (waiting, running)
    }
    pub fn next_request_id(&self) -> u64 {
        self.next_request_id
    }
    /// The scheduler settings in effect, not the values requested at
    /// construction: `max_batch_tokens` and `prefill_chunk_size` after the
    /// runner's limits (and the KV pool's largest write), `mixed_steps` after
    /// `RunnerConfig::mixed_steps` and any `set_mixed_steps`, and
    /// `mixed_decode_cost` as the charge per decode row a mixed step uses
    /// (default `max_accepted_per_step`), and `prefill_budget_while_decoding`
    /// as the cap on a step's prefill tokens while decoders are present (the
    /// current budget, see `set_prefill_budget_while_decoding`, within the
    /// effective `max_batch_tokens`; `None`: no cap).
    /// `schedule_conservativeness` is as configured.
    pub fn scheduler_config(&self) -> SchedulerConfig {
        let planning = self.planning_config();
        SchedulerConfig {
            max_batch_tokens: planning.max_batch_tokens,
            prefill_chunk_size: planning.prefill_chunk_size,
            mixed_steps: self.mixed_steps(),
            mixed_decode_cost: Some(self.mixed_decode_cost()),
            prefill_budget_while_decoding: self.scheduler_config.prefill_budget_while_decoding.map(
                |cap| {
                    planning
                        .max_batch_tokens
                        .map_or(cap, |budget| budget.min(cap))
                },
            ),
            ..self.scheduler_config
        }
    }
    pub fn new_token_ratio(&self) -> f64 {
        self.new_token_ratio
    }
    pub fn context_length(&self) -> u32 {
        self.context_length.get()
    }

    pub fn max_top_logprobs(&self) -> u32 {
        self.max_top_logprobs
    }

    /// Set the alternative-count limit used for future admissions.
    pub fn set_max_top_logprobs(&mut self, max_top_logprobs: u32) {
        self.max_top_logprobs = max_top_logprobs;
    }
    pub fn has_work(&self) -> bool {
        self.in_flight.is_some() || !self.scheduler.is_empty() || self.storage_pending()
    }
    pub fn active_request_count(&self) -> usize {
        self.scheduler.len()
            + self.storage_waiting.len()
            + self.in_flight.as_ref().map_or(0, |batch| {
                batch.rows.iter().filter(|row| !row.terminal).count()
            })
    }

    pub fn ready_request_count(&self) -> usize {
        self.scheduler.len() + self.storage_waiting.len()
    }
    pub fn max_running_requests(&self) -> usize {
        self.scheduler.max_running_requests()
    }
    /// Whether a prefill step also carries the admitted decoders with its
    /// batch key (`SchedulerConfig::mixed_steps` and `RunnerConfig::mixed_steps`).
    pub fn mixed_steps(&self) -> bool {
        self.scheduler.mixed_steps()
    }
    /// Override `SchedulerConfig::mixed_steps`. Mixed steps stay off for a
    /// runner that does not declare `mixed_steps`.
    pub fn set_mixed_steps(&mut self, enabled: bool) {
        self.scheduler
            .set_mixed_steps(enabled && self.runner_config.mixed_steps);
    }
    /// Whether a `Decode`-gated step on this engine runs its admitted decoders
    /// while prefill work is ready (mixed steps off; default off).
    pub fn decode_on_prefill(&self) -> bool {
        self.scheduler.decode_gate_selects_decoders()
    }
    /// Let a `Decode`-gated step run this engine's admitted decoders while
    /// prefill work is ready, instead of an empty step (mixed steps off). A
    /// coordinator of several engines sets it between workloads, when no
    /// request is in flight; ungated steps are unchanged.
    pub fn set_decode_on_prefill(&mut self, enabled: bool) {
        self.scheduler.set_decode_gate_selects_decoders(enabled);
    }
    /// Budget tokens charged per decode row of a mixed step
    /// (`SchedulerConfig::mixed_decode_cost`, else `max_accepted_per_step`).
    fn mixed_decode_cost(&self) -> NonZeroU32 {
        self.scheduler_config.mixed_decode_cost.unwrap_or(
            NonZeroU32::new(self.runner_config.max_accepted_per_step)
                .expect("validated positive max_accepted_per_step"),
        )
    }
    /// Whether a decode step may be continued ahead while only prompts wait.
    pub fn continue_beside_prefill(&self) -> bool {
        self.continue_beside_prefill
    }
    /// Let a decode step be continued (launched ahead of its commit) while the
    /// scheduler holds only prefill-phase requests, which then wait for their
    /// turn as before. A coordinator of several engines that bounds the decode
    /// steps between prefills sets it, between workloads. Off (the default) a
    /// step is continued only when the scheduler is empty, so an engine that
    /// plans its own phases never continues past waiting work.
    pub fn set_continue_beside_prefill(&mut self, enabled: bool) {
        self.continue_beside_prefill = enabled;
    }
    /// Whether prefill work waits that the engine would select next, seen past
    /// a step in flight (whose rows have left the scheduler, and whose phase
    /// `next_phase` reports). A hint: the real cohort is planned after the
    /// in-flight step commits.
    pub fn prefill_waiting(&self) -> Result<bool> {
        self.raise_if_open()?;
        Ok(Phase::of_rows(
            self.selected_cohort(None)?
                .0
                .iter()
                .map(|request| request.phase()),
        ) == Some(Phase::Prefill))
    }
    /// Whether this engine holds an admitted request in its decode phase:
    /// waiting for its next decode step, or in the step in flight.
    pub fn has_running_decoders(&self) -> bool {
        self.scheduler
            .iter()
            .any(|request| request.is_running() && request.phase() == Phase::Decode)
            || self.in_flight.as_ref().is_some_and(|batch| {
                batch
                    .rows
                    .iter()
                    .any(|row| !row.terminal && row.scheduled.phase == Phase::Decode)
            })
    }
    /// Number of admitted requests currently in their decode phase:
    /// waiting for their next decode step, or in the step in flight.
    pub fn running_decode_count(&self) -> usize {
        self.scheduler
            .iter()
            .filter(|request| request.is_running() && request.phase() == Phase::Decode)
            .count()
            + self.in_flight.as_ref().map_or(0, |batch| {
                batch
                    .rows
                    .iter()
                    .filter(|row| !row.terminal && row.scheduled.phase == Phase::Decode)
                    .count()
            })
    }
    /// Override whether decoders are present for
    /// `SchedulerConfig::prefill_budget_while_decoding`, for the steps that
    /// follow; `None` (the default) uses `has_running_decoders`. A coordinator
    /// of several engines sets it before every step, so that each engine's
    /// prefill is capped while any engine of the step decodes.
    pub fn set_decoders_present(&mut self, present: Option<bool>) {
        self.decoders_present = present;
    }
    /// Replace `SchedulerConfig::prefill_budget_while_decoding` for the steps
    /// that follow (`None`: no cap). The cap is read when each step is
    /// planned, so a step already planned or in flight keeps the old one;
    /// callers change it between workloads, when no request is in flight.
    pub fn set_prefill_budget_while_decoding(&mut self, budget: Option<NonZeroU32>) {
        self.scheduler_config.prefill_budget_while_decoding = budget;
    }
    /// The cap on this step's prefill tokens, if decoders are present.
    fn prefill_token_cap(&self) -> Option<NonZeroU32> {
        let cap = self.scheduler_config.prefill_budget_while_decoding?;
        self.decoders_present
            .unwrap_or_else(|| self.has_running_decoders())
            .then_some(cap)
    }
    /// The cap on this step's prefill row count, if decoders are present.
    fn prefill_row_cap(&self) -> Option<NonZeroU32> {
        let cap = self.max_prefill_rows_while_decoding?;
        self.decoders_present
            .unwrap_or_else(|| self.has_running_decoders())
            .then_some(cap)
    }
    pub fn poisoned(&self) -> bool {
        self.poisoned_error.is_some()
    }
    pub fn closed(&self) -> bool {
        self.closed
    }
    pub fn poison_error(&self) -> Option<&str> {
        self.poisoned_error.as_deref()
    }
    pub fn cache_pool_id(&self) -> Option<u64> {
        self.kv_resources.as_ref().map(|r| r.pool().id())
    }
    pub fn cache_parent_capacity(&self) -> Option<u32> {
        self.kv_resources.as_ref().map(|r| r.parent_capacity())
    }
    pub fn cache_free_parent_count(&self) -> Option<usize> {
        self.kv_resources
            .as_ref()
            .map(|r| r.pool().free_parent_count())
    }
    pub fn cache_occupied_block_count(&self) -> Option<usize> {
        self.kv_resources
            .as_ref()
            .map(|r| r.pool().occupied_block_count())
    }
    /// The prefix cache's full counters (`PrefixCacheMetrics`), including state-checkpoint publication and the
    /// copy-on-write invariant's release count.
    pub fn prefix_cache_metrics(&self) -> Option<crate::resources::paged_kv::PrefixCacheMetrics> {
        self.kv_resources.as_ref().and_then(PagedKvResources::prefix_metrics)
    }

    pub fn prefix_cache_stats(&self) -> Option<(usize, u64, u64, u64)> {
        self.kv_resources
            .as_ref()
            .and_then(PagedKvResources::prefix_metrics)
            .map(|stats| {
                (
                    stats.entries as usize,
                    stats.hits,
                    stats.misses,
                    stats.evictions,
                )
            })
    }
    pub fn cache_metrics(&self) -> Option<CacheMetrics> {
        self.kv_resources.as_ref().map(PagedKvResources::metrics)
    }
    pub fn clear_prefix_cache(&mut self) -> Result<()> {
        self.raise_if_open()?;
        if let Some(resources) = self.kv_resources.as_mut() {
            resources.clear_prefix_cache()?;
        }
        Ok(())
    }

    /// Configure whether recurrent STATE groups are decoupled from prefix match
    /// alignment (call before `set_prefix_cache_policy` and before submitting requests).
    pub fn set_decouple_state_alignment(&mut self, enabled: bool) -> Result<()> {
        if self.next_request_id != 1 {
            return Err(Error::invalid(
                "decouple_state_alignment must be set before submitting requests",
            ));
        }
        if let Some(resources) = &mut self.kv_resources {
            resources.set_decouple_state_alignment(enabled);
        }
        Ok(())
    }

    /// Configure checkpoint opportunities and optional periodic retention.
    /// Must be set before submitting requests; runner block geometry is unchanged.
    pub fn set_prefix_cache_policy(
        &mut self,
        state_tracking_interval: u32,
        checkpoint_interval: u32,
    ) -> Result<()> {
        if state_tracking_interval == 0 {
            return Err(Error::invalid("state_tracking_interval must be positive"));
        }
        if self.next_request_id != 1 {
            return Err(Error::invalid(
                "prefix cache policy must be set before submitting requests",
            ));
        }
        if let Some(resources) = &mut self.kv_resources {
            resources.set_prefix_cache_policy(state_tracking_interval, checkpoint_interval)?;
        }
        Ok(())
    }
    fn planning_config(&self) -> PlanningConfig {
        let min_limit = |a: Option<NonZeroU32>, b: Option<NonZeroU32>| match (a, b) {
            (Some(a), Some(b)) => Some(a.min(b)),
            (a, b) => a.or(b),
        };
        let prefill_limit = min_limit(
            self.runner_config.prefill_chunk_size,
            self.kv_resources
                .as_ref()
                .and_then(PagedKvResources::max_write_tokens),
        );
        PlanningConfig {
            max_batch_tokens: min_limit(
                self.scheduler_config.max_batch_tokens,
                self.runner_config.max_batch_tokens,
            ),
            prefill_chunk_size: prefill_limit
                .map_or(self.scheduler_config.prefill_chunk_size, |limit| {
                    limit.min(self.scheduler_config.prefill_chunk_size)
                }),
            checkpoint_alignment: self.prefix_alignment().and_then(NonZeroU32::new),
            checkpoint_interval: self
                .kv_resources
                .as_ref()
                .map_or(0, PagedKvResources::checkpoint_interval),
            prefill_token_cap: self.prefill_token_cap(),
            prefill_row_cap: self.prefill_row_cap(),
            interior_prefill_checkpoints: self.runner_config.interior_prefill_checkpoints,
        }
    }

    pub fn submit(&mut self, input: Submission<P>) -> Result<RequestHandle> {
        self.submit_with(input, Ok)
    }
    /// Allocate the frontend handle before publishing a request into native state.
    pub fn submit_with<H>(
        &mut self,
        input: Submission<P>,
        make_handle: impl FnOnce(RequestHandle) -> Result<H>,
    ) -> Result<H> {
        self.raise_if_open()?;
        let submitted_at = self.metrics.as_ref().map(|_| Instant::now());
        let Submission {
            prompt_logprobs,
            prompt_top_logprobs,
            prompt_target_logprobs,
            token_ids,
            max_output_tokens,
            priority,
            batch_key,
            mut stop_token_ids,
            cache_key: cache_prompt,
            cache_salt,
            atomic_prefill_spans,
            payload,
        } = input;
        if token_ids.is_empty() {
            return Err(Error::invalid("token_ids must be non-empty"));
        }
        if prompt_top_logprobs > self.max_top_logprobs {
            return Err(Error::invalid(format!(
                "prompt_top_logprobs must be between 0 and {}",
                self.max_top_logprobs
            )));
        }
        if let Some(targets) = &prompt_target_logprobs {
            if targets.len() != token_ids.len() || !targets[0].is_empty() {
                return Err(Error::invalid(
                    "prompt_target_logprobs must match prompt length and begin with an empty row",
                ));
            }
            targets.iter().try_fold(0_u32, |total, row| {
                total
                    .checked_add(u32::try_from(row.len()).map_err(|_| {
                        Error::invalid("prompt target count exceeds u32 metadata range")
                    })?)
                    .ok_or_else(|| Error::invalid("prompt target count exceeds u32 metadata range"))
            })?;
        }
        let prompt_logprobs =
            prompt_logprobs || prompt_top_logprobs > 0 || prompt_target_logprobs.is_some();
        if cache_prompt
            .as_ref()
            .is_some_and(|key| key.len() != token_ids.len())
        {
            return Err(Error::invalid(
                "media cache_key must match token_ids length",
            ));
        }
        let mut previous_end = 0;
        let effective_limits = self.planning_config();
        let atomic_limit = effective_limits
            .max_batch_tokens
            .map_or(effective_limits.prefill_chunk_size, |budget| {
                budget.min(effective_limits.prefill_chunk_size)
            })
            .get();
        for &(start, end) in &atomic_prefill_spans {
            if start >= end
                || end as usize > token_ids.len()
                || start < previous_end
                || end - start > atomic_limit
            {
                return Err(Error::invalid(
                    "media token_spans must be sorted, disjoint, within the prompt, and fit one prefill row",
                ));
            }
            previous_end = end;
        }
        if max_output_tokens == Some(0) && !prompt_logprobs {
            return Err(Error::invalid(
                "max_output_tokens must be positive unless prompt_logprobs is enabled",
            ));
        }
        let max_output_tokens = max_output_tokens.unwrap_or_else(|| {
            (self.context_length.get() as usize).saturating_sub(token_ids.len()) + 1
        });
        let max_input_tokens = token_ids
            .len()
            .checked_add(max_output_tokens.saturating_sub(1))
            .filter(|length| *length <= u32::MAX as usize)
            .ok_or_else(|| {
                Error::invalid("maximum request input length exceeds the u32 metadata range")
            })? as u32;
        if max_input_tokens > self.context_length.get() {
            return Err(Error::invalid(format!(
                "request context length {max_input_tokens} exceeds Engine context_length {}",
                self.context_length.get()
            )));
        }

        let request_id = self.next_request_id;
        let next_request_id = request_id
            .checked_add(1)
            .ok_or_else(|| Error::internal("request id space is exhausted"))?;
        stop_token_ids.sort_unstable();
        stop_token_ids.dedup();
        // Create the caller-owned lease before any native admission side
        // effect. A Python allocation failure therefore leaves submission
        // fully transactional.
        let lease_state = Arc::new(Mutex::new(RequestLeaseState {
            prompt_logprobs: prompt_logprobs.then(|| vec![None; token_ids.len()]),
            ..RequestLeaseState::default()
        }));
        let lease = make_handle(RequestHandle {
            engine_id: self.engine_id,
            request_id,
            state: Arc::clone(&lease_state),
        })?;

        let mut pages = self
            .kv_resources
            .as_mut()
            .map(|resources| {
                resources
                    .attach(core_request_id(request_id), 0)
                    .map_err(Error::from)
            })
            .transpose()?;
        // Media may provide a same-length, digest-derived identity stream
        // in place of the raw token IDs.
        // KV entries do not retain predecessor distributions. Scoring must run
        // the prompt once, even when an ordinary request could reuse its KV.
        let cache_identity = self.prefix_alignment().map(|alignment| {
            PrefixIdentity::new(
                cache_prompt.unwrap_or_else(|| token_ids.clone()),
                PrefixKey::namespace(cache_salt.as_deref()),
                alignment,
            )
        });
        // A short device match must not hide a longer one in prefix storage: when
        // the device's match leaves more than one prefill chunk of the prompt
        // unread and a storage tier is attached, storage is asked first and the
        // device match is set aside, restored only if storage has none longer.
        let chunk = self.scheduler_config.prefill_chunk_size.get() as usize;
        let device_match = match (&self.kv_resources, cache_identity.as_ref()) {
            (Some(resources), Some(identity)) if !prompt_logprobs && resources.has_storage() => {
                resources.peek_prefix(&identity.key())
            }
            _ => 0,
        };
        let storage_first = device_match > 0
            && token_ids.len().saturating_sub(device_match as usize) > chunk
            && cache_identity.as_ref().is_some_and(|identity| {
                self.kv_resources
                    .as_mut()
                    .is_some_and(|r| r.start_storage(request_id, &identity.key()))
            });
        let resident_tokens = match (&mut self.kv_resources, &mut pages, cache_identity.as_ref()) {
            (Some(resources), Some(pages), Some(identity)) if !prompt_logprobs && !storage_first => resources
                .restore_prefix(pages, &identity.key())
                .map_err(Error::from)?,
            _ => 0,
        };
        let storage_pending = storage_first
            || (!prompt_logprobs
                && resident_tokens == 0
                && cache_identity.as_ref().is_some_and(|identity| {
                    self.kv_resources
                        .as_mut()
                        .is_some_and(|r| r.start_storage(request_id, &identity.key()))
                }));
        let device_fallback = if storage_first { device_match } else { 0 };
        let shared_prefix = match (&mut self.kv_resources, &cache_identity) {
            (Some(resources), Some(identity)) => {
                resources.observe_prompt(request_id, &identity.key())
            }
            _ => 0,
        };
        {
            let mut lease = lease_state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            lease.cached_tokens = resident_tokens;
            lease.shared_prefix_tokens = shared_prefix;
        }
        self.next_request_id = next_request_id;
        let metrics = self.metrics.as_mut().map(|metrics| {
            metrics.submit(
                token_ids.len() as u32,
                resident_tokens,
                submitted_at.expect("metrics-enabled submission has a timestamp"),
            )
        });
        self.scheduler.enqueue(Request {
            metrics,
            prompt_logprobs,
            prompt_top_logprobs,
            prompt_target_logprobs,
            id: request_id,
            lease: lease_state,
            priority,
            batch_key,
            turn_ordinal: 0,
            running: false,
            prompt: token_ids,
            cache_identity,
            shared_prefix,
            atomic_prefill_spans,
            resident_tokens,
            device_fallback,
            relookup: false,
            relooking: false,
            relooked: false,
            host_ref: 0,
            admit_restored: false,
            generated: Vec::new(),
            max_output_tokens,
            stop_token_ids,
            payload,
            cache: pages,
        });
        if storage_pending {
            let request = self.scheduler.remove(self.scheduler.len() - 1);
            self.storage_waiting.push(request);
        }
        Ok(lease)
    }
    pub fn step(&mut self, runner: &mut impl Runner<P>) -> Result<Vec<TokenEvent>> {
        self.step_with(runner, Ok)
    }

    /// Convert events before committing, so a frontend allocation failure is atomic.
    pub fn step_with<E>(
        &mut self,
        runner: &mut impl Runner<P>,
        make_event: impl FnMut(TokenEvent) -> Result<E>,
    ) -> Result<Vec<E>> {
        self.step_phase_with(runner, None, make_event)
    }

    /// A coordinator may gate dispatch without reserving or exposing a pending batch.
    ///
    /// `None` runs the scheduler's cohort. `Some(Prefill)`/`Some(Decode)` run
    /// only a cohort of that phase; with mixed steps enabled, where a mixed
    /// cohort would run they select its prefill part (the upstream cohort) or
    /// its admitted decoders instead of nothing. `Some(Mixed)` accepts any
    /// cohort, so a rank with only one kind of work still joins a mixed step;
    /// the plan's `phase` reports what was built.
    pub fn step_phase_with<E>(
        &mut self,
        runner: &mut impl Runner<P>,
        phase: Option<Phase>,
        make_event: impl FnMut(TokenEvent) -> Result<E>,
    ) -> Result<Vec<E>> {
        let Some(plan) = self.prepare_step(runner, phase)? else {
            return Ok(Vec::new());
        };
        let output = execution_call("forward", || runner.forward(plan));
        let output = output
            .as_ref()
            .map(OwnedTokenRows::view)
            .map_err(Clone::clone);
        self.complete_step_with(runner, output, make_event)
    }

    /// Freeze a plan and retain its requests and writer lease until completion.
    ///
    /// A device runtime may enqueue work and return immediately. Neither a
    /// second preparation nor retirement may reuse its pages before the exact
    /// accepted transaction is completed or rejected.
    pub fn prepare_step(
        &mut self,
        runner: &mut impl Runner<P>,
        phase: Option<Phase>,
    ) -> Result<Option<ExecutionPlan<P>>> {
        self.prepare_dispatch(runner, phase, false)
    }

    /// Prepare asynchronous decode admission with an optional engine-sized
    /// multi-step lease. Resource pressure or limits retain ordinary writes.
    pub fn prepare_overlap_step(
        &mut self,
        runner: &mut impl Runner<P>,
        phase: Option<Phase>,
    ) -> Result<Option<ExecutionPlan<P>>> {
        self.prepare_dispatch(runner, phase, true)
    }

    fn prepare_dispatch(
        &mut self,
        runner: &mut impl Runner<P>,
        phase: Option<Phase>,
        overlap: bool,
    ) -> Result<Option<ExecutionPlan<P>>> {
        self.raise_if_open()?;
        self.require_completed_step()?;
        let Some((batch, plan)) = self.prepare_batch(runner, phase, overlap)? else {
            return Ok(None);
        };
        self.in_flight = Some(batch);
        Ok(Some(plan))
    }

    pub fn has_in_flight_step(&self) -> bool {
        self.in_flight.is_some()
    }

    pub fn has_continuation(&self) -> bool {
        // Otherwise only prefill work waits, and a coordinator bounds how many
        // decode steps pass before it runs.
        (self.scheduler.is_empty()
            || self.continue_beside_prefill
                && self
                    .scheduler
                    .iter()
                    .all(|request| request.phase() == Phase::Prefill))
            && self.in_flight.as_ref().is_some_and(|batch| {
                batch.continuation.as_ref().is_some_and(|continuation| {
                    continuation.issued.is_none()
                        && *continuation
                            .ready
                            .get_or_init(|| self.can_continue(batch, &continuation.plan))
                })
            })
    }

    /// Harvest an enqueued result using the same atomic commit as synchronous execution.
    pub fn complete_step_with<E>(
        &mut self,
        runner: &mut impl Runner<P>,
        output: Result<TokenRows<'_>>,
        make_event: impl FnMut(TokenEvent) -> Result<E>,
    ) -> Result<Vec<E>> {
        self.complete_dispatch(runner, output, make_event, false)
    }

    fn complete_dispatch<E>(
        &mut self,
        runner: &mut impl Runner<P>,
        output: Result<TokenRows<'_>>,
        make_event: impl FnMut(TokenEvent) -> Result<E>,
        continuing: bool,
    ) -> Result<Vec<E>> {
        self.raise_if_open()?;
        if continuing
            && self
                .in_flight
                .as_ref()
                .and_then(|batch| batch.continuation.as_ref())
                .and_then(|continuation| continuation.issued)
                .is_none()
        {
            return Err(Error::internal("Engine has no issued decode continuation"));
        }
        let Some(mut batch) = self.in_flight.take() else {
            return Err(Error::internal("Engine has no in-flight step to complete"));
        };
        // A rejection promises that persistent state is unchanged. Every other
        // execution failure keeps the exact requests and writer lease quarantined.
        let output = match output {
            Err(error)
                if !continuing
                    && error.kind == ErrorKind::Rejected
                    && !batch.rows.iter().any(|row| row.terminal) =>
            {
                self.release_kv_access(batch.resources.take());
                self.scheduler
                    .restore_rejected(batch.rows.into_iter().map(|row| row.request).collect());
                return Err(error);
            }
            Err(error) => {
                // A successor already uses the lease. The prior step cannot return it.
                let stage = if continuing {
                    "overlapped execution failed after enqueue"
                } else {
                    "runner forward failed after accepting work"
                };
                return self.quarantine(batch, stage, error);
            }
            Ok(output) => output,
        };
        self.complete_batch(runner, batch, output, make_event, continuing)
    }

    /// Check whether the active lease can continue the supplied batch. The
    /// engine's own frozen table determines the lease, even if a caller edits
    /// its copy of the plan.
    pub fn retain_continuation(&mut self, plan: &ExecutionPlan<P>) -> bool {
        self.in_flight
            .as_ref()
            .and_then(|batch| batch.continuation.as_ref())
            .is_some_and(|active| {
                active.plan.batch_id == plan.batch_id
                    && active.plan.sequence_ids == plan.sequence_ids
            })
            && self.has_continuation()
    }

    fn can_continue(&self, batch: &Batch<P>, plan: &BatchPlan) -> bool {
        let Some(layout) = &self.runner_config.cache_layout else {
            return false;
        };
        let maximum = u64::from(self.runner_config.max_accepted_per_step);
        let two_step_writes = maximum
            + u64::from(
                self.runner_config
                    .decode_write_tokens()
                    .expect("validated decode write footprint"),
            );
        let min_remaining = if continuation_tail_enabled() {
            1
        } else {
            2 * maximum
        };
        let context_limit = u64::from(self.context_length.get());
        for row in &batch.rows {
            let remaining = row
                .request
                .max_output_tokens
                .saturating_sub(row.request.generated.len()) as u64;
            let write_end = u64::from(row.scheduled.token_start()) + two_step_writes;
            if row.terminal || remaining <= min_remaining || write_end > context_limit {
                return false;
            }
        }

        let checkpoint_alignment = self.decode_checkpoint_alignment();
        layout.groups().iter().enumerate().all(|(index, layout)| {
            plan.cache_groups[index].covers_continuation(
                layout,
                &plan.context_lengths,
                two_step_writes,
                checkpoint_alignment,
            )
        })
    }

    /// Issue one successor from the current writer lease. The host uses the
    /// maximum accepted length; the device substitutes its exact feedback.
    pub fn continuation_batch(&mut self) -> Result<Option<BatchPlan>> {
        self.raise_if_open()?;
        if !self.has_continuation() {
            return Ok(None);
        }
        let continuation = self
            .in_flight
            .as_mut()
            .unwrap()
            .continuation
            .as_mut()
            .unwrap();
        let mut plan = continuation.plan.clone();
        plan.batch_id = self.next_batch_id;
        let next_batch_id = self
            .next_batch_id
            .checked_add(1)
            .ok_or_else(|| Error::internal("batch id space is exhausted"))?;
        let maximum = self.runner_config.max_accepted_per_step;
        for context in &mut plan.context_lengths {
            *context += maximum;
        }
        let contexts = &plan.context_lengths;
        for (group, layout) in Arc::make_mut(&mut plan.cache_groups).iter_mut().zip(
            self.runner_config
                .cache_layout
                .as_ref()
                .expect("continuation keeps resources")
                .groups(),
        ) {
            for (row, &position) in contexts.iter().enumerate() {
                if layout.is_recurrent() {
                    group.append_block_offsets[row] = 0;
                    continue;
                }
                group.append_block_offsets[row] = position % layout.block_tokens();
                let logical = position / layout.block_tokens();
                let relative = logical
                    .checked_sub(group.block_table_start_indices[row])
                    .ok_or_else(|| Error::internal("continuation precedes its KV lease"))?;
                let address = group.block_indptr[row] + relative;
                if address >= group.block_indptr[row + 1] {
                    return Err(Error::internal("continuation exceeds its KV lease"));
                }
                group.append_slab_ids[row] = group.block_slab_ids[address as usize];
                group.append_slotnums[row] = group.block_slotnums[address as usize];
            }
            if let Some(state) = &mut group.state {
                // Restoring the initial checkpoint is ordered before the
                // first launch and must never overwrite a later live state.
                state.restore_copies.clear();
            }
        }
        continuation.issued = Some(plan.batch_id);
        self.next_batch_id = next_batch_id;
        Ok(Some(plan))
    }

    /// Native-runner adapter that includes the original request payloads.
    pub fn continuation_plan(&mut self) -> Result<Option<ExecutionPlan<P>>> {
        let Some(batch) = self.continuation_batch()? else {
            return Ok(None);
        };
        let payloads = execution_call("continuation payload cloning", || {
            Ok(self
                .in_flight
                .as_ref()
                .unwrap()
                .rows
                .iter()
                .map(|row| row.request.payload.clone())
                .collect())
        })?;
        Ok(Some(ExecutionPlan { batch, payloads }))
    }

    /// Commit the previous output while the next device step uses the same
    /// page lease. Terminal rows keep their original physical slots and cache
    /// ownership until that next step completes; its outputs are discarded.
    pub fn complete_continuing_step_with<E>(
        &mut self,
        runner: &mut impl Runner<P>,
        output: Result<TokenRows<'_>>,
        make_event: impl FnMut(TokenEvent) -> Result<E>,
    ) -> Result<Vec<E>> {
        self.complete_dispatch(runner, output, make_event, true)
    }

    fn selected_cohort(&self, gate: Option<Phase>) -> Result<(Vec<&Request<P>>, Selection)> {
        let (mut requests, mut selection) = self.scheduler.selected_phase(gate);
        let admitted = self.admission_prefix_len(&requests)?;
        if admitted == 0 {
            (requests, selection) = self.scheduler.selected_running();
        } else {
            requests.truncate(admitted);
            selection.truncate(admitted);
        }
        if reads_short_prompts_first()
            && requests
                .iter()
                .all(|request| request.phase() == Phase::Prefill)
        {
            // After admission, so which requests fit memory does not change.
            selection.sort_by_key(&mut requests, |request| {
                (request.prompt.len() + request.generated.len())
                    .saturating_sub(request.resident_tokens as usize) as u64
            });
        }
        Ok((requests, selection))
    }

    /// Read-only proposal using the same admission fallback as actual dispatch.
    ///
    /// `Some(Mixed)` when the next ungated step would carry admitted decoders
    /// together with prefill work (mixed steps enabled). This is the cohort
    /// before token-budget planning: if the decode rows consume the whole
    /// budget, the plan built for it is a `Decode` plan.
    pub fn next_phase(&self) -> Result<Option<Phase>> {
        self.raise_if_open()?;
        if let Some(batch) = &self.in_flight {
            return Ok(Phase::of_rows(
                batch.rows.iter().map(|row| row.scheduled.phase),
            ));
        }
        Ok(Phase::of_rows(
            self.selected_cohort(None)?
                .0
                .iter()
                .map(|request| request.phase()),
        ))
    }

    fn prepare_batch(
        &mut self,
        runner: &mut impl Runner<P>,
        phase: Option<Phase>,
        overlap: bool,
    ) -> Result<Option<(Batch<P>, ExecutionPlan<P>)>> {
        self.raise_if_open()?;
        // The caller's gate, narrowed to the admitted decoders while a mixed
        // cohort's prefill rows wait for memory (see the capacity miss below).
        let mut gate = phase;
        loop {
            self.poll_storage(false)?;
            if self.scheduler.is_empty() {
                return Ok(None);
            }

            let (scheduled_rows, selection, mut decode_reservation_lookahead) = {
                let (selected_requests, mut selection) = self.selected_cohort(gate)?;
                if self.restore_at_admit {
                    let load: Vec<u64> = selected_requests
                        .iter()
                        .filter(|request| request.host_ref > 0 && request.resident_tokens == 0)
                        .map(|request| request.id)
                        .collect();
                    if !load.is_empty() {
                        drop((selected_requests, selection));
                        self.begin_admission_loads(&load)?;
                        continue;
                    }
                }
                if self.retract_restore {
                    let relook: Vec<u64> = selected_requests
                        .iter()
                        .filter(|request| request.relookup)
                        .map(|request| request.id)
                        .collect();
                    if !relook.is_empty() {
                        drop((selected_requests, selection));
                        self.relookup_retracted(&relook)?;
                        continue;
                    }
                }
                let Some(cohort) =
                    Phase::of_rows(selected_requests.iter().map(|request| request.phase()))
                else {
                    return Ok(None);
                };
                if gate.is_some_and(|gate| gate != Phase::Mixed && gate != cohort) {
                    return Ok(None);
                }
                let planning = self.planning_config();
                // A mixed cohort schedules all of its decoders (the decoders with
                // the anchor's batch key); the token budget limits its prefill rows.
                let scheduled_rows = if cohort == Phase::Mixed {
                    schedule_mixed_requests(&selected_requests, planning, self.mixed_decode_cost())?
                } else {
                    schedule_requests(&selected_requests, planning)?
                };
                if scheduled_rows.is_empty() {
                    return Err(Error::internal(
                        "scheduler produced no token-bearing rows for a nonempty cohort",
                    ));
                }
                if scheduled_rows
                    .iter()
                    .zip(&selected_requests)
                    .any(|(row, request)| {
                        row.phase == Phase::Prefill
                            && !row.sample
                            && (row.token_start() != 0
                                || row.token_end() != Some(request.prompt_length()))
                    })
                    && !self.runner_config.continuation_prefill
                {
                    return Err(Error::invalid(
                        "prefill_chunk_size creates continuation rows but runner_config.continuation_prefill is false",
                    ));
                }
                selection.truncate(scheduled_rows.len());
                let maximum = u64::from(self.runner_config.max_accepted_per_step);
                let tail_opt = continuation_tail_enabled();
                let min_remaining = if tail_opt { 1 } else { 2 * maximum };
                let reserve_continuation = overlap
                    && self.runner_config.cache_layout.is_some()
                    && scheduled_rows
                        .iter()
                        .zip(&selected_requests)
                        .all(|(row, request)| {
                            row.phase == Phase::Decode
                                && request
                                    .max_output_tokens
                                    .saturating_sub(request.generated.len())
                                    as u64
                                    > min_remaining
                        });
                let lookahead = if reserve_continuation {
                    let layout = self.runner_config.cache_layout.as_ref().unwrap();
                    let writes = u64::from(self.runner_config.decode_write_tokens().unwrap());
                    let page = layout
                        .groups()
                        .iter()
                        .filter(|group| !group.is_recurrent())
                        .map(|group| u64::from(group.block_tokens().get()))
                        .max()
                        .unwrap_or(0);
                    // Reserve history pages of progress plus the two-step
                    // physical write envelope. The plan's actual CSR, rather than
                    // a second runner setting, authenticates the resulting lease.
                    let pages_ahead = if tail_opt { 4 } else { 1 };
                    let mut span = pages_ahead * page + maximum + writes;
                    for group in layout.groups() {
                        if let Some(limit) = group.max_write_tokens() {
                            span = span.min(u64::from(limit.get()));
                        }
                    }
                    for (row, request) in scheduled_rows.iter().zip(&selected_requests) {
                        let remaining = request
                            .max_output_tokens
                            .saturating_sub(request.generated.len())
                            as u64;
                        let rem_cap = if tail_opt {
                            (remaining - 1 + writes).max(maximum + writes)
                        } else {
                            remaining - 1 + writes
                        };
                        span = span
                            .min(u64::from(
                                self.context_length.get().saturating_sub(row.token_start()),
                            ))
                            .min(rem_cap);
                        for group in layout.groups() {
                            if let Some(limit) = group.max_write_tokens() {
                                let start = u64::from(row.token_start());
                                let block = u64::from(group.block_tokens().get());
                                // Every advertised page is pinned in full. Keep
                                // its rounded tail inside the WINDOW write guard.
                                let end = (start + u64::from(limit.get())) / block * block;
                                span = span.min(end.saturating_sub(start));
                            }
                        }
                    }
                    if span >= maximum + writes {
                        (span - 1) as u32
                    } else {
                        self.runner_config.decode_write_lookahead()
                    }
                } else {
                    self.runner_config.decode_write_lookahead()
                };
                (scheduled_rows, selection, lookahead)
            };
            let batch_id = self.next_batch_id;
            self.next_batch_id = self
                .next_batch_id
                .checked_add(1)
                .ok_or_else(|| Error::internal("batch id space is exhausted"))?;
            for row in &scheduled_rows {
                let end = row
                    .token_end()
                    .ok_or_else(|| Error::invalid("scheduled token range overflows u32"))?;
                if row.phase == Phase::Decode
                    && end.checked_add(decode_reservation_lookahead).is_none()
                {
                    return Err(Error::invalid("decode cache write lookahead overflows u32"));
                }
            }
            let mut scheduled = self.scheduler.take_selected(selection);
            for request in &mut scheduled {
                request.admit_restored = false;
            }

            // A prepared cohort resolves in one place. Before runner acceptance,
            // failure releases access and discards uncommitted cold allocations;
            // resident/replay state stays owned by its request for the next attempt.
            let mut acquired_kv = None;
            let mut capacity_miss = None;
            let plan = (|| {
                if let Some(resources) = self.kv_resources.as_mut() {
                    if decode_reservation_lookahead > self.runner_config.decode_write_lookahead() {
                        let requests = scheduled
                            .iter()
                            .zip(&scheduled_rows)
                            .map(|(request, row)| {
                                (
                                    request
                                        .cache
                                        .as_ref()
                                        .expect("managed request has cache state"),
                                    row.token_start(),
                                    row.token_end().expect("validated scheduled range")
                                        + decode_reservation_lookahead,
                                )
                            })
                            .collect::<Vec<_>>();
                        if !resources.can_ensure_contexts(&requests)? {
                            decode_reservation_lookahead =
                                self.runner_config.decode_write_lookahead();
                        }
                    }
                    for (request, row) in scheduled.iter_mut().zip(&scheduled_rows) {
                        let end = row.token_end().expect("validated scheduled range");
                        let context = end
                            + if row.phase == Phase::Decode {
                                decode_reservation_lookahead
                            } else {
                                0
                            };
                        resources
                            .ensure_context(
                                request
                                    .cache
                                    .as_mut()
                                    .expect("managed request has cache state"),
                                row.token_start(),
                                context,
                            )
                            .map_err(|error| {
                                if matches!(error, CachePoolError::InsufficientCapacity { .. }) {
                                    capacity_miss = Some((request.id, row.phase));
                                }
                                Error::from(error)
                            })?;
                    }
                    let requests = scheduled
                        .iter()
                        .map(|request| RequestResourceRef {
                            request_id: core_request_id(request.id),
                            state: request
                                .cache
                                .as_ref()
                                .expect("managed request has cache state"),
                        })
                        .collect::<Vec<_>>();
                    acquired_kv = Some(resources.acquire(
                        &requests,
                        &scheduled_rows,
                        decode_reservation_lookahead,
                    )?);
                } else if scheduled.iter().any(|request| request.cache.is_some()) {
                    return Err(Error::internal(
                        "unmanaged Engine request unexpectedly owns KV resource state",
                    ));
                }
                // Cloning payloads is caller code, before execution can have effects.
                catch_unwind(AssertUnwindSafe(|| {
                    build_plan(
                        batch_id,
                        &scheduled,
                        &scheduled_rows,
                        acquired_kv.as_mut().map(|access| &mut access.groups),
                        self.scheduler.mixed_steps(),
                    )
                }))
                .unwrap_or_else(|_| {
                    Err(Error::rejected(
                        "payload cloning panicked before runner execution",
                    ))
                })
            })();
            let plan = match plan {
                Ok(plan) => plan,
                Err(error) => {
                    self.release_kv_access(acquired_kv.take().map(|access| access.lease));
                    let rollback = self.kv_resources.as_mut().map_or(Ok(()), |resources| {
                        scheduled
                            .iter_mut()
                            .filter(|request| !request.is_running() && request.resident_tokens == 0)
                            .try_for_each(|request| {
                                resources.reset(
                                    request
                                        .cache
                                        .as_mut()
                                        .expect("managed request has cache state"),
                                )
                            })
                    });
                    self.scheduler.restore_rejected(scheduled);
                    rollback?;
                    if let Some((request_id, row_phase)) = capacity_miss {
                        if self.storage_pending() {
                            return Ok(None);
                        }
                        // Mixed-step policy (a deliberate trade-off): a mixed step
                        // leases its decode rows first, and a prefill row that no
                        // longer fits beside them waits for memory. The step retries
                        // with the decoders alone instead of retracting a request
                        // (upstream's answer to a prefill miss), so running decoders
                        // never lose their KV to admit or continue a prompt. The cost
                        // is prefill latency under sustained pressure: the prompt
                        // waits until decoders finish or retraction frees pages.
                        if row_phase == Phase::Prefill
                            && scheduled_rows.iter().any(|row| row.phase == Phase::Decode)
                        {
                            gate = Some(Phase::Decode);
                            continue;
                        }
                        if self.retract_one(runner, row_phase == Phase::Prefill)? {
                            // Retraction changed the cohort and freed pages: select
                            // again under the caller's gate, prefill rows included.
                            gate = phase;
                            continue;
                        }
                        // No other owner can make room. Retire only the request
                        // whose growth failed, not the inference loop.
                        let failure = Error::memory(format!("not enough KV cache: {error}"));
                        let retired = self.abort_scheduled(runner, request_id, Some(failure))?;
                        debug_assert!(retired, "failed allocation belongs to a ready request");
                        return Ok(None);
                    }
                    return Err(error);
                }
            };
            let batch = Batch {
                // Mixed plans, like prefill plans, are synchronous: never continued or overlapped.
                continuation: (plan.phase == Phase::Decode && !plan.cache_groups.is_empty()).then(
                    || Continuation {
                        plan: plan.batch.clone(),
                        issued: None,
                        ready: OnceLock::new(),
                    },
                ),
                prepared_at: self.metrics.as_ref().map(|_| Instant::now()),
                rows: scheduled
                    .into_iter()
                    .zip(scheduled_rows)
                    .map(|(request, scheduled)| BatchRow {
                        request,
                        scheduled,
                        terminal: false,
                    })
                    .collect(),
                resources: acquired_kv.map(|access| access.lease),
            };

            return Ok(Some((batch, plan)));
        }
    }

    fn complete_batch<E>(
        &mut self,
        runner: &mut impl Runner<P>,
        mut batch: Batch<P>,
        output_token_ids: TokenRows<'_>,
        mut make_event: impl FnMut(TokenEvent) -> Result<E>,
        continuing: bool,
    ) -> Result<Vec<E>> {
        // Validate the complete execution result before terminal output limits
        // can hide writes beyond the leased capacity or extra prefill tokens.
        let (logprobs, prompt_logprobs, state_checkpoints) =
            match execution_call("receipt access", || {
                Ok((
                    runner.logprobs(),
                    runner.prompt_logprobs(),
                    runner.state_checkpoints(),
                ))
            }) {
                Ok(receipt) => receipt,
                Err(error) => return self.quarantine(batch, "runner receipt access failed", error),
            };
        if let Err(error) = self
            .validate_runner_output(&batch.rows, output_token_ids)
            .and_then(|()| logprobs.map_or(Ok(()), |scores| scores.validate(output_token_ids)))
        {
            return self.quarantine(batch, "runner output exceeds its execution contract", error);
        }
        // Decode and mixed steps advance the running decoders.
        let decoded_batch = batch
            .rows
            .iter()
            .any(|row| row.scheduled.phase == Phase::Decode);

        // Prepare owned scores before cleanup; publish them with logical progress.
        let prompt_updates = if let Some(scores) = prompt_logprobs {
            let requested = batch.rows.iter().map(|row| {
                row.request
                    .prompt_score_range(row.scheduled)
                    .map(move |position| {
                        (
                            row.request.prompt_top_logprobs,
                            row.request.prompt_targets(position),
                        )
                    })
            });
            if let Err(error) = scores.validate_prompt(requested) {
                return self.quarantine(batch, "invalid prompt scores", error);
            }
            batch
                .rows
                .iter()
                .enumerate()
                .map(|(index, row)| {
                    (0..row.request.prompt_score_range(row.scheduled).len())
                        .map(|column| scores.token(index, column))
                        .collect::<Vec<_>>()
                })
                .collect::<Vec<_>>()
        } else {
            if batch
                .rows
                .iter()
                .any(|row| !row.request.prompt_score_range(row.scheduled).is_empty())
            {
                return self.quarantine(
                    batch,
                    "invalid prompt scores",
                    Error::execution("runner did not return requested prompt logprobs"),
                );
            }
            Vec::new()
        };

        let mut retired = Vec::with_capacity(batch.rows.len());
        let mut retired_ids = Vec::new();
        let event_capacity = output_token_ids.token_count();
        let mut events = Vec::with_capacity(event_capacity);
        let mut committed_token_ids: Vec<&[u32]> = Vec::with_capacity(batch.rows.len());
        for (row_index, (row, token_ids)) in
            batch.rows.iter().zip(output_token_ids.iter()).enumerate()
        {
            let request = &row.request;
            if row.terminal {
                // This physical row ran after its previous result reached a
                // stop token. Validate its execution above, then ignore it.
                retired.push(true);
                retired_ids.push(request.id);
                committed_token_ids.push(&[]);
                continue;
            }
            if !row.scheduled.sample {
                let finished = request.max_output_tokens == 0
                    && row.scheduled.token_end() == Some(request.prompt_length());
                retired.push(finished);
                if finished {
                    retired_ids.push(request.id);
                }
                committed_token_ids.push(token_ids);
                continue;
            }
            let remaining = request
                .max_output_tokens
                .saturating_sub(request.generated.len());
            let mut committed = 0;
            let mut finished = false;
            for (token_index, &token_id) in token_ids.iter().take(remaining).enumerate() {
                let finish_reason = if request.stop_token_ids.binary_search(&token_id).is_ok() {
                    Some(CompletionReason::Stop)
                } else if request.generated.len() + committed + 1 >= request.max_output_tokens {
                    Some(CompletionReason::Length)
                } else {
                    None
                };
                finished = finish_reason.is_some();
                let event = match execution_call("event conversion", || {
                    make_event(TokenEvent {
                        request_id: request.id,
                        token_id,
                        index: request.generated.len() + committed,
                        finished,
                        finish_reason,
                        logprobs: logprobs.and_then(|scores| scores.token(row_index, token_index)),
                    })
                }) {
                    Ok(event) => event,
                    Err(error) => {
                        return self.quarantine(batch, "token event construction failed", error);
                    }
                };
                events.push(event);
                committed += 1;
                if finished {
                    break;
                }
            }
            retired.push(finished);
            if finished {
                retired_ids.push(request.id);
            }
            committed_token_ids.push(&token_ids[..committed]);
        }

        let prepared_progress =
            match Self::prepare_scheduled_progress(&mut batch.rows, &committed_token_ids) {
                Ok(prepared) => prepared,
                Err(error) => {
                    return self.quarantine(batch, "native progress commit failed", error);
                }
            };

        if let Some(resources) = &mut self.kv_resources {
            let progress = batch
                .rows
                .iter()
                .zip(&prepared_progress)
                .zip(output_token_ids.iter())
                .map(|((row, visible), physical)| {
                    let physical_prefix = if row.terminal {
                        0
                    } else {
                        row.scheduled
                            .token_end()
                            .expect("validated scheduled range")
                            + if row.scheduled.phase == Phase::Decode {
                                physical.len() as u32 - 1
                            } else {
                                0
                            }
                    };
                    (
                        row.request.id,
                        physical_prefix,
                        visible.resident_tokens,
                        row.terminal,
                    )
                });
            if let Err(error) = resources.accept_state_checkpoints(progress, state_checkpoints) {
                return self.quarantine(
                    batch,
                    "invalid state checkpoint receipt",
                    Error::from(error),
                );
            }
            resources.finish_state_initialization(batch.rows.iter().map(|row| row.request.id));
        } else if !state_checkpoints.is_empty() {
            return self.quarantine(
                batch,
                "unexpected state checkpoint receipt",
                Error::invalid("state checkpoints require managed cache resources"),
            );
        }

        let mut survivors = Vec::new();
        if !continuing {
            // Validate every physical retirement and reserve all destination
            // storage before asking the runner or any allocator to release state.
            for (row, retire) in batch.rows.iter().zip(&retired) {
                if *retire && let Err(error) = self.validate_request_cache(&row.request) {
                    return self.quarantine(batch, "native cache retirement failed", error);
                }
            }
            if survivors
                .try_reserve_exact(batch.rows.len().saturating_sub(retired_ids.len()))
                .is_err()
            {
                let error = Error::memory("could not reserve surviving request storage");
                return self.quarantine(batch, "native survivor storage failed", error);
            }
            if !retired_ids.is_empty()
                && let Err(error) = execution_call("release", || runner.release(&retired_ids))
            {
                return self.quarantine(batch, "runner release failed", error);
            }
            // Runner cleanup proves physical execution is terminal. Only now
            // may its writer lease return and cache pages become reusable.
            self.release_kv_access(batch.resources.take());
            if let Err(error) = self.publish_batch_prefixes(&mut batch, &prepared_progress) {
                return self.quarantine(batch, "native prefix publication failed", error);
            }
            for (row, retire) in batch.rows.iter_mut().zip(&retired) {
                if *retire && let Err(error) = self.retire_request_cache(&mut row.request) {
                    return self.quarantine(
                        batch,
                        "native cache retirement failed after preflight",
                        error,
                    );
                }
            }
        }

        // Logical progress becomes visible only after every fallible physical
        // cleanup step has completed.
        let committed_at = self.metrics.as_ref().map(|_| Instant::now());
        if let Some(metrics) = &mut self.metrics {
            let now = committed_at.expect("metrics-enabled commit has a timestamp");
            let prepared_at = batch
                .prepared_at
                .expect("metrics-enabled batch has a timestamp");
            for ((row, progress), &finished) in
                batch.rows.iter_mut().zip(&prepared_progress).zip(&retired)
            {
                if row.terminal {
                    continue;
                }
                metrics.commit(
                    row.request
                        .metrics
                        .as_mut()
                        .expect("metrics-enabled request"),
                    prepared_at,
                    now,
                    if row.scheduled.phase == Phase::Prefill {
                        row.scheduled.token_count().get()
                    } else {
                        0
                    },
                    progress.sampled_tokens.len(),
                    finished,
                );
            }
        }
        Self::apply_scheduled_progress(&mut batch.rows, prepared_progress);
        for (row, updates) in batch.rows.iter().zip(prompt_updates) {
            if updates.is_empty() {
                continue;
            }
            let mut state = row
                .request
                .lease
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let scores = state
                .prompt_logprobs
                .as_mut()
                .expect("scored request owns score storage");
            let start = row.scheduled.token_start() as usize + 1;
            for (score, update) in scores[start..start + updates.len()].iter_mut().zip(updates) {
                *score = update;
            }
        }
        if continuing {
            let continuation = batch
                .continuation
                .as_mut()
                .expect("issued continuation owns a plan");
            continuation.ready.take();
            let template = &mut continuation.plan;
            template.batch_id = continuation
                .issued
                .take()
                .expect("successor consumes one lease issue");
            for (slot, (row, retire)) in batch.rows.iter_mut().zip(retired).enumerate() {
                if retire {
                    complete_request_lease(
                        &row.request.lease,
                        Ok(std::mem::take(&mut row.request.generated)),
                        false,
                    );
                    row.terminal = true;
                } else {
                    let position = row.request.resident_tokens;
                    row.scheduled.tokens = TokenRange {
                        start: position,
                        count: NonZeroU32::MIN,
                    };
                    template.context_lengths[slot] = position;
                    template.token_ids[slot] = *row
                        .request
                        .generated
                        .last()
                        .expect("decode continuation has generated tokens");
                }
            }
            self.in_flight = Some(batch);
        } else {
            for (row, retire) in batch.rows.drain(..).zip(retired) {
                let request = row.request;
                if retire {
                    if !row.terminal {
                        complete_request_lease(&request.lease, Ok(request.generated), false);
                    }
                } else {
                    survivors.push(request);
                }
            }
            self.scheduler.requeue_survivors(survivors);
        }
        if decoded_batch {
            self.decay_new_token_ratio();
        }
        let idle = !self.has_work();
        if let Some(metrics) = &mut self.metrics {
            metrics.set_idle(
                idle,
                committed_at.expect("metrics-enabled commit has a timestamp"),
            );
        }
        Ok(events)
    }

    pub fn cancel(&mut self, runner: &mut impl Runner<P>, request: &RequestHandle) -> Result<bool> {
        self.raise_if_open()?;
        self.require_completed_step()?;
        if request.engine_id != self.engine_id {
            return Err(Error::invalid("RequestLease belongs to a different Engine"));
        }
        let request_id = request.request_id;
        if let Some(index) = self.storage_waiting.iter().position(|r| r.id == request_id) {
            self.scheduler
                .restore_rejected(vec![self.storage_waiting.swap_remove(index)]);
        }
        self.abort_scheduled(runner, request_id, None)
    }

    fn abort_scheduled(
        &mut self,
        runner: &mut impl Runner<P>,
        request_id: u64,
        failure: Option<Error>,
    ) -> Result<bool> {
        if let Some(index) = self.scheduler.position(|request| request.id == request_id) {
            let mut request = self.scheduler.remove(index);
            if let Err(error) = self.validate_request_cache(&request) {
                self.scheduler.restore(index, request);
                self.poison("native cache cancellation retirement failed", &error);
                return Err(error);
            }
            if let Err(error) = execution_call("release", || runner.release(&[request_id])) {
                self.scheduler.restore(index, request);
                self.poison("runner release failed during ready cancellation", &error);
                return Err(error);
            }
            if let Err(error) = self.retire_request_cache(&mut request) {
                self.scheduler.restore(index, request);
                self.poison(
                    "native cache cancellation retirement failed after preflight",
                    &error,
                );
                return Err(error);
            }
            let cancelled = failure.is_none();
            let result = failure.map_or_else(|| Ok(request.generated), Err);
            complete_request_lease(&request.lease, result, cancelled);
            let idle = !self.has_work();
            if let Some(metrics) = &mut self.metrics {
                metrics.abort();
                metrics.set_idle(idle, Instant::now());
            }
            return Ok(true);
        }

        Ok(false)
    }

    pub fn close(&mut self, runner: &mut impl Runner<P>) -> Result<()> {
        if self.closed {
            return Ok(());
        }
        self.raise_if_poisoned()?;
        self.require_completed_step()?;
        let failure = self.drain_storage("storage could not retire")?;
        self.scheduler
            .restore_rejected(std::mem::take(&mut self.storage_waiting));
        self.retire_ready(runner)?;
        // Retirement may publish the request's final rolling checkpoint.
        let failure = failure.or(self.drain_storage("final checkpoint storage could not retire")?);
        if let Some(resources) = self.kv_resources.as_mut() {
            resources.clear_prefix_cache().map_err(Error::from)?;
        }
        self.closed = true;
        if let Some(metrics) = &mut self.metrics {
            metrics.close();
        }
        failure.map_or(Ok(()), Err)
    }

    /// Wait for every storage operation. A provider failure has already
    /// released its pages, so it is returned for the caller to report once
    /// shutdown completes; an operation that cannot retire quarantines the Engine.
    fn drain_storage(&mut self, stage: &str) -> Result<Option<Error>> {
        match self.poll_storage(true) {
            Ok(()) => Ok(None),
            Err(error) if error.kind == ErrorKind::Storage => Ok(Some(error)),
            Err(error) => {
                self.poison_message(stage);
                Err(error)
            }
        }
    }
}

impl<P: Clone> EngineCore<P> {
    pub fn prefix_alignment(&self) -> Option<u32> {
        self.kv_resources
            .as_ref()
            .and_then(PagedKvResources::prefix_alignment)
    }

    pub fn decode_checkpoint_alignment(&self) -> Option<u32> {
        self.kv_resources
            .as_ref()
            .and_then(PagedKvResources::decode_checkpoint_alignment)
    }

    pub fn prefix_cache_checkpoint_interval(&self) -> Option<u32> {
        self.kv_resources
            .as_ref()
            .filter(|resources| resources.prefix_alignment().is_some())
            .map(PagedKvResources::checkpoint_interval)
    }

    fn publish_batch_prefixes(
        &mut self,
        batch: &mut Batch<P>,
        progress: &[PreparedProgress],
    ) -> Result<()> {
        let Some(resources) = &mut self.kv_resources else {
            return Ok(());
        };
        if resources.prefix_alignment().is_none() {
            return Ok(());
        }
        for (row, progress) in batch.rows.iter_mut().zip(progress) {
            if progress.resident_tokens == 0 {
                continue;
            }
            // a prefill step that does not sample ends inside the prompt (paged_kv: prompt boundaries);
            // with RESIN_M_WINDOW_PUBLISH=1, the aligned prompt end on a sampling prefill is also retained.
            let prompt_interior = row.scheduled.phase == Phase::Prefill
                && (!row.scheduled.sample
                    || crate::resources::paged_kv::window_publish_enabled());
            let request = &mut row.request;
            let Some(identity) = &request.cache_identity else {
                continue;
            };
            let identity = identity.key();
            if progress.resident_tokens as usize > identity.len() {
                return Err(Error::internal(
                    "resident KV progress exceeds the request token history",
                ));
            }
            let pages = request
                .cache
                .as_mut()
                .expect("prefix-enabled requests own managed pages");
            resources
                .publish_ready_prefixes(
                    pages,
                    &identity,
                    progress.resident_tokens,
                    prompt_interior,
                )
                .map_err(Error::from)?;
        }
        Ok(())
    }

    fn estimated_context(&self, request: &Request<P>) -> u32 {
        let future_inputs = request.max_output_tokens.saturating_sub(1);
        let estimated_future = ((future_inputs as f64) * self.new_token_ratio).ceil() as usize;
        let estimate = request
            .prompt
            .len()
            .saturating_add(estimated_future)
            .max(
                request
                    .prefill_length()
                    .expect("active request length is valid") as usize,
            )
            .min(self.context_length.get() as usize);
        estimate as u32
    }

    fn admission_prefix_len(&self, selected: &[&Request<P>]) -> Result<usize> {
        let Some(resources) = &self.kv_resources else {
            return Ok(selected.len());
        };
        if selected.iter().all(|request| request.is_running()) {
            return Ok(selected.len());
        }

        let mut estimate = resources.admission_estimate();
        let mut running_count = 0;
        for request in self.scheduler.iter().filter(|request| request.is_running()) {
            estimate.include(request.cache.as_ref(), self.estimated_context(request))?;
            running_count += 1;
        }
        let selected_running = selected
            .iter()
            .take_while(|request| request.is_running())
            .count();
        let mut admitted = selected_running;
        for request in &selected[selected_running..] {
            let parents = estimate
                .include(request.cache.as_ref(), self.estimated_context(request))
                .map_err(Error::from)?;
            if parents > u64::from(resources.parent_capacity())
                && (running_count != 0 || admitted != 0)
            {
                break;
            }
            admitted += 1;
        }
        Ok(admitted.max(usize::from(running_count == 0 && !selected.is_empty())))
    }

    fn decay_new_token_ratio(&mut self) {
        self.new_token_ratio =
            (self.new_token_ratio - self.new_token_ratio_decay).max(self.minimum_new_token_ratio);
    }

    fn update_new_token_ratio_after_retraction(&mut self) {
        let running = self.scheduler.iter().filter(|request| request.is_running());
        let (count, generated, limits) = running.fold(
            (0usize, 0usize, 0usize),
            |(count, generated, limits), request| {
                (
                    count + 1,
                    generated.saturating_add(request.generated.len()),
                    limits.saturating_add(request.max_output_tokens),
                )
            },
        );
        self.new_token_ratio = if count == 0 {
            self.scheduler_config.initial_new_token_ratio()
        } else {
            ((generated.saturating_add(RETRACTION_DECODE_HEADROOM * count)) as f64
                / limits.saturating_add(1) as f64)
                .min(1.0)
        };
    }

    /// Whether retracted requests restore their prefix at readmission (RESIN_RETRACT_RESTORE=1 at construction).
    pub fn set_retract_restore(&mut self, on: bool) {
        self.retract_restore = on;
    }

    /// Whether a prefix found in prefix storage is loaded at admission rather than at arrival
    /// (RESIN_RESTORE_AT_ADMIT=1 at construction).
    pub fn set_restore_at_admit(&mut self, on: bool) {
        self.restore_at_admit = on;
    }

    /// Whether a request's prompt boundary keeps normal recency and is offered to prefix storage when its prompt ends
    /// (RESIN_PROMPT_BOUNDARY_WRITE_THROUGH=1 at construction).
    pub fn set_prompt_boundary_write_through(&mut self, on: bool) {
        if let Some(resources) = self.kv_resources.as_mut() {
            resources.boundary_write_through = on;
        }
    }

    /// RESIN_RESTORE_AT_ADMIT=1: admission selected these waiting requests, each holding only a reference to a prefix in
    /// prefix storage: their loads start now, into pages allocated now (evicting device prefixes for room, as a
    /// submission's load does), and the requests wait outside the scheduler until the load completes (`poll_storage`),
    /// so neither the wait nor `retract_one` can drop the restore. The copy runs on the storage provider's own stream
    /// while the engine keeps stepping the running requests. No room even after eviction: the request computes its
    /// prefix instead (its reference is dropped).
    fn begin_admission_loads(&mut self, ids: &[u64]) -> Result<()> {
        for &id in ids {
            let Some(index) = self.scheduler.position(|request| request.id == id) else {
                continue;
            };
            let mut request = self.scheduler.remove(index);
            let length = std::mem::take(&mut request.host_ref);
            let started = match (self.kv_resources.as_mut(), request.cache_identity.as_ref()) {
                (Some(resources), Some(identity)) if length > 0 => {
                    resources.begin_load(request.id, &identity.key(), length)?
                }
                _ => false,
            };
            if started {
                request.admit_restored = true;
                self.storage_waiting.push(request);
            } else {
                self.scheduler.restore(index, request);
            }
        }
        Ok(())
    }

    /// RESIN_RETRACT_RESTORE=1: a request retracted while running restores its history (prompt and generated
    /// tokens) from the device prefix cache, or asks prefix storage first when the device leaves more than one prefill
    /// chunk of it unread, as a submission does; its replay then starts at the restored length instead of token 0.
    /// The lookup is made when admission selects the request again (`prepare_batch`), when the memory its replay
    /// needs is there for the restore, not at retraction, when it is not (and restored pages would make it the next
    /// victim of `retract_one`).
    fn relookup_retracted(&mut self, ids: &[u64]) -> Result<()> {
        if self.kv_resources.is_none() {
            return Ok(());
        }
        for &id in ids {
            if let Some(index) = self.scheduler.position(|request| request.id == id) {
                self.relookup_one(index)?;
            }
        }
        Ok(())
    }

    fn relookup_one(&mut self, index: usize) -> Result<()> {
        let mut request = self.scheduler.remove(index);
        request.relookup = false;
        request.relooked = true;
        let chunk = self.scheduler_config.prefill_chunk_size.get() as usize;
        let history = request.prefill_length()? as usize;
        let resources = self.kv_resources.as_mut().expect("checked above");
        enum Found {
            Nothing,
            Storage(u32),
            Device(Result<u32>),
        }
        let found = match (request.cache_identity.as_ref(), request.cache.as_mut()) {
            (Some(identity), Some(pages)) if request.resident_tokens == 0 => {
                let key = identity.key();
                let device = if resources.has_storage() { resources.peek_prefix(&key) } else { 0 };
                if resources.has_storage()
                    && history.saturating_sub(device as usize) > chunk
                    && resources.start_storage(request.id, &key)
                {
                    Found::Storage(device)
                } else {
                    Found::Device(resources.restore_prefix(pages, &key).map_err(Error::from))
                }
            }
            _ => Found::Nothing,
        };
        match found {
            Found::Nothing => self.scheduler.restore(index, request),
            Found::Storage(device) => {
                request.device_fallback = device;
                request.relooking = true;
                self.storage_waiting.push(request);
            }
            Found::Device(restored) => {
                if let Ok(&count) = restored.as_ref()
                    && count != 0
                {
                    request.resident_tokens = count;
                    if let Some(metrics) = &mut self.metrics {
                        metrics.retraction_restored(count, false);
                    }
                }
                self.scheduler.restore(index, request);
                restored?;
            }
        }
        Ok(())
    }

    fn retract_one(&mut self, runner: &mut impl Runner<P>, prefill_miss: bool) -> Result<bool> {
        let running_count = self
            .scheduler
            .iter()
            .filter(|request| request.is_running())
            .count();
        let resources = self.kv_resources.as_ref().expect("managed cache pressure");
        let Some((index, _)) = self
            .scheduler
            .iter()
            .enumerate()
            .filter(|(_, request)| {
                !request.admit_restored
                    && request.cache.as_ref().is_some_and(|pages| {
                        resources.reclaimable(pages) && (!request.is_running() || running_count > 1)
                    })
            })
            // Waiting prefix hits can pin pages outside admission estimates.
            // Release those owners before replaying admitted work; otherwise a
            // retracted prefill can be readmitted forever while decode stalls.
            .min_by_key(|(_, request)| {
                (
                    request.is_running(),
                    request.generated.len(),
                    Reverse(request.prompt.len()),
                )
            })
        else {
            return Ok(false);
        };
        let mut request = self.scheduler.remove(index);

        if request.is_running()
            && let Err(error) = execution_call("release", || runner.release(&[request.id]))
        {
            self.scheduler.restore(index, request);
            self.poison("runner release failed during request retraction", &error);
            return Err(error);
        }
        let pages = request
            .cache
            .as_mut()
            .expect("retraction victim owns managed cache state");
        if let Err(error) = self
            .kv_resources
            .as_mut()
            .expect("managed cache state keeps its allocator")
            .reset(pages)
        {
            self.scheduler.restore(index, request);
            let error = Error::from(error);
            self.poison(
                "native cache reset failed during request retraction",
                &error,
            );
            return Err(error);
        }
        let (running, dropped) = (request.is_running(), request.resident_tokens);
        request.resident_tokens = 0;
        if let Some(metrics) = &mut self.metrics {
            metrics.retract(running, prefill_miss, dropped);
        }
        // A running victim always; a waiting one (it held a prefix restored at submission, from the host tier most
        // often: 141 of 174 retractions on the fixed benchmark) once until it computes again, so a request retracted
        // again right after its lookup is not looked up again (it would hold the same pages and be the next victim).
        request.relookup = self.retract_restore
            && (running || !request.relooked)
            && !request.prompt_logprobs
            && request.cache_identity.is_some();
        self.scheduler.requeue_retracted(request);
        self.update_new_token_ratio_after_retraction();
        Ok(true)
    }

    pub fn raise_if_open(&self) -> Result<()> {
        if self.closed {
            return Err(Error::internal("Engine is closed"));
        }
        self.raise_if_poisoned()
    }

    fn require_completed_step(&self) -> Result<()> {
        if self.in_flight.is_some() {
            return Err(Error::internal(
                "Engine must drain its in-flight step first",
            ));
        }
        Ok(())
    }

    fn raise_if_poisoned(&self) -> Result<()> {
        if let Some(error) = &self.poisoned_error {
            return Err(Error::internal(format!(
                "Engine is poisoned and its resources are quarantined: {error}"
            )));
        }
        Ok(())
    }

    fn poison(&mut self, stage: &str, error: &Error) {
        if self.poisoned_error.is_none() {
            self.poisoned_error = Some(format!("{stage}: {error}"));
        }
    }

    pub fn poison_message(&mut self, message: impl Into<String>) {
        if self.poisoned_error.is_none() {
            self.poisoned_error = Some(message.into());
        }
    }

    fn quarantine<T>(&mut self, batch: Batch<P>, stage: &str, error: Error) -> Result<T> {
        self.quarantined = Some(batch);
        self.poison(stage, &error);
        Err(error)
    }

    fn retire_ready(&mut self, runner: &mut impl Runner<P>) -> Result<()> {
        if self.scheduler.is_empty() {
            return Ok(());
        }
        let request_ids = self
            .scheduler
            .iter()
            .map(|request| request.id)
            .collect::<Vec<_>>();
        let retirement_validation = self
            .scheduler
            .iter()
            .try_for_each(|request| self.validate_request_cache(request));
        if let Err(error) = retirement_validation {
            self.poison("native cache retirement failed during Engine close", &error);
            return Err(error);
        }
        let mut retired = Vec::new();
        retired
            .try_reserve_exact(self.scheduler.len())
            .map_err(|_| Error::memory("could not reserve ready request retirement"))?;

        if let Err(error) = execution_call("release", || runner.release(&request_ids)) {
            self.poison("runner release failed during Engine close", &error);
            return Err(error);
        }
        retired.extend(self.scheduler.drain());
        for mut request in retired {
            if let Err(error) = self.retire_request_cache(&mut request) {
                self.poison(
                    "native cache retirement failed after close preflight",
                    &error,
                );
                return Err(error);
            }
            complete_request_lease(&request.lease, Ok(request.generated), true);
            if let Some(metrics) = &mut self.metrics {
                metrics.abort();
            }
        }
        Ok(())
    }

    fn validate_request_cache(&self, request: &Request<P>) -> Result<()> {
        match (self.kv_resources.as_ref(), request.cache.as_ref()) {
            (Some(resources), Some(pages)) => resources
                .pool()
                .validate_request(pages)
                .map_err(Error::from),
            (None, None) => Ok(()),
            _ => Err(Error::internal(
                "request and Engine cache ownership disagree",
            )),
        }
    }

    fn retire_request_cache(&mut self, request: &mut Request<P>) -> Result<()> {
        if let (Some(resources), Some(identity)) = (&mut self.kv_resources, &request.cache_identity)
        {
            resources.retain_request_prefix(request.id, &identity.key())?;
        }
        if let Some(pages) = request.cache.take()
            && let Err(failure) = self
                .kv_resources
                .as_mut()
                .expect("request KV pages keep their resources")
                .retire(pages)
        {
            request.cache = Some(failure.request);
            return Err(Error::from(failure.error));
        }
        Ok(())
    }

    fn prepare_scheduled_progress<'a>(
        rows: &mut [BatchRow<P>],
        output_token_ids: &[&'a [u32]],
    ) -> Result<Vec<PreparedProgress<'a>>> {
        if rows.len() != output_token_ids.len() {
            return Err(Error::internal(
                "dense runner output does not cover every scheduled row",
            ));
        }
        let mut prepared = Vec::with_capacity(rows.len());
        for (row, &token_ids) in rows.iter_mut().zip(output_token_ids) {
            let request = &mut row.request;
            if row.terminal {
                prepared.push(PreparedProgress {
                    resident_tokens: request.resident_tokens,
                    sampled_tokens: &[],
                });
                continue;
            }
            let scheduled = row.scheduled;
            let token_end = request.validate_step(scheduled)?;
            if token_ids.is_empty() {
                return Err(Error::internal(
                    "sampled runner output rows must contain at least one token",
                ));
            }
            if scheduled.sample {
                request
                    .generated
                    .try_reserve(token_ids.len())
                    .map_err(|_| Error::memory("could not reserve generated-token storage"))?;
            }
            let resident_tokens = if scheduled.phase == Phase::Decode {
                let additional = u32::try_from(token_ids.len() - 1)
                    .map_err(|_| Error::invalid("speculative token row is too long"))?;
                token_end
                    .checked_add(additional)
                    .ok_or_else(|| Error::invalid("request token position space is exhausted"))?
            } else {
                token_end
            };
            // Track accepted output even when an overlapping continuation defers
            // prefix publication. Snapshots still stop at resident_tokens.
            if scheduled.sample
                && let Some(identity) = &mut request.cache_identity
            {
                identity.extend(token_ids);
            }
            prepared.push(PreparedProgress {
                resident_tokens,
                sampled_tokens: if scheduled.sample { token_ids } else { &[] },
            });
        }
        Ok(prepared)
    }

    fn apply_scheduled_progress(rows: &mut [BatchRow<P>], prepared: Vec<PreparedProgress<'_>>) {
        assert_eq!(rows.len(), prepared.len());
        for (row, progress) in rows.iter_mut().zip(prepared) {
            row.request.resident_tokens = progress.resident_tokens;
            row.request.relooked = false; // it computed: a later retraction may look it up again
            row.request
                .generated
                .extend_from_slice(progress.sampled_tokens);
        }
    }

    fn validate_runner_output(
        &self,
        rows: &[BatchRow<P>],
        token_rows: TokenRows<'_>,
    ) -> Result<()> {
        if rows.len() != token_rows.len() {
            return Err(Error::internal(format!(
                "runner returned {} token rows for {} sequences",
                token_rows.len(),
                rows.len()
            )));
        }
        for (row, tokens) in rows.iter().zip(token_rows.iter()) {
            if tokens.is_empty() {
                return Err(Error::internal("runner returned an empty token row"));
            }
            if row.scheduled.phase == Phase::Prefill && tokens.len() != 1 {
                return Err(Error::internal(
                    "speculative token rows are only supported during decode",
                ));
            }
            let maximum = u64::from(self.runner_config.max_accepted_per_step);
            if tokens.len() as u64 > maximum {
                return Err(Error::internal(format!(
                    "runner returned {} decode tokens but declared output maximum is {maximum}",
                    tokens.len(),
                )));
            }
        }
        Ok(())
    }

    fn release_kv_access(&mut self, access: Option<WriterAccessLease>) {
        if let Some(access) = access {
            self.kv_resources
                .as_mut()
                .expect("writer access keeps its KV resources")
                .release(access);
        }
    }
}
fn build_plan<P: Clone>(
    batch_id: u64,
    requests: &[Request<P>],
    scheduled_rows: &[SequenceStep],
    kv_groups: Option<&mut Vec<KvGroupPlan>>,
    mixed_steps: bool,
) -> Result<ExecutionPlan<P>> {
    if requests.len() != scheduled_rows.len() {
        return Err(Error::internal(
            "scheduled row metadata does not cover every request",
        ));
    }
    if requests.is_empty() {
        return Err(Error::invalid("cannot build an empty batch"));
    }
    if requests
        .iter()
        .any(|request| request.cache.is_some() != kv_groups.is_some())
    {
        return Err(Error::internal(
            "scheduled request and KV resource view ownership disagree",
        ));
    }
    let batch_key = requests.first().and_then(|request| request.batch_key);
    if requests
        .iter()
        .any(|request| request.batch_key != batch_key)
    {
        return Err(Error::internal(
            "scheduler selected requests with different batch keys",
        ));
    }
    let row_phases: Vec<Phase> = scheduled_rows.iter().map(|row| row.phase).collect();
    let phase = Phase::of_rows(row_phases.iter().copied()).expect("nonempty batch");
    if phase == Phase::Mixed && !mixed_steps {
        return Err(Error::internal(
            "scheduler selected requests from different phases",
        ));
    }
    if row_phases
        .windows(2)
        .any(|pair| pair[0] != Phase::Decode && pair[1] == Phase::Decode)
    {
        return Err(Error::internal(
            "a mixed batch must place its decode rows before its prefill rows",
        ));
    }

    let mut token_ids = Vec::new();
    let mut sequence_ids = Vec::with_capacity(requests.len());
    let mut token_indptr = Vec::with_capacity(requests.len() + 1);
    let mut context_lengths = Vec::with_capacity(requests.len());
    let mut prefill_lengths = Vec::with_capacity(requests.len());
    let mut payloads = Vec::with_capacity(requests.len());
    let mut sampling_mask = Vec::with_capacity(requests.len());
    let mut prompt_score_indices = Vec::new();
    let mut prompt_score_token_ids = Vec::new();
    let mut prompt_score_indptr = vec![0];
    let mut prompt_score_top_counts = Vec::new();
    let mut prompt_target_indptr = Vec::new();
    let mut prompt_target_token_ids = Vec::new();
    token_indptr.push(0);

    for (request, scheduled) in requests.iter().zip(scheduled_rows) {
        sequence_ids.push(request.id);
        payloads.push(request.payload.clone());
        let token_end = request.validate_step(*scheduled)?;
        for position in request.prompt_score_range(*scheduled) {
            if prompt_target_indptr.is_empty() {
                prompt_target_indptr.push(0);
            }
            prompt_score_indices
                .push((token_ids.len() + position - scheduled.token_start() as usize) as u32);
            prompt_score_token_ids.push(request.prompt[position + 1]);
            prompt_score_top_counts.push(request.prompt_top_logprobs);
            prompt_target_token_ids.extend_from_slice(request.prompt_targets(position));
            prompt_target_indptr.push(u32::try_from(prompt_target_token_ids.len()).map_err(
                |_| Error::invalid("batch prompt target count exceeds u32 metadata range"),
            )?);
        }
        prompt_score_indptr.push(prompt_score_indices.len() as u32);
        let start = scheduled.token_start() as usize;
        let end = token_end as usize;
        let prompt_end = end.min(request.prompt.len());
        if start < prompt_end {
            token_ids.extend_from_slice(&request.prompt[start..prompt_end]);
        }
        if end > request.prompt.len() {
            let generated_start = start.saturating_sub(request.prompt.len());
            let generated_end = end - request.prompt.len();
            token_ids.extend_from_slice(&request.generated[generated_start..generated_end]);
        }
        context_lengths.push(scheduled.token_start());
        prefill_lengths.push(request.prefill_length()?);
        sampling_mask.push(scheduled.sample);
        token_indptr.push(
            u32::try_from(token_ids.len())
                .map_err(|_| Error::invalid("batch token count exceeds the u32 CSR range"))?,
        );
    }

    // Transfer the already-frozen vectors after every fallible validation and
    // payload clone. The batch keeps the independent lease through execution.
    let cache_groups = kv_groups.map_or_else(Arc::default, |groups| std::mem::take(groups).into());
    Ok(ExecutionPlan {
        batch: BatchPlan {
            batch_id,
            batch_key,
            phase,
            row_phases,
            sequence_ids,
            context_lengths,
            prefill_lengths,
            token_ids,
            token_indptr,
            sampling_mask,
            cache_groups,
            prompt_score_indices,
            prompt_score_token_ids,
            prompt_score_indptr,
            prompt_score_top_counts,
            prompt_target_indptr,
            prompt_target_token_ids,
        },
        payloads,
    })
}

fn request_progress<P>(requests: &[&Request<P>]) -> Result<Vec<RequestProgress>> {
    requests
        .iter()
        .map(|request| {
            Ok(RequestProgress {
                phase: request.phase(),
                prefill_length: request.prefill_length()?,
                logical_context: request.logical_context()?,
                sample_at_prefill_end: request.sample_at_prefill_end(),
                atomic_prefill_spans: request.atomic_prefill_spans.clone(),
                shared_prefix: request.shared_prefix,
            })
        })
        .collect()
}

fn schedule_requests<P>(
    requests: &[&Request<P>],
    config: PlanningConfig,
) -> Result<Vec<SequenceStep>> {
    Ok(schedule_ready_prefix(&request_progress(requests)?, config)?)
}

/// Plan a mixed cohort: its decoders (first) and its prefill rows share one budget.
fn schedule_mixed_requests<P>(
    requests: &[&Request<P>],
    config: PlanningConfig,
    decode_row_cost: NonZeroU32,
) -> Result<Vec<SequenceStep>> {
    Ok(schedule_mixed_prefix(
        &request_progress(requests)?,
        config,
        decode_row_cost,
    )?)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::resources::kv::{KvGroupLayout, KvRetention};

    fn request(
        id: u64,
        prompt: &[u32],
        generated: &[u32],
        pages: Option<RequestPages>,
    ) -> Request<()> {
        Request {
            metrics: None,
            prompt_logprobs: false,
            prompt_top_logprobs: 0,
            prompt_target_logprobs: None,
            id,
            lease: Arc::new(Mutex::new(RequestLeaseState::default())),
            priority: 0,
            batch_key: None,
            turn_ordinal: 0,
            running: false,
            prompt: prompt.to_vec(),
            cache_identity: None,
            shared_prefix: 0,
            atomic_prefill_spans: Vec::new(),
            resident_tokens: if generated.is_empty() {
                0
            } else {
                (prompt.len() + generated.len() - 1) as u32
            },
            device_fallback: 0,
            relookup: false,
            relooking: false,
            relooked: false,
            host_ref: 0,
            admit_restored: false,
            generated: generated.to_vec(),
            max_output_tokens: 8,
            stop_token_ids: Vec::new(),
            payload: (),
            cache: pages,
        }
    }

    fn history_layout() -> KvLayout {
        KvLayout::new(
            8,
            vec![
                KvGroupLayout::new(4, 1, KvRetention::FullContext).unwrap(),
                KvGroupLayout::new(2, 2, KvRetention::FullContext).unwrap(),
            ],
        )
        .unwrap()
    }
    fn window_layout() -> KvLayout {
        KvLayout::new(
            4,
            vec![
                KvGroupLayout::new(
                    4,
                    1,
                    KvRetention::SlidingWindow {
                        tokens: NonZeroU32::new(4).unwrap(),
                    },
                )
                .unwrap()
                .with_read_window_tokens(1)
                .unwrap(),
            ],
        )
        .unwrap()
    }
    fn planning(config: SchedulerConfig) -> PlanningConfig {
        PlanningConfig {
            max_batch_tokens: config.max_batch_tokens,
            prefill_chunk_size: config.prefill_chunk_size,
            checkpoint_alignment: None,
            checkpoint_interval: 0,
            prefill_token_cap: None,
            prefill_row_cap: None,
            interior_prefill_checkpoints: false,
        }
    }
    #[test]
    fn heterogeneous_phase_schedule_is_rejected() {
        let prefill = request(1, &[10, 11, 12], &[], None);
        let decode = request(2, &[20, 21], &[99], None);
        let scheduled = [&prefill, &decode];
        let error =
            schedule_requests(&scheduled, planning(SchedulerConfig::default())).unwrap_err();

        assert!(
            error
                .to_string()
                .contains("scheduler selected requests from different phases")
        );
    }

    #[test]
    fn mixed_plans_are_built_only_with_mixed_steps_enabled() {
        let decode = || request(1, &[1, 2, 3], &[9], None);
        let prefill = || request(2, &[4, 5, 6], &[], None);
        let step = |phase, start, count| SequenceStep {
            phase,
            tokens: crate::TokenRange {
                start,
                count: NonZeroU32::new(count).unwrap(),
            },
            sample: true,
        };
        let rows = [step(Phase::Decode, 3, 1), step(Phase::Prefill, 0, 3)];
        let requests = [decode(), prefill()];
        // Upstream (mixed steps off) rejects any phase mixture, as before.
        let error = build_plan(1, &requests, &rows, None, false).unwrap_err();
        assert!(
            error
                .to_string()
                .contains("scheduler selected requests from different phases")
        );
        let plan = build_plan(1, &requests, &rows, None, true).unwrap();
        assert_eq!(plan.phase, Phase::Mixed);
        assert_eq!(plan.row_phases, [Phase::Decode, Phase::Prefill]);
        // Even with mixed steps on, decode rows must come first.
        let reversed = [rows[1], rows[0]];
        assert!(build_plan(1, &[prefill(), decode()], &reversed, None, true).is_err());
    }

    #[test]
    fn retracted_history_endpoint_is_known_before_the_first_replay_chunk() {
        let mut replay = request(1, &[10, 11, 12], &[20, 21, 22, 23], None);
        replay.resident_tokens = 0;
        let mut config = planning(SchedulerConfig::default());
        config.prefill_chunk_size = NonZeroU32::new(2).unwrap();
        for (start, expected_tokens) in [(0, vec![10, 11]), (2, vec![12, 20]), (4, vec![21, 22])] {
            let rows = schedule_requests(&[&replay], config).unwrap();
            let plan = build_plan(1, std::slice::from_ref(&replay), &rows, None, false).unwrap();
            assert_eq!(plan.context_lengths, vec![start]);
            assert_eq!(plan.prefill_lengths, vec![6]);
            assert_eq!(plan.token_ids, expected_tokens);
            assert_eq!(plan.sampling_mask, vec![false]);
            replay.resident_tokens += 2;
        }
        assert_eq!(replay.phase(), Phase::Decode);
    }

    #[test]
    fn malformed_rows_are_rejected_before_execution_and_progress_commit() {
        for (decode, phase, start, count, sample) in [
            (false, Phase::Prefill, 1, 2, true),
            (false, Phase::Decode, 0, 1, true),
            (false, Phase::Prefill, 0, 4, true),
            (false, Phase::Prefill, 0, 1, true),
            (true, Phase::Decode, 3, 2, true),
            (true, Phase::Decode, 3, 1, false),
        ] {
            let request = request(1, &[1, 2, 3], if decode { &[9] } else { &[] }, None);
            let scheduled = SequenceStep {
                phase,
                tokens: crate::TokenRange {
                    start,
                    count: NonZeroU32::new(count).unwrap(),
                },
                sample,
            };
            assert!(
                build_plan(1, std::slice::from_ref(&request), &[scheduled], None, false).is_err()
            );
            let mut rows = [BatchRow {
                request,
                scheduled,
                terminal: false,
            }];
            assert!(EngineCore::<()>::prepare_scheduled_progress(&mut rows, &[&[9]]).is_err());
        }
    }

    #[test]
    fn history_plan_is_sparse_and_writer_claims_match_active_pages() {
        let layout = history_layout();
        let mut resources = PagedKvResources::new(layout.clone()).unwrap();
        let pages = resources.attach(core_request_id(41), 10).unwrap();
        let mut managed = request(41, &[1, 2, 3, 4, 5, 6], &[], Some(pages));
        managed.resident_tokens = 4;
        let scheduled = [&managed];
        let rows = schedule_requests(&scheduled, planning(SchedulerConfig::default())).unwrap();
        let resource_refs = [RequestResourceRef {
            request_id: core_request_id(41),
            state: managed.cache.as_ref().unwrap(),
        }];
        let mut acquired = resources.acquire(&resource_refs, &rows, 0).unwrap();
        let append_ids_ptr = acquired.groups[0].append_slab_ids.as_ptr();
        let block_ids_ptr = acquired.groups[0].block_slab_ids.as_ptr();
        let plan = build_plan(
            9,
            std::slice::from_ref(&managed),
            &rows,
            Some(&mut acquired.groups),
            false,
        )
        .unwrap();

        assert!(acquired.groups.is_empty());
        assert_eq!(
            plan.cache_groups[0].append_slab_ids.as_ptr(),
            append_ids_ptr
        );
        assert_eq!(plan.cache_groups[0].block_slab_ids.as_ptr(), block_ids_ptr);

        assert_eq!(plan.token_ids, vec![5, 6]);
        assert_eq!(plan.context_lengths, vec![4]);
        assert_eq!(plan.prefill_lengths, vec![6]);
        assert_eq!(plan.cache_groups.len(), 2);
        let full = &plan.cache_groups[0];
        assert_eq!(full.block_indptr, [0, 2]);
        assert_eq!(full.block_slab_ids.len(), 2);
        assert_eq!(full.block_table_start_indices, [0]);
        assert_eq!(full.append_block_offsets, [0, 1]);
        let fine = &plan.cache_groups[1];
        assert_eq!(fine.block_indptr, [0, 3]);
        assert_eq!(fine.block_slab_ids.len(), 3);
        assert_eq!(fine.append_block_offsets, [0, 1]);

        assert_eq!(acquired.lease.len(), 5);
        resources.release(acquired.lease);

        let pages = managed.cache.take().unwrap();
        resources.pool().validate_request(&pages).unwrap();
        resources.retire(pages).unwrap();
        assert_eq!(resources.pool().occupied_block_count(), 0);
        assert_eq!(resources.pool().free_parent_count(), 8);
    }

    #[test]
    fn window_plan_is_chronological_and_reuses_only_an_evicted_block() {
        let layout = window_layout();
        let mut resources = PagedKvResources::new(layout.clone()).unwrap();
        let pages = resources.attach(core_request_id(51), 12).unwrap();
        let physical = pages.groups()[0]
            .pages()
            .iter()
            .map(|page| resources.pool().physical_address(page.handle()).unwrap())
            .collect::<Vec<_>>();
        let mut managed = request(
            51,
            &[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12],
            &[],
            Some(pages),
        );
        managed.resident_tokens = 8;
        let scheduled = [&managed];
        let rows = schedule_requests(&scheduled, planning(SchedulerConfig::default())).unwrap();
        assert_eq!(rows[0].token_start(), 8);
        assert_eq!(rows[0].token_count().get(), 4);

        let resource_refs = [RequestResourceRef {
            request_id: core_request_id(51),
            state: managed.cache.as_ref().unwrap(),
        }];
        let mut acquired = resources.acquire(&resource_refs, &rows, 0).unwrap();
        let plan = build_plan(
            10,
            std::slice::from_ref(&managed),
            &rows,
            Some(&mut acquired.groups),
            false,
        )
        .unwrap();
        let window = &plan.cache_groups[0];
        assert_eq!(window.block_table_start_indices, [1]);
        assert_eq!(window.block_indptr, [0, 2]);
        assert_eq!(window.block_slab_ids, [physical[1].0, physical[0].0]);
        assert_eq!(window.block_slotnums, [physical[1].1, physical[0].1]);
        assert_eq!(
            window.append_slab_ids,
            [physical[0].0, physical[0].0, physical[0].0, physical[0].0]
        );
        assert_eq!(
            window.append_slotnums,
            [physical[0].1, physical[0].1, physical[0].1, physical[0].1]
        );
        assert_eq!(window.append_block_offsets, [0, 1, 2, 3]);

        assert_eq!(acquired.lease.len(), 2);
        resources.release(acquired.lease);

        resources.retire(managed.cache.take().unwrap()).unwrap();
        assert_eq!(resources.pool().occupied_block_count(), 0);
    }

    #[test]
    fn window_prefill_can_cross_logical_block_boundaries() {
        let mut first = request(1, &[1, 2, 3, 4, 5, 6], &[], None);
        first.resident_tokens = 3;
        let second = request(2, &[7, 8, 9, 10, 11, 12], &[], None);
        let scheduled = [&first, &second];
        let rows = schedule_requests(&scheduled, planning(SchedulerConfig::default())).unwrap();
        assert_eq!(rows[0].token_count().get(), 3);
        assert_eq!(rows[1].token_count().get(), 6);
    }

    #[test]
    fn token_budget_and_prefill_chunk_size_still_compose() {
        let first = request(1, &[1, 2, 3, 4], &[], None);
        let second = request(2, &[5, 6, 7, 8], &[], None);
        let scheduled = [&first, &second];
        let config = SchedulerConfig {
            max_batch_tokens: NonZeroU32::new(3),
            prefill_chunk_size: NonZeroU32::new(2).expect("nonzero test chunk"),
            ..SchedulerConfig::default()
        };
        let rows = schedule_requests(&scheduled, planning(config)).unwrap();
        assert_eq!(rows.len(), 2);
        assert_eq!(rows[0].token_count().get(), 2);
        assert_eq!(rows[1].token_count().get(), 1);
        assert!(!rows[0].sample);
        assert!(!rows[1].sample);
    }

    #[test]
    fn parse_max_prefill_rows_env_validates_strictly() {
        assert_eq!(parse_max_prefill_rows_env(None).unwrap(), None);
        assert_eq!(parse_max_prefill_rows_env(Some("")).unwrap(), None);
        assert_eq!(parse_max_prefill_rows_env(Some("0")).unwrap(), None);
        assert_eq!(
            parse_max_prefill_rows_env(Some("1")).unwrap(),
            NonZeroU32::new(1)
        );
        assert_eq!(
            parse_max_prefill_rows_env(Some(" 3 ")).unwrap(),
            NonZeroU32::new(3)
        );
        for bad in ["abc", "-1", "1.5"] {
            let err = parse_max_prefill_rows_env(Some(bad)).unwrap_err();
            assert_eq!(err.kind, ErrorKind::InvalidInput);
        }
    }

    #[test]
    fn prefill_row_cap_applies_without_prefill_budget_while_decoding() {
        let mut engine = EngineCore::<()>::new(
            RunnerConfig::default(),
            8,
            1024,
            SchedulerConfig::default(), // prefill_budget_while_decoding is None
            false,
        )
        .unwrap();
        engine.max_prefill_rows_while_decoding = NonZeroU32::new(1);
        let first = request(1, &[1, 2, 3, 4], &[], None);
        let second = request(2, &[5, 6, 7, 8], &[], None);
        let scheduled = [&first, &second];
        // No decoders present -> unbounded (both rows scheduled).
        engine.set_decoders_present(Some(false));
        assert_eq!(engine.planning_config().prefill_row_cap, None);
        assert_eq!(
            schedule_requests(&scheduled, engine.planning_config())
                .unwrap()
                .len(),
            2
        );
        // Decoders present -> capped to 1 row even though prefill_budget_while_decoding is None.
        engine.set_decoders_present(Some(true));
        assert_eq!(engine.planning_config().prefill_row_cap, NonZeroU32::new(1));
        assert_eq!(engine.planning_config().prefill_token_cap, None);
        assert_eq!(
            schedule_requests(&scheduled, engine.planning_config())
                .unwrap()
                .len(),
            1
        );
    }
}
