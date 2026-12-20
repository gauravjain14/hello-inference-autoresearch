//! Shared request lifecycle for local serving and routed attention-DP drivers.
use crate::http_distributed::{HttpEvents, HttpIngress};
use crate::http_logprobs::Vocabulary;
use crate::http_output::OutputScores;
use crate::http_stop::StopFilter;
use crate::recipe::{self, NativeRecipe, NativeResponseParser, RenderedPrompt, SharedParser};
use crate::recipe_events;
use crate::recipe_types::{Message, RenderOptions, Tool};
use crate::telemetry::{self, Prompt, PromptHasher, RequestDone, Telemetry};
use crate::{CompletionReason, Engine, RequestLease, SamplingParams, TokenEvent};
use pyo3::{
    exceptions::{PyAttributeError, PyRuntimeError, PyValueError},
    prelude::*,
    types::{PyDict, PyTuple},
};
use pythonize::pythonize;
use rayon::{ThreadPool, ThreadPoolBuilder};
use resin_http::{
    ConversationRequest, EVENT_QUEUE_CAPACITY, FinishReason, GeneratedTokenLogprob,
    GenerationEvent, GenerationJob,
};
use resin_recipe::{AttributedEvent, Event as ParsedEvent, FinishReason as ParserFinishReason};
use std::{
    collections::HashMap,
    panic::{AssertUnwindSafe, catch_unwind},
    path::Path,
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, AtomicUsize, Ordering},
        mpsc as std_mpsc,
    },
    thread,
    time::{Duration, Instant},
};
use tokio::sync::mpsc;

const ASYNC_OUTPUT_ENV: &str = "RESIN_HTTP_ASYNC_OUTPUT";
const ASYNC_CLOSE_TIMEOUT: Duration = Duration::from_secs(5);
/// When a single async parser call exceeds this duration, pace subsequent calls
/// proportionally (up to `ASYNC_MAX_PACE`) to coalesce tokens and avoid starving
/// the engine actor of CPU/GIL time. First tokens, completions, and requests
/// with stop sequences are never delayed.
const ASYNC_PACE_THRESHOLD: Duration = Duration::from_millis(1);
const ASYNC_PACE_MULTIPLIER: u32 = 8;
const ASYNC_MAX_PACE: Duration = Duration::from_millis(120);

fn parse_async_output_flag(value: Option<&str>) -> PyResult<bool> {
    match value {
        None | Some("") | Some("0") => Ok(false),
        Some("1") => Ok(true),
        Some(other) => Err(PyValueError::new_err(format!(
            "{ASYNC_OUTPUT_ENV}={other:?} is invalid; expected \"0\" or \"1\""
        ))),
    }
}

pub(crate) fn async_output_enabled() -> PyResult<bool> {
    match std::env::var(ASYNC_OUTPUT_ENV) {
        Ok(value) => parse_async_output_flag(Some(value.as_str())),
        Err(std::env::VarError::NotPresent) => Ok(false),
        Err(std::env::VarError::NotUnicode(_)) => Err(PyValueError::new_err(format!(
            "{ASYNC_OUTPUT_ENV} must be valid UTF-8 (\"0\" or \"1\")"
        ))),
    }
}

fn output_pool(workers: usize) -> Result<Arc<ThreadPool>, String> {
    ThreadPoolBuilder::new()
        .num_threads(workers)
        .thread_name(|worker| format!("resin-output-{worker}"))
        .build()
        .map(Arc::new)
        .map_err(|error| format!("failed to create output pool: {error}"))
}

/// Optional per-request lifecycle log for diagnostic runs (`RESIN_REQUEST_LOG=<path>`): one JSON line when a request
/// is admitted to the engine and one when it finishes, keyed by the engine request id (the sequence id in batch
/// plans). A telemetry writer thread writes it, never the serving thread; it holds no client request ids.
/// Observability only: it never changes scheduling or output.
type RequestLog = telemetry::Queue<serde_json::Value>;

const REQUEST_LOG_QUEUE: usize = 4096;

fn request_log() -> Option<RequestLog> {
    let path = std::env::var("RESIN_REQUEST_LOG")
        .ok()
        .filter(|path| !path.is_empty())?;
    telemetry::append_log(Path::new(&path), REQUEST_LOG_QUEUE)
        .inspect_err(|error| eprintln!("[resin-http] RESIN_REQUEST_LOG={path}: {error}"))
        .ok()
}

fn into_http(event: ParsedEvent) -> GenerationEvent {
    match event {
        ParsedEvent::ReasoningDelta { delta } => GenerationEvent::ReasoningDelta(delta),
        ParsedEvent::TextDelta { delta } => GenerationEvent::TextDelta {
            delta,
            logprobs: Vec::new(),
        },
        ParsedEvent::ToolCallStart { index, id, name } => {
            GenerationEvent::ToolCallStart { index, id, name }
        }
        ParsedEvent::ToolCallArgumentsDelta { index, delta } => {
            GenerationEvent::ToolCallArgumentsDelta { index, delta }
        }
    }
}

enum Parser {
    Native(SharedParser),
    Python {
        object: Py<PyAny>,
        finish: Option<Py<PyAny>>,
    },
}

impl Parser {
    fn new(py: Python<'_>, object: Py<PyAny>) -> PyResult<Self> {
        if let Ok(native) = object.bind(py).cast::<NativeResponseParser>() {
            return Ok(Self::Native(native.borrow().inner.clone()));
        }
        let finish = optional_method(py, &object, "finish")?;
        Ok(Self::Python { object, finish })
    }

    fn token_channel(&self, id: u32) -> Option<&'static str> {
        match self {
            Self::Native(parser) => parser
                .lock()
                .unwrap_or_else(|error| error.into_inner())
                .token_channel(id),
            Self::Python { .. } => None,
        }
    }

    fn feed(&self, ids: &[u32]) -> PyResult<Vec<AttributedEvent>> {
        match self {
            Self::Native(parser) => recipe::feed(parser, ids),
            Self::Python { object, .. } => Python::attach(|py| {
                recipe_events::from_python(&object.bind(py).call_method1("feed", (ids,))?)
            }),
        }
    }

    fn finish(&self, reason: ParserFinishReason) -> PyResult<Vec<AttributedEvent>> {
        match self {
            Self::Native(parser) => recipe::finish(parser, reason),
            Self::Python { finish, .. } => Python::attach(|py| {
                let Some(method) = finish else {
                    return Ok(Vec::new());
                };
                let reason = match reason {
                    ParserFinishReason::Stop => "stop",
                    ParserFinishReason::Length => "length",
                };
                recipe_events::from_python(&method.bind(py).call1((reason,))?)
            }),
        }
    }
}

fn optional_method(py: Python<'_>, object: &Py<PyAny>, name: &str) -> PyResult<Option<Py<PyAny>>> {
    match object.bind(py).getattr(name) {
        Ok(method) if method.is_callable() => Ok(Some(method.unbind())),
        Ok(_) => Err(PyValueError::new_err(format!(
            "parser.{name} must be callable"
        ))),
        Err(error) if error.is_instance_of::<PyAttributeError>(py) => Ok(None),
        Err(error) => Err(error),
    }
}

/// Coalesce protocol-neutral output across steps, without delaying parsing or stops.
#[derive(Default)]
struct StreamOutput {
    events: Vec<GenerationEvent>,
    scores: Vec<GeneratedTokenLogprob>,
    tokens: u32,
    sent_output: bool,
}

impl StreamOutput {
    fn has_output(&self) -> bool {
        self.events.iter().any(|event| match event {
            GenerationEvent::TextDelta { delta, .. }
            | GenerationEvent::ReasoningDelta(delta)
            | GenerationEvent::ToolCallArgumentsDelta { delta, .. } => !delta.is_empty(),
            GenerationEvent::ToolCallStart { .. } => true,
            _ => false,
        })
    }

    fn ready(&self, interval: u32, finished: bool) -> bool {
        finished
            || self.tokens >= interval
            || (!self.sent_output && self.has_output())
            // Bound noncoalescible lanes even with a large configured interval.
            || self.events.len() >= EVENT_QUEUE_CAPACITY / 2
    }

    fn flush(&mut self, mut send: impl FnMut(GenerationEvent) -> bool) -> bool {
        if self.events.is_empty() && self.scores.is_empty() {
            return true;
        }
        let has_output = self.has_output();
        let delivered = self.events.drain(..).all(&mut send)
            && (self.scores.is_empty()
                || send(GenerationEvent::Logprobs(std::mem::take(&mut self.scores))));
        self.sent_output |= has_output && delivered;
        self.tokens = 0;
        delivered
    }
}

struct OutputProcessor {
    request_id: u64,
    http_id: String,
    parser: Parser,
    stops: StopFilter,
    scores: Option<OutputScores>,
    prompt_score_ids: Option<Vec<u32>>,
    started: Instant,
    first_token_at: Option<Instant>,
    input_tokens: usize,
    /// Device prefix hits known at admission; a storage restore lands later.
    cached_tokens: usize,
    latest_cached_tokens: usize,
    shared_prefix_tokens: usize,
    output_tokens: usize,
    last_source: u32,
    stream: StreamOutput,
    // For telemetry: filled in only while recording, except the cheap scalars.
    arrived_at: f64,
    queue_s: f64,
    in_flight: usize,
    max_tokens: Option<usize>,
    prompt: Prompt,
    output_ids: Vec<u32>,
    last_token_at: Option<Instant>,
    deliveries: Vec<(f32, u32)>,
    prompt_logprobs: Option<Vec<Option<f32>>>,
}

impl OutputProcessor {
    /// Note `count` tokens delivered by this step, for the inter-token latency (`telemetry::itl_summary`).
    fn delivered(&mut self, at: Instant, count: usize) {
        if count == 0 {
            return;
        }
        let count = count as u32;
        match self.last_token_at {
            None if count > 1 => self.deliveries.push((0.0, count - 1)),
            None => {}
            Some(last) => {
                let gap_ms = (at - last).as_secs_f64() * 1000.0;
                self.deliveries.push((gap_ms as f32, count));
            }
        }
        self.last_token_at = Some(at);
    }

    fn emit(&mut self, event: AttributedEvent, output: &mut Vec<GenerationEvent>) {
        if let Some(scores) = &mut self.scores {
            for event in scores.push(event) {
                push_event(output, event);
            }
        } else {
            push_event(output, into_http(event.event));
        }
    }

    fn parsed(
        &mut self,
        event: AttributedEvent,
        output: &mut Vec<GenerationEvent>,
    ) -> PyResult<()> {
        validate_spans(&event, self.output_tokens, self.scores.as_ref())?;
        if event
            .spans
            .first()
            .is_some_and(|span| span.token < self.last_source)
        {
            return Err(PyValueError::new_err(
                "response-parser token spans moved backwards",
            ));
        }
        if let Some(last) = event.spans.last() {
            self.last_source = last.token;
        }
        for event in self.stops.push(event) {
            self.emit(event, output);
        }
        Ok(())
    }

    fn flush_stops(&mut self, output: &mut Vec<GenerationEvent>) {
        for event in self.stops.finish() {
            self.emit(event, output);
        }
    }

    /// Parse a batch of generated tokens (or an empty completion) into output events and scores.
    ///
    /// When `batch_feed` is true and there are no client stop sequences or per-token logprobs,
    /// contiguous tokens up to the first terminal token are fed to the parser in a single call.
    fn parse_batch(
        &mut self,
        tokens: &[TokenEvent],
        fallback_finish: bool,
        keep_output: bool,
        vocabulary: &Vocabulary,
        batch_feed: bool,
    ) -> PyResult<(
        Vec<GenerationEvent>,
        Vec<GeneratedTokenLogprob>,
        Option<CompletionReason>,
    )> {
        let mut output = std::mem::take(&mut self.stream.events);
        let mut scores = std::mem::take(&mut self.stream.scores);
        let mut finished = None;

        if !tokens.is_empty() {
            let end = tokens
                .iter()
                .position(|token| token.finish_reason.is_some())
                .map_or(tokens.len(), |index| index + 1);
            let slice = &tokens[..end];
            let can_batch = batch_feed
                && self.stops.is_empty()
                && slice.iter().all(|token| token.logprobs.is_none());
            if can_batch {
                self.output_tokens += slice.len();
                if keep_output {
                    self.output_ids
                        .extend(slice.iter().map(|token| token.token_id));
                }
                self.stream.tokens = self
                    .stream
                    .tokens
                    .saturating_add(u32::try_from(slice.len()).unwrap_or(u32::MAX));
                let ids: Vec<u32> = slice.iter().map(|token| token.token_id).collect();
                for event in self.parser.feed(&ids)? {
                    self.parsed(event, &mut output)?;
                }
                if let Some(reason) = slice.last().and_then(|token| token.finish_reason) {
                    finished = Some(reason);
                    for event in self.parser.finish(match reason {
                        CompletionReason::Stop => ParserFinishReason::Stop,
                        CompletionReason::Length => ParserFinishReason::Length,
                    })? {
                        self.parsed(event, &mut output)?;
                    }
                    self.flush_stops(&mut output);
                    if self.stops.stopped() {
                        finished = Some(CompletionReason::Stop);
                    }
                }
            } else {
                for token in slice {
                    self.output_tokens += 1;
                    if keep_output {
                        self.output_ids.push(token.token_id);
                    }
                    self.stream.tokens = self.stream.tokens.saturating_add(1);
                    let channel = if token.logprobs.is_none() {
                        None
                    } else {
                        self.parser.token_channel(token.token_id)
                    };
                    if let Some(logprobs) = &token.logprobs {
                        let score = vocabulary.generated(
                            token.token_id,
                            token.index,
                            channel,
                            logprobs,
                        );
                        if score.token.bytes.is_some()
                            && !matches!(channel, Some("control" | "reasoning" | "tool"))
                            && let Some(output_scores) = &mut self.scores
                        {
                            output_scores.insert(score.clone());
                        }
                        scores.push(score);
                    }
                    let events = self.parser.feed(&[token.token_id])?;
                    for event in events {
                        self.parsed(event, &mut output)?;
                        if self.stops.stopped() {
                            break;
                        }
                    }
                    if self.stops.stopped() {
                        finished = Some(CompletionReason::Stop);
                        break;
                    }
                    if let Some(reason) = token.finish_reason {
                        finished = Some(reason);
                        for event in self.parser.finish(match reason {
                            CompletionReason::Stop => ParserFinishReason::Stop,
                            CompletionReason::Length => ParserFinishReason::Length,
                        })? {
                            self.parsed(event, &mut output)?;
                        }
                        self.flush_stops(&mut output);
                        if self.stops.stopped() {
                            finished = Some(CompletionReason::Stop);
                        }
                        break;
                    }
                }
            }
        }

        if finished.is_none() && fallback_finish {
            finished = Some(CompletionReason::Length);
            for event in self.parser.finish(ParserFinishReason::Length)? {
                self.parsed(event, &mut output)?;
            }
            self.flush_stops(&mut output);
            if self.stops.stopped() {
                finished = Some(CompletionReason::Stop);
            }
        }

        if finished.is_some()
            && let Some(output_scores) = &mut self.scores
        {
            for event in output_scores.finish() {
                push_event(&mut output, event);
            }
        }

        Ok((output, scores, finished))
    }

    fn emit_finished(
        &self,
        reason: CompletionReason,
        cached_tokens: usize,
        vocabulary: &Vocabulary,
        metrics: Option<&resin_http::MetricsEndpoint>,
        build_request_log: bool,
        mut send: impl FnMut(GenerationEvent) -> bool,
    ) -> (&'static str, Option<serde_json::Value>) {
        if let Some(sequence) = self.stops.matched() {
            send(GenerationEvent::StopSequence(sequence.to_owned()));
        }
        if let Some(prompt_ids) = &self.prompt_score_ids {
            let scores = self
                .prompt_logprobs
                .as_deref()
                .unwrap_or(&[])
                .iter()
                .zip(prompt_ids)
                .map(|(&score, &id)| score.map(|logprob| vocabulary.token(id, logprob)))
                .collect();
            send(GenerationEvent::PromptLogprobs(scores));
        }
        let (reason, label) = match reason {
            CompletionReason::Stop => (FinishReason::Stop, "stop"),
            CompletionReason::Length => (FinishReason::Length, "length"),
        };
        if let Some(metrics) = metrics {
            metrics.observe_completed(self.started.elapsed().as_secs_f64());
        }
        let log_entry = build_request_log.then(|| {
            serde_json::json!({
                "event": "finish", "t": telemetry::unix_now(), "pid": std::process::id(),
                "request_id": self.request_id,
                "reason": format!("{reason:?}"), "input_tokens": self.input_tokens,
                "cached_tokens": cached_tokens, "output_tokens": self.output_tokens,
                "elapsed_ms": self.started.elapsed().as_secs_f64() * 1000.0,
                "ttft_ms": self.first_token_at.map(|first| {
                    first.duration_since(self.started).as_secs_f64() * 1000.0
                }),
            })
        });
        send(GenerationEvent::Finished {
            reason,
            input_tokens: self.input_tokens,
            cached_tokens,
            output_tokens: self.output_tokens,
            elapsed_ms: self.started.elapsed().as_secs_f64() * 1000.0,
            generation_elapsed_ms: self
                .first_token_at
                .map_or(0.0, |started| started.elapsed().as_secs_f64() * 1000.0),
            time_to_first_token_ms: self.first_token_at.map_or(0.0, |first| {
                first.duration_since(self.started).as_secs_f64() * 1000.0
            }),
        });
        (label, log_entry)
    }

    fn into_request_done(self, reason: &'static str) -> RequestDone {
        RequestDone {
            id: self.http_id,
            arrived_at: self.arrived_at,
            prompt_tokens: self.input_tokens,
            prompt: self.prompt,
            cached_tokens: self.cached_tokens,
            shared_prefix_tokens: self.shared_prefix_tokens,
            output: self.output_ids,
            output_tokens: self.output_tokens,
            max_tokens: self.max_tokens,
            finish_reason: reason,
            queue_s: self.queue_s,
            ttft_s: self
                .first_token_at
                .map(|first| first.duration_since(self.started).as_secs_f64()),
            e2e_s: self.started.elapsed().as_secs_f64(),
            deliveries: self.deliveries,
            in_flight_at_arrival: self.in_flight,
        }
    }
}

enum OutputSink {
    Direct(mpsc::Sender<GenerationEvent>),
    Buffered(std_mpsc::Sender<(String, GenerationEvent)>),
}

impl OutputSink {
    fn send(&self, http_id: &str, event: GenerationEvent) -> bool {
        match self {
            Self::Direct(sender) => sender.try_send(event).is_ok(),
            Self::Buffered(sender) => sender.send((http_id.to_owned(), event)).is_ok(),
        }
    }
}

struct EngineCompletion {
    failure: Option<String>,
    cached_tokens: usize,
    prompt_logprobs: Option<Vec<Option<f32>>>,
}

#[derive(Default)]
struct OutputInbox {
    tokens: Vec<TokenEvent>,
    cached_tokens: Option<usize>,
    prompt_logprobs: Option<Vec<Option<f32>>>,
    completion: Option<EngineCompletion>,
    next_feed_at: Option<Instant>,
    canceled: bool,
    scheduled: bool,
}

struct InFlightGuard(Arc<AtomicUsize>);

impl InFlightGuard {
    fn new(counter: &Arc<AtomicUsize>) -> Self {
        counter.fetch_add(1, Ordering::AcqRel);
        Self(counter.clone())
    }
}

impl Drop for InFlightGuard {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::AcqRel);
    }
}

struct OutputWorkerContext {
    sink: OutputSink,
    vocabulary: Arc<Vocabulary>,
    stream_interval: u32,
    emit_first_token: bool,
    metrics: Option<resin_http::MetricsEndpoint>,
    has_request_log: bool,
    has_telemetry: bool,
    keep_output: bool,
    done_tx: std_mpsc::Sender<WorkerDone>,
    _in_flight: InFlightGuard,
}

struct WorkerDone {
    request_id: u64,
    cancel_engine: bool,
    emitted_terminal: bool,
    telemetry: Option<RequestDone>,
    request_log: Option<serde_json::Value>,
}

struct AsyncOutputSlot {
    inbox: Mutex<OutputInbox>,
    /// Held exclusively by output worker tasks while `inbox.scheduled` is true;
    /// the engine actor thread never locks `state`.
    state: Mutex<Option<(OutputProcessor, OutputWorkerContext)>>,
}

struct DrainingSlot {
    http_id: String,
    sender_is_none: bool,
    release_on_done: bool,
    slot: Arc<AsyncOutputSlot>,
}

enum RequestPipeline {
    Sync(Box<OutputProcessor>),
    Async(Arc<AsyncOutputSlot>),
}

struct ActiveRequest {
    http_id: String,
    lease: Py<RequestLease>,
    sender: Option<mpsc::Sender<GenerationEvent>>,
    wants_prompt_logprobs: bool,
    post_prefill_synced: bool,
    prompt_logprobs_sent: bool,
    pipeline: RequestPipeline,
}

#[derive(Default)]
struct StepGroup {
    tokens: Vec<TokenEvent>,
    failure: Option<String>,
    lease_done: bool,
    cached_tokens: Option<usize>,
    prompt_logprobs: Option<Vec<Option<f32>>>,
}

fn drain_output_slot(slot: Arc<AsyncOutputSlot>) {
    let outcome = catch_unwind(AssertUnwindSafe(|| {
        drain_output_slot_inner(&slot);
    }));
    if outcome.is_err() {
        let mut guard = slot.state.lock().unwrap_or_else(|error| error.into_inner());
        let already_canceled = {
            let mut inbox = slot.inbox.lock().unwrap_or_else(|error| error.into_inner());
            let was_canceled = inbox.canceled;
            inbox.canceled = true;
            inbox.tokens.clear();
            inbox.completion = None;
            inbox.next_feed_at = None;
            inbox.scheduled = false;
            if !was_canceled
                && let Some((processor, ctx)) = guard.as_ref()
            {
                let _ = ctx.sink.send(
                    &processor.http_id,
                    GenerationEvent::Error {
                        message: "response output processing panicked".to_owned(),
                    },
                );
            }
            was_canceled
        };
        if let Some((processor, ctx)) = guard.take() {
            let request_id = processor.request_id;
            let label = if already_canceled { "abort" } else { "error" };
            let telemetry = ctx.has_telemetry.then(|| processor.into_request_done(label));
            let _ = ctx.done_tx.send(WorkerDone {
                request_id,
                cancel_engine: !already_canceled,
                emitted_terminal: !already_canceled,
                telemetry,
                request_log: None,
            });
            drop(ctx);
        }
    }
}

fn drain_output_slot_inner(slot: &AsyncOutputSlot) {
    enum BatchAction {
        Continue,
        Yield,
        Done {
            label: &'static str,
            cancel_engine: bool,
            emitted_terminal: bool,
            request_log: Option<serde_json::Value>,
        },
    }

    let mut guard = slot.state.lock().unwrap_or_else(|error| error.into_inner());
    loop {
        if guard.is_none() {
            let mut inbox = slot.inbox.lock().unwrap_or_else(|error| error.into_inner());
            inbox.tokens.clear();
            inbox.completion = None;
            inbox.next_feed_at = None;
            inbox.scheduled = false;
            return;
        }
        let (tokens, cached_tokens, prompt_logprobs, completion, canceled) = {
            let mut inbox = slot.inbox.lock().unwrap_or_else(|error| error.into_inner());
            if inbox.canceled {
                inbox.tokens.clear();
                inbox.completion = None;
                inbox.next_feed_at = None;
                inbox.scheduled = false;
                (Vec::new(), None, None, None, true)
            } else if inbox.tokens.is_empty() && inbox.completion.is_none() {
                inbox.scheduled = false;
                return;
            } else {
                inbox.next_feed_at = None;
                (
                    std::mem::take(&mut inbox.tokens),
                    inbox.cached_tokens.take(),
                    inbox.prompt_logprobs.take(),
                    inbox.completion.take(),
                    false,
                )
            }
        };

        if canceled {
            if let Some((processor, ctx)) = guard.take() {
                let request_id = processor.request_id;
                let telemetry = ctx
                    .has_telemetry
                    .then(|| processor.into_request_done("abort"));
                let _ = ctx.done_tx.send(WorkerDone {
                    request_id,
                    cancel_engine: false,
                    emitted_terminal: false,
                    telemetry,
                    request_log: None,
                });
                drop(ctx);
            }
            return;
        }

        let (processor, ctx) = guard.as_mut().expect("active output processor");
        if let Some(cached) = cached_tokens {
            processor.latest_cached_tokens = cached;
        }
        if let Some(scores) = prompt_logprobs {
            processor.prompt_logprobs = Some(scores);
        }

        if let Some(EngineCompletion {
            failure: Some(message),
            ..
        }) = &completion
        {
            let already_canceled = {
                let mut inbox = slot.inbox.lock().unwrap_or_else(|error| error.into_inner());
                let was_canceled = inbox.canceled;
                inbox.canceled = true;
                inbox.tokens.clear();
                inbox.completion = None;
                inbox.next_feed_at = None;
                inbox.scheduled = false;
                if !was_canceled {
                    let _ = ctx.sink.send(
                        &processor.http_id,
                        GenerationEvent::Error {
                            message: message.clone(),
                        },
                    );
                }
                was_canceled
            };
            let (processor, ctx) = guard.take().expect("active output processor");
            let request_id = processor.request_id;
            let label = if already_canceled { "abort" } else { "error" };
            let telemetry = ctx.has_telemetry.then(|| processor.into_request_done(label));
            let _ = ctx.done_tx.send(WorkerDone {
                request_id,
                cancel_engine: false,
                emitted_terminal: !already_canceled,
                telemetry,
                request_log: None,
            });
            drop(ctx);
            return;
        }

        if let Some(done) = &completion {
            processor.latest_cached_tokens = done.cached_tokens;
            if let Some(scores) = &done.prompt_logprobs {
                processor.prompt_logprobs = Some(scores.clone());
            }
        }

        let output_before = processor.output_tokens;
        let first_token_at = (!tokens.is_empty() && processor.first_token_at.is_none()).then(Instant::now);
        let parse_started = Instant::now();
        let parsed = processor
            .parse_batch(
                &tokens,
                completion.is_some(),
                ctx.keep_output,
                &ctx.vocabulary,
                true,
            )
            .map_err(|error| format_python_error("response parser failed", error));
        let parse_elapsed = parse_started.elapsed();
        let delivered_tokens = processor.output_tokens - output_before;

        // Re-check `inbox.canceled` under lock after `parse_batch` (and keep the lock
        // across pure-Rust event/finish emission so cancellation cannot race with it).
        let action = {
            let mut inbox = slot.inbox.lock().unwrap_or_else(|error| error.into_inner());
            if inbox.canceled {
                inbox.tokens.clear();
                inbox.completion = None;
                inbox.next_feed_at = None;
                inbox.scheduled = false;
                BatchAction::Done {
                    label: "abort",
                    cancel_engine: false,
                    emitted_terminal: false,
                    request_log: None,
                }
            } else {
                if let Some(at) = first_token_at {
                    processor.first_token_at = Some(at);
                    if let Some(metrics) = &ctx.metrics {
                        metrics.observe_first_token(at.duration_since(processor.started).as_secs_f64());
                    }
                }
                if ctx.has_telemetry {
                    processor.delivered(Instant::now(), delivered_tokens);
                }
                let http_id = processor.http_id.clone();
                let mut send = |event| ctx.sink.send(&http_id, event);
                if first_token_at.is_some() && ctx.emit_first_token {
                    send(GenerationEvent::FirstToken);
                }
                let mut parse_failed = false;
                let mut emitted_error = false;
                let mut finished = None;
                let delivered = match parsed {
                    Ok((events, scores, reason)) => {
                        finished = reason;
                        processor.stream.events = events;
                        processor.stream.scores = scores;
                        !processor
                            .stream
                            .ready(ctx.stream_interval, finished.is_some())
                            || processor.stream.flush(&mut send)
                    }
                    Err(message) => {
                        emitted_error = send(GenerationEvent::Error { message });
                        parse_failed = true;
                        false
                    }
                };
                if !delivered {
                    inbox.canceled = true;
                    inbox.tokens.clear();
                    inbox.completion = None;
                    inbox.next_feed_at = None;
                    inbox.scheduled = false;
                    BatchAction::Done {
                        label: if parse_failed { "error" } else { "abort" },
                        cancel_engine: completion.is_none(),
                        emitted_terminal: emitted_error,
                        request_log: None,
                    }
                } else if let Some(reason) = finished {
                    let (label, log_entry) = processor.emit_finished(
                        reason,
                        processor.latest_cached_tokens,
                        &ctx.vocabulary,
                        ctx.metrics.as_ref(),
                        ctx.has_request_log,
                        &mut send,
                    );
                    inbox.canceled = true;
                    inbox.tokens.clear();
                    inbox.completion = None;
                    inbox.next_feed_at = None;
                    inbox.scheduled = false;
                    BatchAction::Done {
                        label,
                        cancel_engine: completion.is_none(),
                        emitted_terminal: true,
                        request_log: log_entry,
                    }
                } else if parse_elapsed >= ASYNC_PACE_THRESHOLD
                    && processor.stops.is_empty()
                    && inbox.completion.is_none()
                {
                    let cooldown = parse_elapsed
                        .saturating_mul(ASYNC_PACE_MULTIPLIER)
                        .min(ASYNC_MAX_PACE);
                    inbox.next_feed_at = Some(Instant::now() + cooldown);
                    inbox.scheduled = false;
                    BatchAction::Yield
                } else {
                    BatchAction::Continue
                }
            }
        };
        match action {
            BatchAction::Continue => {}
            BatchAction::Yield => return,
            BatchAction::Done {
                label,
                cancel_engine,
                emitted_terminal,
                request_log,
            } => {
                let (processor, ctx) = guard.take().expect("active output processor");
                let request_id = processor.request_id;
                let telemetry = ctx.has_telemetry.then(|| processor.into_request_done(label));
                let _ = ctx.done_tx.send(WorkerDone {
                    request_id,
                    cancel_engine,
                    emitted_terminal,
                    telemetry,
                    request_log,
                });
                drop(ctx);
                return;
            }
        }
    }
}

type PacketEvents = HashMap<String, Vec<GenerationEvent>>;

fn send_event(
    sender: Option<&mpsc::Sender<GenerationEvent>>,
    packet: &mut PacketEvents,
    id: &str,
    event: GenerationEvent,
) -> bool {
    if let Some(sender) = sender {
        return sender.try_send(event).is_ok();
    }
    let Some(events) = packet.get_mut(id) else {
        packet.insert(id.to_owned(), vec![event]);
        return true;
    };
    if events.len() < EVENT_QUEUE_CAPACITY {
        events.push(event);
        return true;
    }
    if events.len() == EVENT_QUEUE_CAPACITY {
        events.push(GenerationEvent::Error {
            message: "the inference stream ended before completion".to_owned(),
        });
    }
    false
}

struct PendingRender {
    request: ConversationRequest,
    sender: Option<mpsc::Sender<GenerationEvent>>,
    enqueued_at: Instant,
    /// Requests the session held when this one arrived, and (while recording) its prompt's hashes.
    in_flight: usize,
    prompt: Option<Prompt>,
}

impl PendingRender {
    fn new(
        request: ConversationRequest,
        sender: Option<mpsc::Sender<GenerationEvent>>,
        enqueued_at: Instant,
    ) -> Self {
        Self {
            request,
            sender,
            enqueued_at,
            in_flight: 0,
            prompt: None,
        }
    }
}

/// Hash a rendered prompt for telemetry on the render worker, so the serving thread never does.
fn observe_prompt(hasher: &PromptHasher, rendered: &RenderedJob) -> Option<Prompt> {
    match rendered.as_ref().ok()? {
        Rendered::Ready((token_ids, _, _)) => Some(hasher.prompt(token_ids)),
        Rendered::CustomPrompt(prompt) => Python::attach(|py| {
            let prompt = prompt.bind(py).cast::<RenderedPrompt>().ok()?;
            Some(hasher.prompt(&prompt.borrow().token_ids))
        }),
    }
}

/// Hand a request that has left the session to telemetry; its writer thread derives and writes the record.
fn record_finished(telemetry: Option<&Telemetry>, request: OutputProcessor, reason: &'static str) {
    let Some(telemetry) = telemetry else {
        return;
    };
    telemetry.finished(request.into_request_done(reason));
}

pub(crate) fn render_worker_count(requested: Option<u32>) -> usize {
    requested.map_or_else(
        || {
            thread::available_parallelism()
                .map_or(1, usize::from)
                .min(16)
        },
        |value| value as usize,
    )
}

pub(crate) fn render_pool(workers: usize) -> Result<Arc<ThreadPool>, String> {
    ThreadPoolBuilder::new()
        .num_threads(workers)
        .thread_name(|worker| format!("resin-render-{worker}"))
        .build()
        .map(Arc::new)
        .map_err(|error| format!("failed to create render pool: {error}"))
}

pub(crate) struct Session {
    engine: Py<Engine>,
    recipe: Py<PyAny>,
    stop_token_ids: Vec<u32>,
    vocabulary: Arc<Vocabulary>,
    active: HashMap<u64, ActiveRequest>,
    draining: HashMap<u64, DrainingSlot>,
    renders: Arc<ThreadPool>,
    outputs: Option<Arc<ThreadPool>>,
    async_output: bool,
    async_done_tx: std_mpsc::Sender<WorkerDone>,
    async_done_rx: std_mpsc::Receiver<WorkerDone>,
    async_events_tx: std_mpsc::Sender<(String, GenerationEvent)>,
    async_events_rx: std_mpsc::Receiver<(String, GenerationEvent)>,
    async_in_flight: Arc<AtomicUsize>,
    rendering: HashMap<String, Arc<AtomicBool>>,
    completed: std_mpsc::Sender<(PendingRender, RenderedJob)>,
    ready: std_mpsc::Receiver<(PendingRender, RenderedJob)>,
    packet: PacketEvents,
    released: Vec<String>,
    stream_interval: u32,
    pub(crate) metrics: Option<resin_http::MetricsEndpoint>,
    emit_first_token: bool,
    request_log: Option<RequestLog>,
    pub(crate) telemetry: Option<Telemetry>,
}
impl Session {
    pub fn new(
        py: Python<'_>,
        engine: Py<Engine>,
        recipe: Py<PyAny>,
        stream_interval: u32,
        renders: Arc<ThreadPool>,
        async_output: bool,
    ) -> PyResult<Self> {
        if stream_interval == 0 {
            return Err(PyValueError::new_err(
                "stream_interval must be a positive integer",
            ));
        }
        let state = engine.bind(py).borrow();
        if state.closed() || state.poisoned() {
            return Err(PyRuntimeError::new_err(
                "the inference engine is closed or poisoned",
            ));
        }
        drop(state);
        let outputs = if async_output {
            Some(
                output_pool(renders.current_num_threads().max(1))
                    .map_err(PyRuntimeError::new_err)?,
            )
        } else {
            None
        };
        let vocabulary = Arc::new(Vocabulary::from_recipe(py, &recipe)?);
        let stop_token_ids = if let Ok(native) = recipe.bind(py).cast::<NativeRecipe>() {
            native.borrow().resolved_stop_token_ids()?.to_vec()
        } else {
            recipe.bind(py).getattr("stop_token_ids")?.extract()?
        };
        let (completed, ready) = std_mpsc::channel();
        let (async_done_tx, async_done_rx) = std_mpsc::channel();
        let (async_events_tx, async_events_rx) = std_mpsc::channel();
        Ok(Self {
            engine,
            recipe,
            stop_token_ids,
            vocabulary,
            active: HashMap::new(),
            draining: HashMap::new(),
            renders,
            outputs,
            async_output,
            async_done_tx,
            async_done_rx,
            async_events_tx,
            async_events_rx,
            async_in_flight: Arc::new(AtomicUsize::new(0)),
            rendering: HashMap::new(),
            completed,
            ready,
            packet: HashMap::new(),
            released: Vec::new(),
            stream_interval,
            metrics: None,
            emit_first_token: false,
            request_log: request_log(),
            telemetry: None,
        })
    }
    pub fn async_output(&self) -> bool {
        self.async_output
    }
    pub fn active_count(&self) -> usize {
        self.active.len()
    }
    pub fn admitted_count(&self) -> usize {
        self.active.len() + self.rendering.len()
    }

    pub fn schedule(&mut self, job: GenerationJob) -> PyResult<()> {
        self.enqueue(PendingRender::new(
            job.request,
            Some(job.events),
            job.enqueued_at,
        ))
    }

    fn enqueue(&mut self, mut job: PendingRender) -> PyResult<()> {
        let id = &job.request.id;
        if self.rendering.contains_key(id)
            || (job.sender.is_none()
                && (self.active.values().any(|active| &active.http_id == id)
                    || self.draining.values().any(|slot| &slot.http_id == id)
                    || self.released.iter().any(|released| released == id)))
        {
            return Err(PyValueError::new_err("duplicate HTTP request id"));
        }
        job.in_flight = self.admitted_count();
        let canceled = Arc::new(AtomicBool::new(false));
        self.rendering.insert(id.clone(), canceled.clone());
        let recipe = Python::attach(|py| self.recipe.clone_ref(py));
        let completed = self.completed.clone();
        let hasher = self.telemetry.as_ref().map(Telemetry::prompt_hasher);
        self.renders.spawn_fifo(move || {
            let rendered = catch_unwind(AssertUnwindSafe(|| {
                if canceled.load(Ordering::Acquire)
                    || job.sender.as_ref().is_some_and(mpsc::Sender::is_closed)
                {
                    return Err(PyRuntimeError::new_err("prompt rendering was cancelled"));
                }
                render_job(&recipe, &job.request, job.sender.is_none())
            }))
            .unwrap_or_else(|_| Err(PyRuntimeError::new_err("prompt rendering panicked")));
            if let Some(hasher) = hasher {
                job.prompt = observe_prompt(&hasher, &rendered);
            }
            let _ = completed.send((job, rendered));
        });
        Ok(())
    }

    pub fn admit_ready(&mut self, limit: usize) -> usize {
        let mut ready = 0;
        while ready < limit
            && let Ok((job, rendered)) = self.ready.try_recv()
        {
            let Some(canceled) = self.rendering.remove(&job.request.id) else {
                continue;
            };
            if canceled.load(Ordering::Acquire) {
                self.released.push(job.request.id);
            } else {
                self.admit_rendered(job, rendered);
            }
            ready += 1;
        }
        ready
    }

    fn admit_rendered(&mut self, job: PendingRender, rendered: RenderedJob) {
        if let Some(metrics) = &self.metrics {
            metrics.observe_queue_time(job.enqueued_at.elapsed().as_secs_f64());
        }
        if job.sender.as_ref().is_some_and(mpsc::Sender::is_closed) {
            return;
        }
        let PendingRender {
            request,
            sender,
            enqueued_at,
            in_flight,
            prompt: observed,
        } = job;
        let mut thread_affine = false;
        let result = Python::attach(|py| {
            let (token_ids, media, parser) = match rendered? {
                Rendered::Ready(parts) => parts,
                Rendered::CustomPrompt(prompt) => {
                    // Routed custom Python parsers are thread-affine and must stay on the replica driver thread.
                    thread_affine = true;
                    prepare_custom_parser(py, self.recipe.bind(py), prompt.bind(py))?
                }
            };
            if token_ids.is_empty() {
                return Err(PyValueError::new_err(
                    "recipe.render returned an empty token_ids sequence",
                ));
            }
            let parser = Parser::new(py, parser)?;
            let scores = request.logprobs.then(OutputScores::default);
            let extra = pythonize(py, &request.extra)?.unbind();
            let stops = StopFilter::new(request.stop.clone())?;
            let prompt_score_ids = request.prompt_logprobs.then(|| token_ids.clone());
            let wants_prompt_logprobs = prompt_score_ids.is_some();
            let sampling_params = Py::new(
                py,
                SamplingParams::new(
                    request
                        .max_output_tokens
                        .map(u32::try_from)
                        .transpose()
                        .map_err(|_| {
                            PyValueError::new_err("max_output_tokens must fit in a uint32")
                        })?,
                    self.stop_token_ids.to_vec(),
                    request.temperature,
                    request.top_p,
                    request.top_k,
                    request.seed,
                    request.logprobs,
                    request.top_logprobs,
                    request.prompt_logprobs,
                    0,
                    Some(extra),
                )?,
            )?;
            let input_tokens = token_ids.len();
            let lease = self.engine.bind(py).borrow_mut().submit(
                py,
                token_ids,
                request.priority.unwrap_or_default(),
                None,
                Some(sampling_params),
                media,
                None,
                request.cache_salt.clone(),
            )?;
            let lease_ref = lease.bind(py).borrow();
            let request_id = lease_ref.request_id();
            let cached_tokens = lease_ref.cached_tokens() as usize;
            let shared_prefix_tokens = lease_ref.shared_prefix_tokens() as usize;
            drop(lease_ref);
            let processor = OutputProcessor {
                request_id,
                http_id: request.id.clone(),
                parser,
                stops,
                scores,
                prompt_score_ids,
                started: enqueued_at,
                first_token_at: None,
                input_tokens,
                cached_tokens,
                latest_cached_tokens: cached_tokens,
                shared_prefix_tokens,
                output_tokens: 0,
                last_source: 0,
                stream: StreamOutput::default(),
                arrived_at: telemetry::unix_now() - enqueued_at.elapsed().as_secs_f64(),
                queue_s: enqueued_at.elapsed().as_secs_f64(),
                in_flight,
                max_tokens: request.max_output_tokens,
                prompt: observed.unwrap_or_default(),
                output_ids: Vec::new(),
                last_token_at: None,
                deliveries: Vec::new(),
                prompt_logprobs: None,
            };
            Ok::<_, PyErr>((request_id, lease, wants_prompt_logprobs, processor))
        });
        let event = match result {
            Ok((id, lease, wants_prompt_logprobs, processor)) => {
                let input_tokens = processor.input_tokens;
                if let Some(log) = &self.request_log {
                    log.push(serde_json::json!({
                        "event": "admit", "t": telemetry::unix_now(), "pid": std::process::id(), "request_id": id,
                        "routed_dp_rank": request.routed_dp_rank, "input_tokens": input_tokens,
                        "cached_tokens": processor.cached_tokens,
                        "shared_prefix_tokens": processor.shared_prefix_tokens,
                        "queue_ms": enqueued_at.elapsed().as_secs_f64() * 1000.0,
                    }));
                }
                let pipeline = if self.async_output && !thread_affine {
                    let sink = match sender.clone() {
                        Some(tx) => OutputSink::Direct(tx),
                        None => OutputSink::Buffered(self.async_events_tx.clone()),
                    };
                    let ctx = OutputWorkerContext {
                        sink,
                        vocabulary: self.vocabulary.clone(),
                        stream_interval: self.stream_interval,
                        emit_first_token: self.emit_first_token,
                        metrics: self.metrics.clone(),
                        has_request_log: self.request_log.is_some(),
                        has_telemetry: self.telemetry.is_some(),
                        keep_output: self
                            .telemetry
                            .as_ref()
                            .is_some_and(Telemetry::keeps_output),
                        done_tx: self.async_done_tx.clone(),
                        _in_flight: InFlightGuard::new(&self.async_in_flight),
                    };
                    RequestPipeline::Async(Arc::new(AsyncOutputSlot {
                        inbox: Mutex::new(OutputInbox::default()),
                        state: Mutex::new(Some((processor, ctx))),
                    }))
                } else {
                    RequestPipeline::Sync(Box::new(processor))
                };
                self.active.insert(
                    id,
                    ActiveRequest {
                        http_id: request.id.clone(),
                        lease,
                        sender: sender.clone(),
                        wants_prompt_logprobs,
                        post_prefill_synced: false,
                        prompt_logprobs_sent: false,
                        pipeline,
                    },
                );
                GenerationEvent::Started { input_tokens }
            }
            Err(error) => GenerationEvent::Error {
                message: format_python_error("request admission failed", error),
            },
        };
        send_event(sender.as_ref(), &mut self.packet, &request.id, event);
    }

    fn drain_worker_completions(&mut self) -> Result<(), String> {
        let mut first_error = None;
        while let Ok(done) = self.async_done_rx.try_recv() {
            if let Some(draining) = self.draining.remove(&done.request_id)
                && draining.release_on_done
                && !done.emitted_terminal
            {
                self.released.push(draining.http_id);
            }
            if done.cancel_engine
                && let Some(request) = self.active.remove(&done.request_id)
            {
                if let Err(error) = Python::attach(|py| {
                    self.engine
                        .bind(py)
                        .borrow_mut()
                        .cancel(py, request.lease.bind(py).borrow())
                }) && first_error.is_none()
                {
                    first_error = Some(format_python_error("request cancellation failed", error));
                }
            }
            if let Some(entry) = done.request_log
                && let Some(log) = &self.request_log
            {
                log.push(entry);
            }
            if let Some(record) = done.telemetry
                && let Some(telemetry) = &self.telemetry
            {
                telemetry.finished(record);
            }
        }
        match first_error {
            Some(error) => Err(error),
            None => Ok(()),
        }
    }

    fn cancel_async_slot(&self, slot: &Arc<AsyncOutputSlot>) {
        let should_spawn = {
            let mut inbox = slot.inbox.lock().unwrap_or_else(|error| error.into_inner());
            inbox.canceled = true;
            inbox.tokens.clear();
            inbox.completion = None;
            inbox.next_feed_at = None;
            if inbox.scheduled {
                false
            } else {
                inbox.scheduled = true;
                true
            }
        };
        if should_spawn
            && let Some(outputs) = &self.outputs
        {
            let slot = slot.clone();
            outputs.spawn_fifo(move || drain_output_slot(slot));
        }
    }

    fn wake_paced_slots(&self) {
        let Some(outputs) = &self.outputs else {
            return;
        };
        let now = Instant::now();
        for request in self.active.values() {
            let RequestPipeline::Async(slot) = &request.pipeline else {
                continue;
            };
            let should_spawn = {
                let mut inbox = slot.inbox.lock().unwrap_or_else(|error| error.into_inner());
                if inbox.canceled
                    || inbox.scheduled
                    || (inbox.tokens.is_empty() && inbox.completion.is_none())
                {
                    false
                } else if inbox.completion.is_some()
                    || inbox.next_feed_at.is_none_or(|ready_at| now >= ready_at)
                {
                    inbox.next_feed_at = None;
                    inbox.scheduled = true;
                    true
                } else {
                    false
                }
            };
            if should_spawn {
                let slot = slot.clone();
                outputs.spawn_fifo(move || drain_output_slot(slot));
            }
        }
    }

    pub fn cancel_disconnected(&mut self) -> Result<(), String> {
        self.drain_worker_completions()?;
        self.wake_paced_slots();
        self.cancel_matching(|request| request.sender.as_ref().is_some_and(mpsc::Sender::is_closed))
            .map_err(|error| format_python_error("request cancellation failed", error))
    }

    pub fn process(&mut self, token_events: Vec<TokenEvent>) -> Result<(), String> {
        self.drain_worker_completions()?;
        let mut grouped = HashMap::<u64, StepGroup>::new();
        for event in token_events {
            grouped.entry(event.request_id).or_default().tokens.push(event);
        }
        Python::attach(|py| {
            for (&id, request) in self.active.iter() {
                let lease = request.lease.bind(py).borrow();
                if lease.done() {
                    let entry = grouped.entry(id).or_default();
                    entry.lease_done = true;
                    entry.failure = lease.inner.failure().map(|error| error.to_string());
                }
            }
            if self.async_output {
                for (&id, group) in grouped.iter_mut() {
                    let Some(request) = self.active.get_mut(&id) else {
                        continue;
                    };
                    if !matches!(request.pipeline, RequestPipeline::Async(_)) {
                        continue;
                    }
                    let token_finish = group
                        .tokens
                        .iter()
                        .any(|token| token.finish_reason.is_some());
                    let engine_done = group.failure.is_some() || group.lease_done || token_finish;
                    if engine_done || !request.post_prefill_synced {
                        let lease = request.lease.bind(py).borrow();
                        group.cached_tokens = Some(lease.cached_tokens() as usize);
                        request.post_prefill_synced = true;
                        if request.wants_prompt_logprobs && !request.prompt_logprobs_sent {
                            let scores = lease.prompt_logprobs().map(|scores| {
                                scores
                                    .into_iter()
                                    .map(|score| score.map(|score| score.inner.logprob))
                                    .collect()
                            });
                            if scores.is_some() || engine_done {
                                request.prompt_logprobs_sent = true;
                            }
                            group.prompt_logprobs = scores;
                        }
                    }
                }
            }
            if let Some(telemetry) = &mut self.telemetry {
                let mut engine = self.engine.bind(py).borrow_mut();
                if let Some(timing) = engine.take_last_step() {
                    let rendering = self.rendering.len();
                    telemetry.step(timing, || {
                        let (waiting, running) = engine.request_counts();
                        (waiting + rendering, running)
                    });
                }
            }
        });
        if grouped.is_empty() {
            self.wake_paced_slots();
            return Ok(());
        }
        let delivered_at = self.telemetry.is_some().then(Instant::now);
        let keep_output = self.telemetry.as_ref().is_some_and(Telemetry::keeps_output);
        let outputs = self.outputs.clone();
        let now = Instant::now();
        for (request_id, group) in grouped {
            let Some(is_async) = self
                .active
                .get(&request_id)
                .map(|request| matches!(request.pipeline, RequestPipeline::Async(_)))
            else {
                continue;
            };
            if is_async {
                let outputs = outputs.as_ref().expect("async output pool");
                self.process_async_group(request_id, group, outputs, now);
            } else {
                self.process_sync_group(request_id, group, delivered_at, keep_output)?;
            }
        }
        self.wake_paced_slots();
        Ok(())
    }

    fn process_async_group(
        &mut self,
        request_id: u64,
        group: StepGroup,
        outputs: &Arc<ThreadPool>,
        now: Instant,
    ) {
        let token_finish = group
            .tokens
            .iter()
            .any(|token| token.finish_reason.is_some());
        let engine_done = group.failure.is_some() || group.lease_done || token_finish;
        if engine_done {
            let Some(request) = self.active.remove(&request_id) else {
                return;
            };
            let RequestPipeline::Async(slot) = request.pipeline else {
                unreachable!("checked async pipeline");
            };
            let completion = EngineCompletion {
                failure: group.failure,
                cached_tokens: group.cached_tokens.unwrap_or(0),
                prompt_logprobs: group.prompt_logprobs,
            };
            let (canceled, should_spawn) = {
                let mut inbox = slot.inbox.lock().unwrap_or_else(|error| error.into_inner());
                if inbox.canceled {
                    (true, false)
                } else {
                    inbox.tokens.extend(group.tokens);
                    if let Some(cached) = group.cached_tokens {
                        inbox.cached_tokens = Some(cached);
                    }
                    inbox.completion = Some(completion);
                    inbox.next_feed_at = None;
                    if inbox.scheduled {
                        (false, false)
                    } else {
                        inbox.scheduled = true;
                        (false, true)
                    }
                }
            };
            self.draining.insert(
                request_id,
                DrainingSlot {
                    http_id: request.http_id,
                    sender_is_none: request.sender.is_none(),
                    release_on_done: false,
                    slot: slot.clone(),
                },
            );
            if !canceled && should_spawn {
                outputs.spawn_fifo(move || drain_output_slot(slot));
            }
        } else {
            let Some(request) = self.active.get(&request_id) else {
                return;
            };
            let RequestPipeline::Async(slot) = &request.pipeline else {
                unreachable!("checked async pipeline");
            };
            let should_spawn = {
                let mut inbox = slot.inbox.lock().unwrap_or_else(|error| error.into_inner());
                if inbox.canceled {
                    false
                } else {
                    inbox.tokens.extend(group.tokens);
                    if let Some(cached) = group.cached_tokens {
                        inbox.cached_tokens = Some(cached);
                    }
                    if let Some(scores) = group.prompt_logprobs {
                        inbox.prompt_logprobs = Some(scores);
                    }
                    if inbox.scheduled {
                        false
                    } else if inbox.next_feed_at.is_none_or(|ready_at| now >= ready_at) {
                        inbox.next_feed_at = None;
                        inbox.scheduled = true;
                        true
                    } else {
                        false
                    }
                }
            };
            if should_spawn {
                let slot = slot.clone();
                outputs.spawn_fifo(move || drain_output_slot(slot));
            }
        }
    }

    fn process_sync_group(
        &mut self,
        request_id: u64,
        group: StepGroup,
        delivered_at: Option<Instant>,
        keep_output: bool,
    ) -> Result<(), String> {
        let Some(request) = self.active.get_mut(&request_id) else {
            return Ok(());
        };
        if let Some(message) = group.failure {
            send_event(
                request.sender.as_ref(),
                &mut self.packet,
                &request.http_id,
                GenerationEvent::Error { message },
            );
            if let Some(request) = self.active.remove(&request_id)
                && let RequestPipeline::Sync(processor) = request.pipeline
            {
                record_finished(self.telemetry.as_ref(), *processor, "error");
            }
            return Ok(());
        }
        let RequestPipeline::Sync(processor) = &mut request.pipeline else {
            unreachable!("checked sync pipeline");
        };
        let output_before = processor.output_tokens;
        let first_token = !group.tokens.is_empty() && processor.first_token_at.is_none();
        if first_token {
            processor.first_token_at = Some(Instant::now());
            if let Some(metrics) = &self.metrics {
                metrics.observe_first_token(processor.started.elapsed().as_secs_f64());
            }
        }
        let mut parsed = processor.parse_batch(
            &group.tokens,
            group.tokens.is_empty(),
            keep_output,
            &self.vocabulary,
            false,
        );
        if parsed.is_ok() && processor.stops.stopped() {
            if let Err(error) = Python::attach(|py| {
                self.engine
                    .bind(py)
                    .borrow_mut()
                    .cancel(py, request.lease.bind(py).borrow())
            }) {
                parsed = Err(error);
            }
        }
        if let Some(at) = delivered_at {
            processor.delivered(at, processor.output_tokens - output_before);
        }
        let mut parse_failed = false;
        let mut finished = None;
        let mut send = |event| {
            send_event(
                request.sender.as_ref(),
                &mut self.packet,
                &request.http_id,
                event,
            )
        };
        if first_token && self.emit_first_token {
            send(GenerationEvent::FirstToken);
        }
        let delivered = match parsed {
            Ok((events, scores, reason)) => {
                finished = reason;
                processor.stream.events = events;
                processor.stream.scores = scores;
                !processor
                    .stream
                    .ready(self.stream_interval, finished.is_some())
                    || processor.stream.flush(&mut send)
            }
            Err(error) => {
                send(GenerationEvent::Error {
                    message: format_python_error("response parser failed", error),
                });
                parse_failed = true;
                false
            }
        };
        if !delivered {
            // A full output queue belongs to this client only. Never wait
            // for it from the one inference actor and stall every request.
            Python::attach(|py| {
                self.engine
                    .bind(py)
                    .borrow_mut()
                    .cancel(py, request.lease.bind(py).borrow())
            })
            .map_err(|error| format_python_error("request cancellation failed", error))?;
            if let Some(request) = self.active.remove(&request_id)
                && let RequestPipeline::Sync(processor) = request.pipeline
            {
                let reason = if parse_failed { "error" } else { "abort" };
                record_finished(self.telemetry.as_ref(), *processor, reason);
            }
            return Ok(());
        }
        if let Some(reason) = finished {
            // A restore from prefix storage completes after admission.
            let (cached_tokens, prompt_logprobs) = Python::attach(|py| {
                let lease = request.lease.bind(py).borrow();
                let cached = lease.cached_tokens() as usize;
                let scores = request.wants_prompt_logprobs.then(|| {
                    lease
                        .prompt_logprobs()
                        .unwrap_or_default()
                        .into_iter()
                        .map(|score| score.map(|score| score.inner.logprob))
                        .collect()
                });
                (cached, scores)
            });
            if let Some(scores) = prompt_logprobs {
                processor.prompt_logprobs = Some(scores);
            }
            let (label, log_entry) = processor.emit_finished(
                reason,
                cached_tokens,
                &self.vocabulary,
                self.metrics.as_ref(),
                self.request_log.is_some(),
                &mut send,
            );
            if let Some(entry) = log_entry
                && let Some(log) = &self.request_log
            {
                log.push(entry);
            }
            if let Some(request) = self.active.remove(&request_id)
                && let RequestPipeline::Sync(processor) = request.pipeline
            {
                record_finished(self.telemetry.as_ref(), *processor, label);
            }
        }
        Ok(())
    }

    pub fn cancel(&mut self, ids: &[String]) -> PyResult<()> {
        self.drain_worker_completions()
            .map_err(PyRuntimeError::new_err)?;
        for id in ids {
            if let Some(canceled) = self.rendering.get(id) {
                canceled.store(true, Ordering::Release);
            }
            self.packet.remove(id);
        }
        let draining_slots = self
            .draining
            .values_mut()
            .filter(|slot| ids.contains(&slot.http_id))
            .map(|slot| {
                if slot.sender_is_none {
                    slot.release_on_done = true;
                }
                slot.slot.clone()
            })
            .collect::<Vec<_>>();
        for slot in &draining_slots {
            self.cancel_async_slot(slot);
        }
        self.cancel_matching(|request| ids.contains(&request.http_id))
    }

    pub fn close(&mut self) -> PyResult<()> {
        self.cancel_renders();
        (self.completed, self.ready) = std_mpsc::channel();
        self.packet.clear();
        let draining_slots: Vec<Arc<AsyncOutputSlot>> = self
            .draining
            .values()
            .map(|slot| slot.slot.clone())
            .collect();
        for slot in &draining_slots {
            self.cancel_async_slot(slot);
        }
        let mut result = self.cancel_matching(|_| true);
        if self.async_output {
            let deadline = Instant::now() + ASYNC_CLOSE_TIMEOUT;
            while self.async_in_flight.load(Ordering::Acquire) > 0 && Instant::now() < deadline {
                if let Err(error) = self.drain_worker_completions()
                    && result.is_ok()
                {
                    result = Err(PyRuntimeError::new_err(error));
                }
                thread::sleep(Duration::from_micros(200));
            }
            if let Err(error) = self.drain_worker_completions()
                && result.is_ok()
            {
                result = Err(PyRuntimeError::new_err(error));
            }
        }
        self.draining.clear();
        self.released.clear();
        // Close the record files now: multi-GPU serving exits the process without running destructors.
        self.telemetry = None;
        self.request_log = None;
        result
    }

    fn cancel_renders(&mut self) {
        for (_, canceled) in self.rendering.drain() {
            canceled.store(true, Ordering::Release);
        }
    }

    fn cancel_async_slots_on_drop(&mut self) {
        for request in self.active.values() {
            if let RequestPipeline::Async(slot) = &request.pipeline {
                let mut inbox = slot.inbox.lock().unwrap_or_else(|error| error.into_inner());
                inbox.canceled = true;
                inbox.tokens.clear();
                inbox.completion = None;
                inbox.next_feed_at = None;
            }
        }
        for draining in self.draining.values() {
            let mut inbox = draining
                .slot
                .inbox
                .lock()
                .unwrap_or_else(|error| error.into_inner());
            inbox.canceled = true;
            inbox.tokens.clear();
            inbox.completion = None;
            inbox.next_feed_at = None;
        }
    }

    fn cancel_matching(&mut self, matches: impl Fn(&ActiveRequest) -> bool) -> PyResult<()> {
        let ids = self
            .active
            .iter()
            .filter_map(|(&id, request)| matches(request).then_some(id))
            .collect::<Vec<_>>();
        let mut first_error = None;
        for id in ids {
            let request = self.active.remove(&id).expect("active id");
            let cancel_result = Python::attach(|py| {
                self.engine
                    .bind(py)
                    .borrow_mut()
                    .cancel(py, request.lease.bind(py).borrow())
            });
            if let Err(error) = cancel_result
                && first_error.is_none()
            {
                first_error = Some(error);
            }
            match request.pipeline {
                RequestPipeline::Sync(processor) => {
                    if request.sender.is_none() {
                        self.released.push(request.http_id);
                    }
                    record_finished(self.telemetry.as_ref(), *processor, "abort");
                }
                RequestPipeline::Async(slot) => {
                    let sender_is_none = request.sender.is_none();
                    self.cancel_async_slot(&slot);
                    self.draining.insert(
                        id,
                        DrainingSlot {
                            http_id: request.http_id,
                            sender_is_none,
                            release_on_done: sender_is_none,
                            slot,
                        },
                    );
                }
            }
        }
        match first_error {
            Some(error) => Err(error),
            None => Ok(()),
        }
    }
}

impl Drop for Session {
    fn drop(&mut self) {
        self.cancel_renders();
        self.cancel_async_slots_on_drop();
    }
}
type PreparedPrompt = (Vec<u32>, Option<Py<PyTuple>>, Py<PyAny>);
type RenderedJob = PyResult<Rendered>;

enum Rendered {
    Ready(PreparedPrompt),
    // Routed custom parsers can be thread-affine. The replica driver creates
    // these parsers on the same thread that will feed them.
    CustomPrompt(Py<PyAny>),
}

struct RenderInput {
    messages: Vec<Py<Message>>,
    tools: Vec<Py<Tool>>,
    options: RenderOptions,
}

fn render_input(
    py: Python<'_>,
    recipe: &Py<PyAny>,
    request: &ConversationRequest,
) -> PyResult<RenderInput> {
    // JSON is an HTTP concern; both native and custom recipes receive the
    // same typed conversation. Native recipes stay inside Rust here.
    let messages = request
        .messages
        .iter()
        .map(|value| {
            let message = if let Ok(native) = recipe.bind(py).cast::<NativeRecipe>() {
                native.borrow().message_from_wire(py, value)?
            } else {
                Message::from_wire(py, value)?
            };
            Py::new(py, message)
        })
        .collect::<PyResult<Vec<_>>>()?;
    let tools = request
        .tools
        .iter()
        .map(|value| Py::new(py, Tool::from_wire(value)?))
        .collect::<PyResult<Vec<_>>>()?;
    let options = RenderOptions::from_request(request)?;
    Ok(RenderInput {
        messages,
        tools,
        options,
    })
}

fn render_custom<'py>(
    py: Python<'py>,
    recipe: &Bound<'py, PyAny>,
    input: RenderInput,
) -> PyResult<Bound<'py, PyAny>> {
    let kwargs = PyDict::new(py);
    kwargs.set_item("tools", input.tools)?;
    kwargs.set_item("options", Py::new(py, input.options)?)?;
    recipe.call_method("render", (input.messages,), Some(&kwargs))
}

fn prepare_custom_parser(
    py: Python<'_>,
    recipe: &Bound<'_, PyAny>,
    rendered: &Bound<'_, PyAny>,
) -> PyResult<PreparedPrompt> {
    let parser = recipe.call_method1("create_parser", (rendered,))?.unbind();
    let prompt = rendered.cast::<RenderedPrompt>()?.borrow();
    Ok((
        prompt.token_ids.clone(),
        prompt.media.as_ref().map(|value| value.clone_ref(py)),
        parser,
    ))
}

/// Render prompt/media off the engine thread.
fn render_job(
    recipe: &Py<PyAny>,
    request: &ConversationRequest,
    defer_custom_parser: bool,
) -> RenderedJob {
    Python::attach(|py| {
        let input = render_input(py, recipe, request)?;
        if let Ok(native) = recipe.bind(py).cast::<NativeRecipe>() {
            let native = native.borrow();
            let rendered = native.render(py, input.messages, input.tools, Some(&input.options))?;
            let parser = Py::new(py, native.create_parser(py, &rendered)?)?.into_any();
            Ok(Rendered::Ready((
                rendered.token_ids,
                rendered.media,
                parser,
            )))
        } else {
            let recipe = recipe.bind(py);
            let rendered = render_custom(py, recipe, input)?;
            if defer_custom_parser {
                Ok(Rendered::CustomPrompt(rendered.unbind()))
            } else {
                Ok(Rendered::Ready(prepare_custom_parser(
                    py, recipe, &rendered,
                )?))
            }
        }
    })
}

/// Count the same rendered prompt without creating a parser or Engine request.
pub(crate) fn count_tokens(recipe: &Py<PyAny>, request: &ConversationRequest) -> PyResult<usize> {
    let count = Python::attach(|py| -> PyResult<usize> {
        let input = render_input(py, recipe, request)?;
        if let Ok(native) = recipe.bind(py).cast::<NativeRecipe>() {
            let prompt =
                native
                    .borrow()
                    .render(py, input.messages, input.tools, Some(&input.options))?;
            Ok(prompt.token_ids.len())
        } else {
            let rendered = render_custom(py, recipe.bind(py), input)?;
            Ok(rendered.cast::<RenderedPrompt>()?.borrow().token_ids.len())
        }
    })?;
    if count == 0 {
        return Err(PyValueError::new_err(
            "recipe.render returned an empty token_ids sequence",
        ));
    }
    Ok(count)
}

/// The same native lifecycle used by the ordinary actor, attached to one DP driver.
#[pyclass(name = "_HttpSession", module = "resin._resin")]
pub(crate) struct NativeHttpSession {
    inner: Mutex<Session>,
    admissions_per_step: usize,
}
#[pymethods]
impl NativeHttpSession {
    #[new]
    #[pyo3(signature = (engine, recipe: "Recipe", *, stream_interval = 1, emit_first_token = false,
        render_workers = None, admissions_per_step = 32, model = None, replica = 0))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        py: Python<'_>,
        engine: Py<Engine>,
        recipe: Py<PyAny>,
        stream_interval: u32,
        emit_first_token: bool,
        render_workers: Option<u32>,
        admissions_per_step: usize,
        model: Option<String>,
        replica: usize,
    ) -> PyResult<Self> {
        if render_workers == Some(0) || admissions_per_step == 0 {
            return Err(PyValueError::new_err(
                "render and admission limits must be positive",
            ));
        }
        let async_output = async_output_enabled()?;
        let renders =
            render_pool(render_worker_count(render_workers)).map_err(PyRuntimeError::new_err)?;
        let mut session =
            Session::new(py, engine, recipe, stream_interval, renders, async_output)?;
        session.emit_first_token = emit_first_token;
        session.telemetry = Telemetry::from_env(model.as_deref().unwrap_or("resin"), replica);
        Ok(Self {
            inner: Mutex::new(session),
            admissions_per_step,
        })
    }
    #[getter]
    fn async_output(&self) -> bool {
        self.inner
            .lock()
            .unwrap_or_else(|error| error.into_inner())
            .async_output()
    }
    #[pyo3(signature = (ingress, *, rank = 0))]
    fn admit(&self, ingress: &mut HttpIngress, rank: usize) -> PyResult<usize> {
        let mut session = self.inner.lock().unwrap_or_else(|error| error.into_inner());
        session
            .drain_worker_completions()
            .map_err(PyRuntimeError::new_err)?;
        // Each replica owns its decoded ingress. Move large prompt and media
        // values into the render worker after the coordinator's broadcast.
        for request in std::mem::take(&mut ingress.requests)
            .into_iter()
            .filter(|request| request.routed_dp_rank.unwrap_or(0) == rank)
        {
            session.enqueue(PendingRender::new(request, None, Instant::now()))?;
        }
        session.cancel(&ingress.canceled)?;
        Ok(session.admit_ready(self.admissions_per_step))
    }
    fn process(&self, py: Python<'_>, events: Vec<Py<TokenEvent>>) -> PyResult<HttpEvents> {
        let events = events
            .into_iter()
            .map(|event| event.bind(py).borrow().clone())
            .collect();
        let mut session = self.inner.lock().unwrap_or_else(|error| error.into_inner());
        session.process(events).map_err(PyRuntimeError::new_err)?;
        let mut out_events: Vec<(String, GenerationEvent)> = std::mem::take(&mut session.packet)
            .into_iter()
            .flat_map(|(id, events)| events.into_iter().map(move |event| (id.clone(), event)))
            .collect();
        if session.async_output {
            while let Ok(item) = session.async_events_rx.try_recv() {
                out_events.push(item);
            }
        }
        Ok(HttpEvents {
            events: out_events,
            released: std::mem::take(&mut session.released),
            ..HttpEvents::default()
        })
    }
    fn close(&self, py: Python<'_>) -> PyResult<()> {
        py.detach(|| {
            self.inner
                .lock()
                .unwrap_or_else(|error| error.into_inner())
                .close()
        })
    }
}

fn format_python_error(context: &str, error: PyErr) -> String {
    format!("{context}: {error}")
}

fn validate_spans(
    event: &AttributedEvent,
    tokens: usize,
    scores: Option<&OutputScores>,
) -> PyResult<()> {
    let length = match &event.event {
        ParsedEvent::TextDelta { delta }
        | ParsedEvent::ReasoningDelta { delta }
        | ParsedEvent::ToolCallArgumentsDelta { delta, .. } => delta.len(),
        ParsedEvent::ToolCallStart { .. } => 0,
    };
    if event.spans.iter().any(|span| {
        span.token as usize >= tokens
            || span.source.start >= span.source.end
            || span.text.start >= span.text.end
            || span.text.end as usize > length
            || scores
                .and_then(|scores| scores.source_len(span.token))
                .is_some_and(|length| span.source.end as usize > length)
    }) || event
        .spans
        .windows(2)
        .any(|pair| pair[0].token > pair[1].token)
    {
        return Err(PyValueError::new_err("invalid response-parser token spans"));
    }
    Ok(())
}

fn push_event(events: &mut Vec<GenerationEvent>, event: GenerationEvent) {
    match (events.last_mut(), event) {
        (
            Some(GenerationEvent::TextDelta { delta, logprobs }),
            GenerationEvent::TextDelta {
                delta: next,
                logprobs: scores,
            },
        ) => {
            delta.push_str(&next);
            logprobs.extend(scores);
        }
        (Some(GenerationEvent::ReasoningDelta(delta)), GenerationEvent::ReasoningDelta(next)) => {
            delta.push_str(&next);
        }
        (
            Some(GenerationEvent::ToolCallArgumentsDelta { index, delta }),
            GenerationEvent::ToolCallArgumentsDelta {
                index: next_index,
                delta: next,
            },
        ) if *index == next_index => delta.push_str(&next),
        (_, event) => events.push(event),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn async_output_flag_defaults_off_and_rejects_invalid_values() {
        assert!(!parse_async_output_flag(None).unwrap());
        assert!(!parse_async_output_flag(Some("")).unwrap());
        assert!(!parse_async_output_flag(Some("0")).unwrap());
        assert!(parse_async_output_flag(Some("1")).unwrap());
        assert!(parse_async_output_flag(Some("true")).is_err());
        assert!(parse_async_output_flag(Some("2")).is_err());
    }
}
