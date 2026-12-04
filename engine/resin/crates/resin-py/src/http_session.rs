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
        atomic::{AtomicBool, Ordering},
        mpsc as std_mpsc,
    },
    thread,
    time::Instant,
};
use tokio::sync::mpsc;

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

struct ActiveRequest {
    http_id: String,
    lease: Py<RequestLease>,
    parser: Parser,
    stops: StopFilter,
    scores: Option<OutputScores>,
    prompt_score_ids: Option<Vec<u32>>,
    sender: Option<mpsc::Sender<GenerationEvent>>,
    started: Instant,
    first_token_at: Option<Instant>,
    input_tokens: usize,
    /// Device prefix hits known at admission; a storage restore lands later.
    cached_tokens: usize,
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
}

impl ActiveRequest {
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
fn record_finished(telemetry: Option<&Telemetry>, request: ActiveRequest, reason: &'static str) {
    let Some(telemetry) = telemetry else {
        return;
    };
    telemetry.finished(RequestDone {
        id: request.http_id,
        arrived_at: request.arrived_at,
        prompt_tokens: request.input_tokens,
        prompt: request.prompt,
        cached_tokens: request.cached_tokens,
        shared_prefix_tokens: request.shared_prefix_tokens,
        output: request.output_ids,
        output_tokens: request.output_tokens,
        max_tokens: request.max_tokens,
        finish_reason: reason,
        queue_s: request.queue_s,
        ttft_s: request
            .first_token_at
            .map(|first| first.duration_since(request.started).as_secs_f64()),
        e2e_s: request.started.elapsed().as_secs_f64(),
        deliveries: request.deliveries,
        in_flight_at_arrival: request.in_flight,
    });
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
    vocabulary: Vocabulary,
    active: HashMap<u64, ActiveRequest>,
    renders: Arc<ThreadPool>,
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
        let vocabulary = Vocabulary::from_recipe(py, &recipe)?;
        let stop_token_ids = if let Ok(native) = recipe.bind(py).cast::<NativeRecipe>() {
            native.borrow().resolved_stop_token_ids()?.to_vec()
        } else {
            recipe.bind(py).getattr("stop_token_ids")?.extract()?
        };
        let (completed, ready) = std_mpsc::channel();
        Ok(Self {
            engine,
            recipe,
            stop_token_ids,
            vocabulary,
            active: HashMap::new(),
            renders,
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
            || (job.sender.is_none() && self.active.values().any(|active| &active.http_id == id))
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
        let result = Python::attach(|py| {
            let (token_ids, media, parser) = match rendered? {
                Rendered::Ready(parts) => parts,
                Rendered::CustomPrompt(prompt) => {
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
            Ok::<_, PyErr>((
                request_id,
                ActiveRequest {
                    http_id: request.id.clone(),
                    lease,
                    parser,
                    stops,
                    scores,
                    prompt_score_ids,
                    sender: sender.clone(),
                    started: enqueued_at,
                    first_token_at: None,
                    input_tokens,
                    cached_tokens,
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
                },
            ))
        });
        let event = match result {
            Ok((id, active)) => {
                let input_tokens = active.input_tokens;
                if let Some(log) = &self.request_log {
                    log.push(serde_json::json!({
                        "event": "admit", "t": telemetry::unix_now(), "pid": std::process::id(), "request_id": id,
                        "routed_dp_rank": request.routed_dp_rank, "input_tokens": input_tokens,
                        "cached_tokens": active.cached_tokens,
                        "shared_prefix_tokens": active.shared_prefix_tokens,
                        "queue_ms": enqueued_at.elapsed().as_secs_f64() * 1000.0,
                    }));
                }
                self.active.insert(id, active);
                GenerationEvent::Started { input_tokens }
            }
            Err(error) => GenerationEvent::Error {
                message: format_python_error("request admission failed", error),
            },
        };
        send_event(sender.as_ref(), &mut self.packet, &request.id, event);
    }
    pub fn cancel_disconnected(&mut self) -> Result<(), String> {
        self.cancel_matching(|request| request.sender.as_ref().is_some_and(mpsc::Sender::is_closed))
            .map_err(|error| format_python_error("request cancellation failed", error))
    }
    pub fn process(&mut self, token_events: Vec<TokenEvent>) -> Result<(), String> {
        let mut grouped = HashMap::<u64, (Vec<TokenEvent>, Option<String>)>::new();
        for event in token_events {
            grouped.entry(event.request_id).or_default().0.push(event);
        }
        Python::attach(|py| {
            for (&id, request) in self.active.iter() {
                let lease = request.lease.bind(py).borrow();
                if lease.done() {
                    grouped.entry(id).or_default().1 =
                        lease.inner.failure().map(|error| error.to_string());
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
            return Ok(());
        }
        let delivered_at = self.telemetry.is_some().then(Instant::now);
        let keep_output = self.telemetry.as_ref().is_some_and(Telemetry::keeps_output);
        for (request_id, (tokens, failure)) in grouped {
            let Some(request) = self.active.get_mut(&request_id) else {
                continue;
            };
            if let Some(message) = failure {
                send_event(
                    request.sender.as_ref(),
                    &mut self.packet,
                    &request.http_id,
                    GenerationEvent::Error { message },
                );
                if let Some(request) = self.active.remove(&request_id) {
                    record_finished(self.telemetry.as_ref(), request, "error");
                }
                continue;
            }
            let output_before = request.output_tokens;
            let first_token = !tokens.is_empty() && request.first_token_at.is_none();
            if first_token {
                request.first_token_at = Some(Instant::now());
                if let Some(metrics) = &self.metrics {
                    metrics.observe_first_token(request.started.elapsed().as_secs_f64());
                }
            }
            let mut finished = tokens.is_empty().then_some(CompletionReason::Length);
            let mut scores = std::mem::take(&mut request.stream.scores);
            let parsed = (|| -> PyResult<Vec<GenerationEvent>> {
                let mut output = std::mem::take(&mut request.stream.events);
                if tokens.is_empty() {
                    for event in request.parser.finish(ParserFinishReason::Length)? {
                        request.parsed(event, &mut output)?;
                    }
                    request.flush_stops(&mut output);
                }
                for token in tokens {
                    request.output_tokens += 1;
                    if keep_output {
                        request.output_ids.push(token.token_id);
                    }
                    request.stream.tokens = request.stream.tokens.saturating_add(1);
                    let channel = if token.logprobs.is_none() {
                        None
                    } else {
                        request.parser.token_channel(token.token_id)
                    };
                    if let Some(logprobs) = &token.logprobs {
                        let score = self.vocabulary.generated(
                            token.token_id,
                            token.index,
                            channel,
                            logprobs,
                        );
                        if score.token.bytes.is_some()
                            && !matches!(channel, Some("control" | "reasoning" | "tool"))
                            && let Some(output_scores) = &mut request.scores
                        {
                            output_scores.insert(score.clone());
                        }
                        scores.push(score);
                    }
                    let events = request.parser.feed(&[token.token_id])?;
                    for event in events {
                        request.parsed(event, &mut output)?;
                        if request.stops.stopped() {
                            break;
                        }
                    }
                    if request.stops.stopped() {
                        finished = Some(CompletionReason::Stop);
                        Python::attach(|py| {
                            self.engine
                                .bind(py)
                                .borrow_mut()
                                .cancel(py, request.lease.bind(py).borrow())
                        })?;
                        break;
                    }
                    if let Some(reason) = token.finish_reason {
                        finished = Some(reason);
                        for event in request.parser.finish(match reason {
                            CompletionReason::Stop => ParserFinishReason::Stop,
                            CompletionReason::Length => ParserFinishReason::Length,
                        })? {
                            request.parsed(event, &mut output)?;
                        }
                        request.flush_stops(&mut output);
                        if request.stops.stopped() {
                            finished = Some(CompletionReason::Stop);
                        }
                        break;
                    }
                }
                if finished.is_some()
                    && let Some(scores) = &mut request.scores
                {
                    for event in scores.finish() {
                        push_event(&mut output, event);
                    }
                }
                Ok(output)
            })();
            if let Some(at) = delivered_at {
                request.delivered(at, request.output_tokens - output_before);
            }
            let mut parse_failed = false;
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
                Ok(events) => {
                    request.stream.events = events;
                    request.stream.scores = scores;
                    !request
                        .stream
                        .ready(self.stream_interval, finished.is_some())
                        || request.stream.flush(&mut send)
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
                if let Some(request) = self.active.remove(&request_id) {
                    let reason = if parse_failed { "error" } else { "abort" };
                    record_finished(self.telemetry.as_ref(), request, reason);
                }
                continue;
            }
            if let Some(reason) = finished {
                // A restore from prefix storage completes after admission.
                let cached_tokens =
                    Python::attach(|py| request.lease.bind(py).borrow().cached_tokens()) as usize;
                if let Some(sequence) = request.stops.matched() {
                    send(GenerationEvent::StopSequence(sequence.to_owned()));
                }
                if let Some(prompt_ids) = &request.prompt_score_ids {
                    let scores =
                        Python::attach(|py| request.lease.bind(py).borrow().prompt_logprobs())
                            .unwrap_or_default()
                            .into_iter()
                            .zip(prompt_ids)
                            .map(|(score, &id)| {
                                score.map(|score| self.vocabulary.token(id, score.inner.logprob))
                            })
                            .collect();
                    send(GenerationEvent::PromptLogprobs(scores));
                }
                let (reason, label) = match reason {
                    CompletionReason::Stop => (FinishReason::Stop, "stop"),
                    CompletionReason::Length => (FinishReason::Length, "length"),
                };
                if let Some(metrics) = &self.metrics {
                    metrics.observe_completed(request.started.elapsed().as_secs_f64());
                }
                if let Some(log) = &self.request_log {
                    log.push(serde_json::json!({
                        "event": "finish", "t": telemetry::unix_now(), "pid": std::process::id(),
                        "request_id": request_id,
                        "reason": format!("{reason:?}"), "input_tokens": request.input_tokens,
                        "cached_tokens": cached_tokens, "output_tokens": request.output_tokens,
                        "elapsed_ms": request.started.elapsed().as_secs_f64() * 1000.0,
                        "ttft_ms": request.first_token_at.map(|first| {
                            first.duration_since(request.started).as_secs_f64() * 1000.0
                        }),
                    }));
                }
                send(GenerationEvent::Finished {
                    reason,
                    input_tokens: request.input_tokens,
                    cached_tokens,
                    output_tokens: request.output_tokens,
                    elapsed_ms: request.started.elapsed().as_secs_f64() * 1000.0,
                    generation_elapsed_ms: request
                        .first_token_at
                        .map_or(0.0, |started| started.elapsed().as_secs_f64() * 1000.0),
                    time_to_first_token_ms: request.first_token_at.map_or(0.0, |first| {
                        first.duration_since(request.started).as_secs_f64() * 1000.0
                    }),
                });
                if let Some(request) = self.active.remove(&request_id) {
                    record_finished(self.telemetry.as_ref(), request, label);
                }
            }
        }
        Ok(())
    }
    pub fn cancel(&mut self, ids: &[String]) -> PyResult<()> {
        for id in ids {
            if let Some(canceled) = self.rendering.get(id) {
                canceled.store(true, Ordering::Release);
            }
            self.packet.remove(id);
        }
        self.cancel_matching(|request| ids.contains(&request.http_id))
    }
    pub fn close(&mut self) -> PyResult<()> {
        self.cancel_renders();
        (self.completed, self.ready) = std_mpsc::channel();
        self.packet.clear();
        let result = self.cancel_matching(|_| true);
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

    fn cancel_matching(&mut self, matches: impl Fn(&ActiveRequest) -> bool) -> PyResult<()> {
        let ids = self
            .active
            .iter()
            .filter_map(|(&id, request)| matches(request).then_some(id))
            .collect::<Vec<_>>();
        for id in ids {
            let request = self.active.remove(&id).expect("active id");
            Python::attach(|py| {
                self.engine
                    .bind(py)
                    .borrow_mut()
                    .cancel(py, request.lease.bind(py).borrow())
            })?;
            if request.sender.is_none() {
                self.released.push(request.http_id.clone());
            }
            record_finished(self.telemetry.as_ref(), request, "abort");
        }
        Ok(())
    }
}

impl Drop for Session {
    fn drop(&mut self) {
        self.cancel_renders();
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
        let renders =
            render_pool(render_worker_count(render_workers)).map_err(PyRuntimeError::new_err)?;
        let mut session = Session::new(py, engine, recipe, stream_interval, renders)?;
        session.emit_first_token = emit_first_token;
        session.telemetry = Telemetry::from_env(model.as_deref().unwrap_or("resin"), replica);
        Ok(Self {
            inner: Mutex::new(session),
            admissions_per_step,
        })
    }
    #[pyo3(signature = (ingress, *, rank = 0))]
    fn admit(&self, ingress: &mut HttpIngress, rank: usize) -> PyResult<usize> {
        let mut session = self.inner.lock().unwrap_or_else(|error| error.into_inner());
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
        Ok(HttpEvents {
            events: std::mem::take(&mut session.packet)
                .into_iter()
                .flat_map(|(id, events)| events.into_iter().map(move |event| (id.clone(), event)))
                .collect(),
            released: std::mem::take(&mut session.released),
            ..HttpEvents::default()
        })
    }
    fn close(&self) -> PyResult<()> {
        self.inner
            .lock()
            .unwrap_or_else(|error| error.into_inner())
            .close()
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
