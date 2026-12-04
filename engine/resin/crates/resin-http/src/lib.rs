mod anthropic;
mod metrics;
mod metrics_encoder;
mod openai;
mod protocol;
mod ui;

use std::{
    future::{Future, IntoFuture},
    sync::{
        Arc,
        atomic::{AtomicU64, Ordering},
    },
    time::{Duration, Instant},
};

use axum::{
    Json, Router,
    extract::DefaultBodyLimit,
    http::{HeaderMap, StatusCode},
    routing::{get, post},
};
use resin_core::logprobs::DEFAULT_MAX_TOP_LOGPROBS;
use serde_json::Value;
use tokio::sync::{mpsc, oneshot};

pub use metrics::{
    MetricsEndpoint, MetricsPublishError, decode_metrics, encode_metrics, metrics_text,
};
pub use metrics_encoder::{MetricsEncodeError, MetricsEncoder};
pub use protocol::{
    ConversationRequest, FinishReason, GeneratedTokenLogprob, GenerationEvent, GenerationJob,
    TokenLogprob,
};

pub const EVENT_QUEUE_CAPACITY: usize = 64;

/// How long open connections may finish after a shutdown that names no window of its own.
pub const DEFAULT_DRAIN: Duration = Duration::from_secs(5);

/// Schedule counting without blocking the HTTP handler, then reply through the sender.
pub type TokenCounter =
    Arc<dyn Fn(ConversationRequest, oneshot::Sender<Result<usize, String>>) + Send + Sync>;

/// Static configuration for HTTP route handlers.
#[derive(Clone, Debug)]
pub struct RouteConfig {
    /// Enable OpenAI API endpoints (/v1/responses, /v1/chat/completions).
    pub enable_openai: bool,

    /// Enable Anthropic API endpoints (/v1/messages).
    pub enable_anthropic: bool,

    /// Enable the demo web UI at the root path (/).
    pub enable_demo: bool,

    /// Allow passing "priority" in the request to control scheduling order.
    pub enable_priority_scheduling: bool,

    /// Number of attention data-parallel replicas.
    pub routed_dp_size: usize,

    /// The hosting engine's shared limit on token-score alternatives.
    pub max_top_logprobs: u32,

    /// Input types accepted by the configured recipe.
    pub input_modalities: Vec<String>,

    /// Maximum context length configured on the hosting engine.
    pub context_length: u32,

    /// End a request that has not finished this long after it was queued: the client gets an error and the engine
    /// cancels the request, as for a client that disconnected. None: no limit.
    pub request_timeout: Option<Duration>,
}

impl Default for RouteConfig {
    fn default() -> Self {
        Self {
            enable_openai: true,
            enable_anthropic: true,
            enable_demo: true,
            enable_priority_scheduling: false,
            routed_dp_size: 1,
            max_top_logprobs: DEFAULT_MAX_TOP_LOGPROBS,
            input_modalities: vec!["text".into()],
            context_length: 32768,
            request_timeout: None,
        }
    }
}

#[derive(Clone)]
struct AppState {
    jobs: mpsc::Sender<GenerationJob>,
    token_counter: Option<TokenCounter>,
    model: Arc<str>,
    next_id: Arc<AtomicU64>,
    routed_dp_size: usize,
    enable_priority_scheduling: bool,
    max_top_logprobs: u32,
    input_modalities: Arc<[String]>,
    context_length: u32,
    request_timeout: Option<Duration>,
}

/// Request fields echoed by response serializers. The engine owns the prompt.
struct ResponseMetadata {
    id: String,
    model: String,
    reasoning_effort: Option<String>,
    temperature: f64,
    top_p: f64,
    max_output_tokens: Option<usize>,
    logprobs: bool,
    prompt_logprobs: bool,
}

type RequestError = (StatusCode, Json<Value>);
type RequestResult<T> = Result<T, RequestError>;

fn request_error(status: StatusCode, message: impl Into<String>, kind: &str) -> RequestError {
    (status, Json(protocol::json_error(message, kind)))
}

impl AppState {
    fn request_id(&self, prefix: &str) -> String {
        let sequence = self.next_id.fetch_add(1, Ordering::Relaxed);
        format!("{prefix}_{sequence:016x}")
    }

    fn enqueue(
        &self,
        request: ConversationRequest,
        error_kind: &str,
    ) -> RequestResult<(ResponseMetadata, mpsc::Receiver<GenerationEvent>)> {
        let metadata = ResponseMetadata {
            id: request.id.clone(),
            model: request.model.clone(),
            reasoning_effort: request.reasoning_effort.clone(),
            temperature: request.temperature,
            top_p: request.top_p,
            max_output_tokens: request.max_output_tokens,
            logprobs: request.logprobs,
            prompt_logprobs: request.prompt_logprobs,
        };
        let (events, receiver) = mpsc::channel(EVENT_QUEUE_CAPACITY);
        match self.jobs.try_send(GenerationJob {
            request,
            events,
            enqueued_at: Instant::now(),
        }) {
            Ok(()) => Ok((
                metadata,
                match self.request_timeout {
                    Some(limit) => with_time_limit(receiver, limit),
                    None => receiver,
                },
            )),
            Err(mpsc::error::TrySendError::Full(_)) => Err(request_error(
                StatusCode::TOO_MANY_REQUESTS,
                "the inference request queue is full; retry later",
                error_kind,
            )),
            Err(mpsc::error::TrySendError::Closed(_)) => Err(request_error(
                StatusCode::SERVICE_UNAVAILABLE,
                "the inference engine is not running",
                error_kind,
            )),
        }
    }
}

/// Forward a request's events to its handler until the request ends or `limit` passes. At the limit the handler gets
/// an error and the engine's receiver is dropped, so the engine cancels the request as it does for a disconnect. A
/// handler that stops reading is let go at the limit too.
fn with_time_limit(
    mut engine: mpsc::Receiver<GenerationEvent>,
    limit: Duration,
) -> mpsc::Receiver<GenerationEvent> {
    let (handler, receiver) = mpsc::channel(EVENT_QUEUE_CAPACITY);
    let deadline = tokio::time::Instant::now() + limit;
    tokio::spawn(async move {
        loop {
            tokio::select! {
                event = engine.recv() => {
                    let Some(event) = event else { return };
                    let last = matches!(
                        event,
                        GenerationEvent::Finished { .. } | GenerationEvent::Error { .. }
                    );
                    match tokio::time::timeout_at(deadline, handler.send(event)).await {
                        Ok(Ok(())) if !last => {}
                        _ => return,
                    }
                }
                () = tokio::time::sleep_until(deadline) => {
                    let _ = handler.try_send(GenerationEvent::Error {
                        message: format!(
                            "the request passed its time limit of {} s and was cancelled",
                            limit.as_secs_f64()
                        ),
                    });
                    return;
                }
                () = handler.closed() => return,
            }
        }
    });
    receiver
}

pub fn router(
    model: impl Into<Arc<str>>,
    jobs: mpsc::Sender<GenerationJob>,
    token_counter: Option<TokenCounter>,
    routes: RouteConfig,
    metrics: Option<MetricsEndpoint>,
) -> Router {
    let state = AppState {
        jobs,
        token_counter,
        model: model.into(),
        next_id: Arc::new(AtomicU64::new(1)),
        routed_dp_size: routes.routed_dp_size,
        enable_priority_scheduling: routes.enable_priority_scheduling,
        max_top_logprobs: routes.max_top_logprobs,
        input_modalities: routes.input_modalities.into(),
        context_length: routes.context_length,
        request_timeout: routes.request_timeout,
    };
    let mut router = Router::new().route("/health", get(openai::health));
    if let Some(metrics) = metrics {
        router = router.route(
            "/metrics",
            get(move |headers: HeaderMap| {
                let metrics = metrics.clone();
                async move { metrics.response(&headers) }
            }),
        );
    }
    if routes.enable_demo {
        router = router.route("/", get(openai::index));
    }
    if routes.enable_openai {
        router = router
            .route("/v1/models", get(openai::models))
            .route("/v1/chat/completions", post(openai::chat_completions))
            .route("/v1/responses", post(openai::responses))
            .route("/v1/responses/input_tokens", post(openai::input_tokens));
    }
    if routes.enable_anthropic {
        router = router
            .route("/v1/messages", post(anthropic::messages))
            .route("/v1/messages/count_tokens", post(anthropic::count_tokens));
    }
    router
        .layer(DefaultBodyLimit::max(32 * 1024 * 1024))
        .with_state(state)
}

/// Stop accepting connections when requested and bound the time spent draining
/// existing HTTP connections (DEFAULT_DRAIN). The hosting runtime may then be
/// dropped even if a client has stopped reading its response.
pub async fn serve_router_with_shutdown(
    listener: tokio::net::TcpListener,
    app: Router,
    shutdown: impl Future<Output = ()>,
) -> std::io::Result<()> {
    serve_router_with_drain(listener, app, async {
        shutdown.await;
        DEFAULT_DRAIN
    })
    .await
}

/// Stop accepting connections when `shutdown` resolves, then let open
/// connections finish for at most the window it resolves with.
pub async fn serve_router_with_drain(
    listener: tokio::net::TcpListener,
    app: Router,
    shutdown: impl Future<Output = Duration>,
) -> std::io::Result<()> {
    let (stop, stopped) = oneshot::channel::<()>();
    let server = axum::serve(listener, app)
        .with_graceful_shutdown(async {
            let _ = stopped.await;
        })
        .into_future();
    tokio::pin!(server);
    tokio::select! {
        result = &mut server => result,
        drain = shutdown => {
            let _ = stop.send(());
            tokio::time::timeout(drain, &mut server)
                .await
                .unwrap_or(Ok(()))
        }
    }
}
