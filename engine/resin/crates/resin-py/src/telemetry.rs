//! Live traffic telemetry: what a serving process records about the requests it serves and its scheduler steps.
//!
//! Schema version 1 (fields, files and privacy rules: `docs/telemetry_schema.md` in the product repository). The
//! serving thread only hands raw observations to a bounded queue; when the queue is full the record is dropped and
//! counted, so recording never blocks serving. Prompts are hashed where they are rendered (the render workers), and
//! a writer thread per stream summarizes, serializes and writes rotating JSON Lines files. Off unless
//! `RESIN_TELEMETRY_DIR` is set. Without content recording no prompt or output token ids, text or client
//! identifiers are written: requests are known by salted hashes only.

use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{
    collections::{HashMap, HashSet, hash_map::RandomState},
    fs::{self, File, OpenOptions},
    hash::{BuildHasher, Hasher},
    io::{self, BufWriter, Write},
    path::{Path, PathBuf},
    sync::{
        Arc,
        atomic::{AtomicU64, Ordering},
        mpsc::{self, RecvTimeoutError, SyncSender},
    },
    thread::{self, JoinHandle},
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};

const VERSION: u32 = 1;
/// Tokens per `prefix_blocks` entry: Mooncake's and aiperf's `hash_ids` block.
const BLOCK_TOKENS: usize = 512;
/// Granularity of `reused_prefix_tokens`; `BLOCK_TOKENS` is a multiple of it.
const REUSE_TOKENS: usize = 64;
/// Prompt sub-block hashes remembered, per generation; two generations are kept (about 40 MB at most).
const SEEN_PER_GENERATION: usize = 1 << 20;
/// Finished requests remembered as possible parents, per generation; two generations (about 10 MB at most).
const TURNS_PER_GENERATION: usize = 1 << 16;
const FLUSH_EVERY: Duration = Duration::from_secs(1);
const SWEEP_EVERY: Duration = Duration::from_secs(60);

pub(crate) fn unix_now() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0.0, |elapsed| elapsed.as_secs_f64())
}

/// Recording settings, read once per serving process from its environment.
#[derive(Clone)]
pub(crate) struct Config {
    pub dir: PathBuf,
    pub settings_id: String,
    pub engine_commit: String,
    pub salt: Vec<u8>,
    pub step_every: u64,
    pub slow_step_ms: f64,
    pub rotate_bytes: u64,
    pub rotate_age: Duration,
    pub queue: usize,
    /// 0: metrics only; 1: also prompt token ids; 2: prompt and output token ids.
    pub content: u8,
    pub content_retention: Duration,
}

impl Config {
    /// The process environment's settings; `None` when recording is off.
    pub fn from_env() -> Option<Self> {
        Self::from_vars(|name| std::env::var(name).ok())
    }

    pub fn from_vars(var: impl Fn(&str) -> Option<String>) -> Option<Self> {
        let set = |name: &str| var(name).filter(|value| !value.is_empty());
        let dir = set("RESIN_TELEMETRY_DIR")?;
        if set("RESIN_TELEMETRY").is_some_and(|on| on == "0") {
            return None;
        }
        let number = |name: &str, default: f64| match set(name) {
            None => default,
            Some(text) => match text.parse::<f64>() {
                Ok(value) if value.is_finite() && value >= 0.0 => value,
                _ => {
                    eprintln!(
                        "[resin-telemetry] ignoring {name}={text:?}: not a non-negative number"
                    );
                    default
                }
            },
        };
        let duration = |seconds: f64| Duration::try_from_secs_f64(seconds).unwrap_or(Duration::MAX);
        Some(Self {
            dir: PathBuf::from(dir),
            settings_id: set("RESIN_SETTINGS_ID").unwrap_or_else(|| "unset".to_owned()),
            engine_commit: set("RESIN_ENGINE_COMMIT").unwrap_or_else(|| "unknown".to_owned()),
            salt: set("RESIN_TELEMETRY_SALT").map_or_else(random_salt, String::into_bytes),
            step_every: (number("RESIN_TELEMETRY_STEP_EVERY", 100.0) as u64).max(1),
            slow_step_ms: number("RESIN_TELEMETRY_SLOW_STEP_MS", 100.0),
            rotate_bytes: (number("RESIN_TELEMETRY_ROTATE_MB", 64.0) * 1024.0 * 1024.0) as u64,
            rotate_age: duration(number("RESIN_TELEMETRY_ROTATE_S", 300.0)),
            queue: (number("RESIN_TELEMETRY_QUEUE", 4096.0) as usize).max(1),
            content: number("RESIN_TELEMETRY_CONTENT", 0.0).min(2.0) as u8,
            content_retention: duration(
                number("RESIN_TELEMETRY_CONTENT_RETENTION_H", 24.0) * 3600.0,
            ),
        })
    }
}

/// 128 random bits from the standard library's per-thread random SipHash keys.
fn random_salt() -> Vec<u8> {
    (0..2u64)
        .flat_map(|index| {
            let mut hasher = RandomState::new().build_hasher();
            hasher.write_u64(index);
            hasher.finish().to_le_bytes()
        })
        .collect()
}

/// SHA-256 keyed by prefixing the salt; values are the digest's first 64 bits.
pub(crate) struct Salted(Sha256);

impl Salted {
    fn new(salt: &[u8]) -> Self {
        Self(Sha256::new_with_prefix(salt))
    }

    fn hash(&self, parts: &[&[u8]]) -> u64 {
        let mut state = self.0.clone();
        for part in parts {
            state.update(part);
        }
        let digest = state.finalize();
        u64::from_be_bytes(
            digest[..8]
                .try_into()
                .expect("a SHA-256 digest has 8 bytes"),
        )
    }

    /// Chained hashes of the prompt's `REUSE_TOKENS` sub-blocks: entry k covers tokens [0, 64 (k + 1)), the last one
    /// possibly partial. Equal entries mean equal prompts up to the end of that sub-block.
    fn chain(&self, tokens: &[u32]) -> Vec<u64> {
        let mut previous = 0u64;
        tokens
            .chunks(REUSE_TOKENS)
            .map(|chunk| {
                previous = self.hash(&[
                    b"block",
                    &previous.to_le_bytes(),
                    bytemuck::cast_slice::<u32, u8>(chunk),
                ]);
                previous
            })
            .collect()
    }
}

/// The chain values at the end of each `BLOCK_TOKENS` block, the last block possibly partial (Mooncake `hash_ids`).
fn prefix_blocks(chain: &[u64]) -> Vec<u64> {
    let per_block = BLOCK_TOKENS / REUSE_TOKENS;
    let mut blocks = chain
        .iter()
        .skip(per_block - 1)
        .step_by(per_block)
        .copied()
        .collect::<Vec<_>>();
    if chain.len() % per_block != 0 {
        blocks.extend(chain.last());
    }
    blocks
}

/// What recording keeps of a rendered prompt: its sub-block hash chain and, only with content recording, its ids.
#[derive(Default)]
pub(crate) struct Prompt {
    chain: Vec<u64>,
    ids: Vec<u32>,
}

/// Prompt hashing for the render workers, sharing the writer's salt.
pub(crate) struct PromptHasher {
    salted: Arc<Salted>,
    keep_ids: bool,
}

impl PromptHasher {
    pub fn prompt(&self, token_ids: &[u32]) -> Prompt {
        Prompt {
            chain: self.salted.chain(token_ids),
            ids: if self.keep_ids {
                token_ids.to_vec()
            } else {
                Vec::new()
            },
        }
    }
}

fn hex(value: u64) -> String {
    format!("{value:016x}")
}

/// Sub-block hashes of earlier prompts: two generations, so memory stays bounded and recent prompts stay known.
#[derive(Default)]
struct Seen {
    current: HashSet<u64>,
    previous: HashSet<u64>,
}

impl Seen {
    /// Leading tokens of a prompt's full sub-blocks that an earlier prompt also started with; then remember them.
    fn reuse(&mut self, full: &[u64]) -> usize {
        let reused = full
            .iter()
            .take_while(|&&hash| self.current.contains(&hash) || self.previous.contains(&hash))
            .count();
        for &hash in full {
            if self.current.len() >= SEEN_PER_GENERATION {
                self.previous = std::mem::take(&mut self.current);
            }
            self.current.insert(hash);
        }
        reused * REUSE_TOKENS
    }
}

/// A finished request that a later one may continue (the next turn of a conversation or an agent loop).
#[derive(Clone, Copy)]
struct Turn {
    request: u64,
    session: u64,
    prompt_tokens: usize,
    finished_at: f64,
    continued: bool,
}

/// Continuable requests, keyed by the hash of the prompt's last full sub-block; two generations, like `Seen`.
#[derive(Default)]
struct Turns {
    current: HashMap<u64, Turn>,
    previous: HashMap<u64, Turn>,
}

impl Turns {
    /// The request this prompt continues: the one with the longest prompt that this prompt starts with (to that
    /// prompt's last full sub-block), that is shorter, finished before this one arrived, and has not been continued
    /// yet. One continuation per request: a conversation or agent loop sends its next turn only after the previous
    /// one, so a second request starting the same way is a different conversation sharing a prefix.
    fn continue_from(
        &mut self,
        full: &[u64],
        prompt_tokens: usize,
        arrived_at: f64,
    ) -> Option<Turn> {
        for hash in full.iter().rev() {
            let [current, previous] = [&mut self.current, &mut self.previous];
            let Some(turn) = current.get_mut(hash).or_else(|| previous.get_mut(hash)) else {
                continue;
            };
            if !turn.continued
                && turn.prompt_tokens < prompt_tokens
                && turn.finished_at <= arrived_at
            {
                turn.continued = true;
                return Some(*turn);
            }
        }
        None
    }

    fn insert(&mut self, last: u64, turn: Turn) {
        if self.current.len() >= TURNS_PER_GENERATION {
            self.previous = std::mem::take(&mut self.current);
        }
        self.current.insert(last, turn);
    }
}

/// Inter-token latency over the tokens after the first. A delivery is `(gap_ms, tokens)`: `tokens` arrived together
/// `gap_ms` after the previous delivery, so each counts `gap_ms / tokens`. Percentiles are nearest-rank.
fn itl_summary(deliveries: &[(f32, u32)]) -> Value {
    let mut tokens = deliveries
        .iter()
        .filter(|(_, count)| *count > 0)
        .map(|&(gap, count)| (f64::from(gap) / f64::from(count), u64::from(count)))
        .collect::<Vec<_>>();
    let total = tokens.iter().map(|(_, count)| count).sum::<u64>();
    if total == 0 {
        return Value::Null;
    }
    let mean = tokens
        .iter()
        .map(|(gap, count)| gap * *count as f64)
        .sum::<f64>()
        / total as f64;
    tokens.sort_by(|a, b| a.0.total_cmp(&b.0));
    let quantile = |q: f64| {
        let rank = ((q * total as f64).ceil() as u64).max(1);
        let mut covered = 0;
        for &(gap, count) in &tokens {
            covered += count;
            if covered >= rank {
                return gap;
            }
        }
        tokens[tokens.len() - 1].0
    };
    json!({
        "mean": mean,
        "p50": quantile(0.5),
        "p90": quantile(0.9),
        "max": tokens[tokens.len() - 1].0,
    })
}

/// A request that has finished, as the serving thread hands it over; the writer derives the record from it.
pub(crate) struct RequestDone {
    /// The server's request id: hashed by the writer, never written.
    pub id: String,
    pub arrived_at: f64,
    pub prompt_tokens: usize,
    /// Prompt hashes (and, only with content recording, ids) from the render worker.
    pub prompt: Prompt,
    pub cached_tokens: usize,
    /// The longest prompt prefix the engine had seen at submission, reusable or not (`cached_tokens` <= it).
    pub shared_prefix_tokens: usize,
    /// Output token ids, kept only with content recording 2.
    pub output: Vec<u32>,
    pub output_tokens: usize,
    pub max_tokens: Option<usize>,
    pub finish_reason: &'static str,
    pub queue_s: f64,
    pub ttft_s: Option<f64>,
    pub e2e_s: f64,
    /// Token deliveries after the first token, `(gap_ms, tokens)` (see `itl_summary`).
    pub deliveries: Vec<(f32, u32)>,
    pub in_flight_at_arrival: usize,
}

/// What one engine step planned and how long it took; kept by the engine for the step's caller.
#[derive(Clone, Copy, Debug)]
pub(crate) struct StepTiming {
    pub started: Instant,
    pub elapsed: Duration,
    pub plan: Option<PlanShape>,
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct PlanShape {
    pub prefill: bool,
    pub rows: usize,
    pub tokens: usize,
}

/// A sampled scheduler step.
pub(crate) struct StepDone {
    pub step: u64,
    pub timing: StepTiming,
    pub waiting: usize,
    pub running: usize,
    pub sampled: &'static str,
}

/// A writer thread's side of a stream: what it does with each record, periodically, and at the end.
pub(crate) trait Sink: Send + 'static {
    type Item: Send + 'static;
    fn write(&mut self, item: Self::Item, dropped: u64);
    fn tick(&mut self, dropped: u64);
    fn close(&mut self, dropped: u64);
}

/// The serving thread's side of a stream: a bounded queue to one writer thread. Dropping it lets the writer finish
/// the queue, close its files, and waits for that.
pub(crate) struct Queue<T> {
    sender: Option<SyncSender<T>>,
    dropped: Arc<AtomicU64>,
    writer: Option<JoinHandle<()>>,
}

impl<T: Send + 'static> Queue<T> {
    pub fn spawn<S: Sink<Item = T>>(name: &str, capacity: usize, mut sink: S) -> io::Result<Self> {
        let (sender, receiver) = mpsc::sync_channel::<T>(capacity);
        let dropped = Arc::new(AtomicU64::new(0));
        let counted = dropped.clone();
        let writer = thread::Builder::new()
            .name(name.to_owned())
            .spawn(move || {
                let mut ticked = Instant::now();
                loop {
                    match receiver.recv_timeout(FLUSH_EVERY) {
                        Ok(item) => sink.write(item, counted.load(Ordering::Relaxed)),
                        Err(RecvTimeoutError::Timeout) => {}
                        Err(RecvTimeoutError::Disconnected) => break,
                    }
                    if ticked.elapsed() >= FLUSH_EVERY {
                        sink.tick(counted.load(Ordering::Relaxed));
                        ticked = Instant::now();
                    }
                }
                sink.close(counted.load(Ordering::Relaxed));
            })?;
        Ok(Self {
            sender: Some(sender),
            dropped,
            writer: Some(writer),
        })
    }

    /// Never blocks: a full queue (or a writer that has stopped) drops the item and counts it.
    pub fn push(&self, item: T) {
        let sent = self
            .sender
            .as_ref()
            .is_some_and(|sender| sender.try_send(item).is_ok());
        if !sent {
            self.dropped.fetch_add(1, Ordering::Relaxed);
        }
    }

    #[cfg(test)]
    pub fn dropped(&self) -> u64 {
        self.dropped.load(Ordering::Relaxed)
    }
}

impl<T> Drop for Queue<T> {
    fn drop(&mut self) {
        self.sender.take();
        if let Some(writer) = self.writer.take() {
            let _ = writer.join();
        }
    }
}

/// Numbered JSON Lines files of one stream: `<folder>/<prefix>-<seq>.jsonl`, written as `.jsonl.part` until closed.
/// Each file opens with a header line and, closed cleanly, ends with a footer line.
struct Series {
    folder: PathBuf,
    stream: &'static str,
    prefix: String,
    header: Value,
    rotate_bytes: u64,
    rotate_age: Duration,
    next: u64,
    open: Option<OpenFile>,
    failed: bool,
}

struct OpenFile {
    writer: BufWriter<File>,
    name: String,
    opened: Instant,
    bytes: u64,
    records: u64,
}

fn json_line(value: &Value) -> Vec<u8> {
    let mut line = value.to_string().into_bytes();
    line.push(b'\n');
    line
}

impl Series {
    /// `writer` names this recorder's files apart from other processes' (containers can share pids).
    fn new(config: &Config, stream: &'static str, writer: &str, header: &Value) -> Self {
        let mut header = header.clone();
        header["stream"] = json!(stream);
        Self {
            folder: config.dir.join(stream),
            stream,
            prefix: format!("{stream}-{writer}"),
            header,
            rotate_bytes: config.rotate_bytes,
            rotate_age: config.rotate_age,
            next: 0,
            open: None,
            failed: false,
        }
    }

    /// Write one record; returns the (closed) name of the file it went to.
    fn write(&mut self, record: &Value, dropped: u64) -> io::Result<String> {
        self.rotate_if_due(dropped)?;
        if self.open.is_none() {
            self.open_next(dropped)?;
        }
        let file = self.open.as_mut().expect("an open file");
        let line = json_line(record);
        file.writer.write_all(&line)?;
        file.bytes += line.len() as u64;
        file.records += 1;
        Ok(file.name.clone())
    }

    fn open_next(&mut self, dropped: u64) -> io::Result<()> {
        fs::create_dir_all(&self.folder)?;
        let name = format!("{}-{}.jsonl", self.prefix, self.next);
        self.next += 1;
        let file = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(self.folder.join(format!("{name}.part")))?;
        let mut writer = BufWriter::new(file);
        let mut header = self.header.clone();
        header["started_at"] = json!(unix_now());
        header["dropped_total"] = json!(dropped);
        let line = json_line(&header);
        writer.write_all(&line)?;
        self.open = Some(OpenFile {
            writer,
            name,
            opened: Instant::now(),
            bytes: line.len() as u64,
            records: 0,
        });
        Ok(())
    }

    fn rotate_if_due(&mut self, dropped: u64) -> io::Result<()> {
        let due = self.open.as_ref().is_some_and(|file| {
            file.bytes >= self.rotate_bytes || file.opened.elapsed() >= self.rotate_age
        });
        if due { self.close(dropped) } else { Ok(()) }
    }

    fn flush(&mut self) -> io::Result<()> {
        self.open
            .as_mut()
            .map_or(Ok(()), |file| file.writer.flush())
    }

    fn close(&mut self, dropped: u64) -> io::Result<()> {
        let Some(mut file) = self.open.take() else {
            return Ok(());
        };
        file.writer.write_all(&json_line(&json!({
            "kind": "footer", "v": VERSION, "stream": self.stream, "closed_at": unix_now(),
            "records": file.records, "dropped_total": dropped,
        })))?;
        file.writer.flush()?;
        drop(file.writer);
        fs::rename(
            self.folder.join(format!("{}.part", file.name)),
            self.folder.join(&file.name),
        )
    }

    /// Report the first failure of this series; later ones only count as dropped records.
    fn failed(&mut self, error: &io::Error) {
        if !self.failed {
            self.failed = true;
            eprintln!(
                "[resin-telemetry] writing {} failed: {error}",
                self.folder.display()
            );
        }
    }
}

/// Requests (and, with content recording, their content) of one serving replica.
struct RequestSink {
    salted: Arc<Salted>,
    seen: Seen,
    turns: Turns,
    settings_id: String,
    engine_commit: String,
    replica: usize,
    requests: Series,
    content: Option<Series>,
    keep_output: bool,
    retention: Duration,
    swept: Instant,
    failures: u64,
}

impl RequestSink {
    fn record(&mut self, done: RequestDone, dropped: u64) -> io::Result<()> {
        let chain = &done.prompt.chain;
        let full = &chain[..(done.prompt_tokens / REUSE_TOKENS).min(chain.len())];
        let reused = self.seen.reuse(full);
        let request = self.salted.hash(&[b"request", done.id.as_bytes()]);
        let parent = self
            .turns
            .continue_from(full, done.prompt_tokens, done.arrived_at);
        let session = parent.map_or(request, |turn| turn.session);
        // Only a prompt with a full sub-block no earlier prompt had can be continued: a short first turn that ends
        // inside a shared system prompt would otherwise take the place of the conversation that started it.
        let new_content = reused < full.len() * REUSE_TOKENS;
        if let Some(&last) = full.last().filter(|_| new_content) {
            self.turns.insert(
                last,
                Turn {
                    request,
                    session,
                    prompt_tokens: done.prompt_tokens,
                    finished_at: done.arrived_at + done.e2e_s,
                    continued: false,
                },
            );
        }
        let request_hash = hex(request);
        let mut record = json!({
            "kind": "request", "v": VERSION, "settings_id": self.settings_id,
            "engine_commit": self.engine_commit, "replica": self.replica, "request_hash": request_hash,
            "session_hash": hex(session), "parent_hash": parent.map(|turn| hex(turn.request)),
            "arrived_at": done.arrived_at, "prompt_tokens": done.prompt_tokens,
            "cached_tokens": done.cached_tokens, "shared_prefix_tokens": done.shared_prefix_tokens,
            "reused_prefix_tokens": reused,
            "prefix_blocks": prefix_blocks(chain).into_iter().map(hex).collect::<Vec<_>>(),
            "output_tokens": done.output_tokens, "max_tokens": done.max_tokens,
            "finish_reason": done.finish_reason, "queue_s": done.queue_s, "ttft_s": done.ttft_s,
            "e2e_s": done.e2e_s, "itl_ms": itl_summary(&done.deliveries),
            "in_flight_at_arrival": done.in_flight_at_arrival,
        });
        if let Some(content) = &mut self.content {
            let mut item = json!({
                "kind": "content", "v": VERSION, "request_hash": request_hash,
                "arrived_at": done.arrived_at, "prompt_token_ids": done.prompt.ids,
            });
            if self.keep_output {
                item["output_token_ids"] = json!(done.output);
            }
            match content.write(&item, dropped) {
                Ok(name) => record["content_ref"] = json!(format!("content/{name}")),
                Err(error) => {
                    content.failed(&error);
                    self.failures += 1;
                }
            }
        }
        self.requests.write(&record, dropped)?;
        Ok(())
    }

    /// Remove content files older than the retention, including ones a killed process left open.
    fn sweep_content(&mut self) {
        let Some(content) = &self.content else {
            return;
        };
        let Ok(entries) = fs::read_dir(&content.folder) else {
            return;
        };
        for entry in entries.flatten() {
            let name = entry.file_name().to_string_lossy().into_owned();
            // A killed process leaves its open file as `.part`; a live one closes its own within `rotate_age`.
            let keep_for = if name.ends_with(".jsonl.part") {
                self.retention.saturating_add(content.rotate_age)
            } else {
                self.retention
            };
            let content_file = name.starts_with("content-")
                && (name.ends_with(".jsonl") || name.ends_with(".jsonl.part"));
            let expired = entry
                .metadata()
                .and_then(|metadata| metadata.modified())
                .is_ok_and(|modified| modified.elapsed().is_ok_and(|age| age > keep_for));
            if content_file && expired {
                let _ = fs::remove_file(entry.path());
            }
        }
    }

    fn series(&mut self) -> impl Iterator<Item = &mut Series> {
        std::iter::once(&mut self.requests).chain(self.content.as_mut())
    }
}

impl Sink for RequestSink {
    type Item = RequestDone;

    fn write(&mut self, done: RequestDone, dropped: u64) {
        let dropped = dropped + self.failures;
        if let Err(error) = self.record(done, dropped) {
            self.requests.failed(&error);
            self.failures += 1;
        }
    }

    fn tick(&mut self, dropped: u64) {
        let dropped = dropped + self.failures;
        for series in self.series() {
            if let Err(error) = series.flush().and_then(|()| series.rotate_if_due(dropped)) {
                series.failed(&error);
            }
        }
        if self.swept.elapsed() >= SWEEP_EVERY {
            self.sweep_content();
            self.swept = Instant::now();
        }
    }

    fn close(&mut self, dropped: u64) {
        let dropped = dropped + self.failures;
        for series in self.series() {
            if let Err(error) = series.close(dropped) {
                series.failed(&error);
            }
        }
    }
}

/// Sampled scheduler steps of one serving replica.
struct StepSink {
    settings_id: String,
    replica: usize,
    steps: Series,
    failures: u64,
}

impl Sink for StepSink {
    type Item = StepDone;

    fn write(&mut self, done: StepDone, dropped: u64) {
        let timing = done.timing;
        let plan = timing.plan;
        let (phase, prefill_tokens, decode_rows, decode_tokens) = match plan {
            None => ("idle", 0, 0, 0),
            Some(plan) if plan.prefill => ("prefill", plan.tokens, 0, 0),
            Some(plan) => ("decode", 0, plan.rows, plan.tokens),
        };
        let record = json!({
            "kind": "step", "v": VERSION, "settings_id": self.settings_id, "replica": self.replica,
            "step": done.step,
            "t": unix_now() - timing.started.elapsed().as_secs_f64(),
            "step_ms": timing.elapsed.as_secs_f64() * 1000.0, "phase": phase,
            "prefill_tokens": prefill_tokens, "decode_rows": decode_rows, "decode_tokens": decode_tokens,
            "waiting": done.waiting, "running": done.running, "sampled": done.sampled,
        });
        if let Err(error) = self.steps.write(&record, dropped + self.failures) {
            self.steps.failed(&error);
            self.failures += 1;
        }
    }

    fn tick(&mut self, dropped: u64) {
        let dropped = dropped + self.failures;
        if let Err(error) = self
            .steps
            .flush()
            .and_then(|()| self.steps.rotate_if_due(dropped))
        {
            self.steps.failed(&error);
        }
    }

    fn close(&mut self, dropped: u64) {
        if let Err(error) = self.steps.close(dropped + self.failures) {
            self.steps.failed(&error);
        }
    }
}

/// The writer-side sinks of one serving replica.
fn sinks(config: &Config, model: &str, replica: usize) -> (RequestSink, StepSink) {
    let salted = Arc::new(Salted::new(&config.salt));
    let writer = format!(
        "{}-r{replica}-p{}-{:08x}",
        unix_now() as u64,
        std::process::id(),
        RandomState::new().build_hasher().finish() as u32
    );
    let header = json!({
        "kind": "header", "v": VERSION, "settings_id": config.settings_id,
        "engine_commit": config.engine_commit, "model": model, "replica": replica,
        "pid": std::process::id(), "hash_scope": hex(salted.hash(&[b"scope"])),
        "block_tokens": BLOCK_TOKENS, "step_every": config.step_every,
        "slow_step_ms": config.slow_step_ms, "content": config.content,
    });
    let requests = RequestSink {
        salted,
        seen: Seen::default(),
        turns: Turns::default(),
        settings_id: config.settings_id.clone(),
        engine_commit: config.engine_commit.clone(),
        replica,
        requests: Series::new(config, "requests", &writer, &header),
        content: (config.content > 0).then(|| Series::new(config, "content", &writer, &header)),
        keep_output: config.content >= 2,
        retention: config.content_retention,
        swept: Instant::now(),
        failures: 0,
    };
    let steps = StepSink {
        settings_id: config.settings_id.clone(),
        replica,
        steps: Series::new(config, "steps", &writer, &header),
        failures: 0,
    };
    (requests, steps)
}

/// One serving replica's recorder, owned by its HTTP session.
pub(crate) struct Telemetry {
    hasher: Arc<PromptHasher>,
    step_every: u64,
    slow_step_ms: f64,
    content: u8,
    steps_seen: u64,
    requests: Queue<RequestDone>,
    steps: Queue<StepDone>,
}

impl Telemetry {
    /// Start recording when the environment turns it on. Never fails serving: a recorder that cannot start is
    /// reported and left off.
    pub fn from_env(model: &str, replica: usize) -> Option<Self> {
        let config = Config::from_env()?;
        Self::start(&config, model, replica)
            .inspect_err(|error| eprintln!("[resin-telemetry] not recording: {error}"))
            .ok()
    }

    pub fn start(config: &Config, model: &str, replica: usize) -> io::Result<Self> {
        let (requests, steps) = sinks(config, model, replica);
        let hasher = Arc::new(PromptHasher {
            salted: requests.salted.clone(),
            keep_ids: config.content > 0,
        });
        Ok(Self {
            hasher,
            step_every: config.step_every,
            slow_step_ms: config.slow_step_ms,
            content: config.content,
            steps_seen: 0,
            requests: Queue::spawn("resin-telemetry-requests", config.queue, requests)?,
            steps: Queue::spawn("resin-telemetry-steps", config.queue, steps)?,
        })
    }

    /// For the render workers: they hash each prompt where it is rendered.
    pub fn prompt_hasher(&self) -> Arc<PromptHasher> {
        self.hasher.clone()
    }

    /// Whether the session keeps output token ids (content recording 2).
    pub fn keeps_output(&self) -> bool {
        self.content >= 2
    }

    pub fn finished(&self, done: RequestDone) {
        self.requests.push(done);
    }

    /// Count one engine step; record it when it is every Nth or slow. `counts` gives (waiting, running) and is only
    /// called for recorded steps.
    pub fn step(&mut self, timing: StepTiming, counts: impl FnOnce() -> (usize, usize)) {
        let step = self.steps_seen;
        self.steps_seen += 1;
        let sampled = if step % self.step_every == 0 {
            "every"
        } else if timing.elapsed.as_secs_f64() * 1000.0 >= self.slow_step_ms {
            "slow"
        } else {
            return;
        };
        let (waiting, running) = counts();
        self.steps.push(StepDone {
            step,
            timing,
            waiting,
            running,
            sampled,
        });
    }
}

/// An append-only JSON Lines file written by a writer thread (the diagnostic `RESIN_REQUEST_LOG`).
pub(crate) fn append_log(path: &Path, capacity: usize) -> io::Result<Queue<Value>> {
    struct AppendSink(BufWriter<File>);

    impl Sink for AppendSink {
        type Item = Value;

        fn write(&mut self, item: Value, _dropped: u64) {
            let _ = self.0.write_all(&json_line(&item));
        }

        fn tick(&mut self, _dropped: u64) {
            let _ = self.0.flush();
        }

        fn close(&mut self, _dropped: u64) {
            let _ = self.0.flush();
        }
    }

    let file = OpenOptions::new().create(true).append(true).open(path)?;
    Queue::spawn(
        "resin-request-log",
        capacity,
        AppendSink(BufWriter::new(file)),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::{Mutex, mpsc::Sender};

    fn scratch(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "resin-telemetry-{name}-{}-{}",
            std::process::id(),
            RandomState::new().build_hasher().finish()
        ));
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn config(dir: &Path, vars: &[(&str, &str)]) -> Config {
        let mut all = vec![
            ("RESIN_TELEMETRY_DIR", dir.to_str().unwrap()),
            ("RESIN_SETTINGS_ID", "settings-7"),
        ];
        all.extend_from_slice(vars);
        Config::from_vars(|name| {
            all.iter()
                .rev()
                .find(|(key, _)| *key == name)
                .map(|(_, value)| (*value).to_owned())
        })
        .expect("recording on")
    }

    fn done(id: &str, prompt: Vec<u32>, output_tokens: usize) -> RequestDone {
        let hasher = PromptHasher {
            salted: Arc::new(Salted::new(b"test salt")),
            keep_ids: true,
        };
        RequestDone {
            id: id.to_owned(),
            arrived_at: 1_700_000_000.0,
            prompt_tokens: prompt.len(),
            prompt: hasher.prompt(&prompt),
            cached_tokens: 0,
            shared_prefix_tokens: 0,
            output: vec![9; output_tokens],
            output_tokens,
            max_tokens: Some(16),
            finish_reason: "length",
            queue_s: 0.001,
            ttft_s: Some(0.01),
            e2e_s: 0.05,
            deliveries: vec![(2.0, 1); output_tokens.saturating_sub(1)],
            in_flight_at_arrival: 3,
        }
    }

    fn lines(dir: &Path, stream: &str) -> Vec<(String, Vec<Value>)> {
        let mut files = fs::read_dir(dir.join(stream))
            .map(|entries| {
                entries
                    .flatten()
                    .map(|entry| entry.path())
                    .collect::<Vec<_>>()
            })
            .unwrap_or_default();
        files.sort();
        files
            .into_iter()
            .map(|path| {
                let text = fs::read_to_string(&path).unwrap();
                let name = path.file_name().unwrap().to_string_lossy().into_owned();
                (
                    name,
                    text.lines()
                        .map(|line| serde_json::from_str(line).unwrap())
                        .collect(),
                )
            })
            .collect()
    }

    #[test]
    fn config_is_off_without_a_folder_or_when_disabled() {
        assert!(Config::from_vars(|_| None).is_none());
        let off = [("RESIN_TELEMETRY_DIR", "/tmp/x"), ("RESIN_TELEMETRY", "0")];
        assert!(
            Config::from_vars(|name| off
                .iter()
                .find(|(key, _)| *key == name)
                .map(|(_, v)| (*v).to_owned()))
            .is_none()
        );
        let dir = scratch("config");
        let config = config(
            &dir,
            &[
                ("RESIN_TELEMETRY_STEP_EVERY", "-3"),
                ("RESIN_TELEMETRY_CONTENT", "7"),
            ],
        );
        assert_eq!(
            config.step_every, 100,
            "invalid values fall back to the default"
        );
        assert_eq!(config.content, 2);
        assert_eq!(config.settings_id, "settings-7");
        assert_eq!(config.engine_commit, "unknown");
    }

    #[test]
    fn prefix_blocks_follow_mooncake_block_boundaries() {
        let salted = Salted::new(b"salt");
        for (tokens, blocks) in [
            (1, 1),
            (511, 1),
            (512, 1),
            (513, 2),
            (1000, 2),
            (1024, 2),
            (1030, 3),
        ] {
            let prompt = (0..tokens as u32).collect::<Vec<_>>();
            assert_eq!(
                prefix_blocks(&salted.chain(&prompt)).len(),
                blocks,
                "{tokens} tokens"
            );
        }
        let a = (0..1500u32).collect::<Vec<_>>();
        let mut b = a.clone();
        b[1100] = 0;
        let (a, b) = (
            prefix_blocks(&salted.chain(&a)),
            prefix_blocks(&salted.chain(&b)),
        );
        assert_eq!(a[..2], b[..2], "shared prefix up to token 1024");
        assert_ne!(a[2], b[2]);
        let other = Salted::new(b"other salt");
        assert_ne!(
            prefix_blocks(&other.chain(&(0..1500u32).collect::<Vec<_>>()))[0],
            a[0]
        );
    }

    #[test]
    fn reuse_counts_whole_sub_blocks_seen_before() {
        let salted = Salted::new(b"salt");
        let mut seen = Seen::default();
        let full =
            |tokens: &[u32]| salted.chain(&tokens[..tokens.len() / REUSE_TOKENS * REUSE_TOKENS]);
        let first = (0..1000u32).collect::<Vec<_>>();
        assert_eq!(seen.reuse(&full(&first)), 0);
        let mut second = (0..700u32).collect::<Vec<_>>();
        second.extend(5000..5300u32);
        assert_eq!(seen.reuse(&full(&second)), 640);
        assert_eq!(seen.reuse(&full(&first)), 960);
    }

    #[test]
    fn turns_join_the_session_they_continue_and_shared_prefixes_do_not() {
        let dir = scratch("sessions");
        let config = config(&dir, &[]);
        let (mut sink, _) = sinks(&config, "test-model", 0);
        let system = (0..3000u32).collect::<Vec<_>>();
        let turn = |history: &[u32], new: std::ops::Range<u32>| {
            let mut prompt = history.to_vec();
            prompt.extend(new);
            prompt
        };
        let mut arrive = 0.0;
        let mut send = |sink: &mut RequestSink, id: &str, prompt: &[u32]| {
            let mut request = done(id, prompt.to_vec(), 4);
            arrive += 10.0;
            request.arrived_at = arrive;
            sink.write(request, 0);
        };
        // Three conversations share a 3000-token system prompt. The first turn of `a` adds 5 tokens, so its last
        // full sub-block lies inside the shared prompt.
        let a1 = turn(&system, 10_000..10_005);
        let b1 = turn(&system, 20_000..20_400);
        let a2 = turn(&a1, 30_000..30_500);
        let b2 = turn(&b1, 40_000..40_200);
        let c1 = turn(&system, 50_000..50_300);
        let a3 = turn(&a2, 60_000..60_100);
        let b2_again = b2.clone();
        for (id, prompt) in [
            ("a1", &a1),
            ("b1", &b1),
            ("a2", &a2),
            ("b2", &b2),
            ("c1", &c1),
            ("a3", &a3),
            ("b2-again", &b2_again),
        ] {
            send(&mut sink, id, prompt);
        }
        sink.close(0);
        let records = lines(&dir, "requests").remove(0).1;
        let by_id = |index: usize| &records[index + 1];
        let hash = |index: usize| by_id(index)["request_hash"].clone();
        let session = |index: usize| by_id(index)["session_hash"].clone();
        let parent = |index: usize| by_id(index)["parent_hash"].clone();
        assert_eq!(parent(0), Value::Null);
        assert_eq!(session(0), hash(0));
        // b1 matches a1's prefix (a1 ends inside the shared prompt's sub-blocks): it is adopted once, by b1 ...
        assert_eq!(
            parent(1),
            hash(0),
            "the known limit: a short first turn inside a shared prefix"
        );
        // ... so a2 cannot continue a1 and starts its own session; later turns link correctly.
        assert_eq!(parent(2), Value::Null);
        assert_eq!(parent(3), hash(1));
        assert_eq!(
            parent(4),
            Value::Null,
            "c1 shares only the system prompt with earlier conversations"
        );
        assert_eq!(session(4), hash(4));
        assert_eq!(parent(5), hash(2));
        assert_eq!(session(5), session(2));
        assert_eq!(
            parent(6),
            Value::Null,
            "an identical prompt is not a continuation"
        );
    }

    #[test]
    fn itl_summary_spreads_a_step_over_its_tokens() {
        assert_eq!(itl_summary(&[]), Value::Null);
        let summary = itl_summary(&[(0.0, 1), (10.0, 1), (30.0, 3), (40.0, 1)]);
        // per token: 0, 10, 10, 10, 10, 40
        assert_eq!(summary["mean"], json!(80.0 / 6.0));
        assert_eq!(summary["p50"], json!(10.0));
        assert_eq!(summary["p90"], json!(40.0));
        assert_eq!(summary["max"], json!(40.0));
    }

    #[test]
    fn records_hold_hashes_and_counts_but_no_ids_or_tokens() {
        let dir = scratch("private");
        let config = config(&dir, &[]);
        let telemetry = Telemetry::start(&config, "test-model", 0).unwrap();
        telemetry.finished(done("chatcmpl-secret-id", vec![987_654_321; 700], 4));
        drop(telemetry);
        let files = lines(&dir, "requests");
        assert_eq!(files.len(), 1);
        let (name, records) = &files[0];
        assert!(name.ends_with(".jsonl"), "closed on shutdown: {name}");
        assert_eq!(records[0]["kind"], "header");
        assert_eq!(records[2]["kind"], "footer");
        assert_eq!(records[2]["records"], 1);
        let record = &records[1];
        assert_eq!(record["settings_id"], "settings-7");
        assert_eq!(record["prompt_tokens"], 700);
        assert_eq!(record["prefix_blocks"].as_array().unwrap().len(), 2);
        assert_eq!(record["itl_ms"]["mean"], json!(2.0));
        assert!(record.get("content_ref").is_none());
        let text = fs::read_to_string(dir.join("requests").join(name)).unwrap();
        assert!(!text.contains("secret"));
        assert!(!text.contains("987654321"));
        assert!(!dir.join("content").exists());
    }

    #[test]
    fn content_goes_to_its_own_folder_and_the_record_points_at_it() {
        let dir = scratch("content");
        let config = config(&dir, &[("RESIN_TELEMETRY_CONTENT", "2")]);
        let telemetry = Telemetry::start(&config, "test-model", 1).unwrap();
        telemetry.finished(done("a", vec![11, 12, 13], 2));
        drop(telemetry);
        let requests = lines(&dir, "requests");
        let request = &requests[0].1[1];
        let contents = lines(&dir, "content");
        let (name, content) = &contents[0];
        assert_eq!(request["content_ref"], json!(format!("content/{name}")));
        assert_eq!(content[1]["request_hash"], request["request_hash"]);
        assert_eq!(content[1]["prompt_token_ids"], json!([11, 12, 13]));
        assert_eq!(content[1]["output_token_ids"], json!([9, 9]));
    }

    #[test]
    fn files_rotate_by_size_and_every_closed_file_is_complete() {
        let dir = scratch("rotate");
        let mut config = config(&dir, &[]);
        config.rotate_bytes = 1;
        let telemetry = Telemetry::start(&config, "test-model", 0).unwrap();
        for index in 0..3 {
            telemetry.finished(done(&format!("r{index}"), vec![1; 10], 1));
        }
        drop(telemetry);
        let files = lines(&dir, "requests");
        assert_eq!(files.len(), 3);
        for (index, (name, records)) in files.iter().enumerate() {
            assert!(name.ends_with(&format!("-{index}.jsonl")), "{name}");
            let kinds = records
                .iter()
                .map(|record| record["kind"].as_str().unwrap())
                .collect::<Vec<_>>();
            assert_eq!(kinds, ["header", "request", "footer"]);
        }
    }

    /// A sink that holds the writer until released, so the queue fills.
    struct Held {
        started: Sender<()>,
        release: Arc<Mutex<()>>,
        written: Arc<AtomicU64>,
    }

    impl Sink for Held {
        type Item = u32;
        fn write(&mut self, _item: u32, _dropped: u64) {
            let _ = self.started.send(());
            let _guard = self.release.lock().unwrap();
            self.written.fetch_add(1, Ordering::Relaxed);
        }
        fn tick(&mut self, _dropped: u64) {}
        fn close(&mut self, _dropped: u64) {}
    }

    #[test]
    fn a_full_queue_drops_and_counts_without_blocking() {
        let (started, writing) = mpsc::channel();
        let release = Arc::new(Mutex::new(()));
        let written = Arc::new(AtomicU64::new(0));
        let held = release.lock().unwrap();
        let queue = Queue::spawn(
            "test",
            2,
            Held {
                started,
                release: release.clone(),
                written: written.clone(),
            },
        )
        .unwrap();
        queue.push(0);
        writing.recv().unwrap(); // the writer holds item 0
        let begin = Instant::now();
        for item in 1..=10 {
            queue.push(item);
        }
        assert!(
            begin.elapsed() < Duration::from_millis(100),
            "push must not wait for the writer"
        );
        assert_eq!(queue.dropped(), 8, "two fit in the queue");
        drop(held);
        drop(queue);
        assert_eq!(written.load(Ordering::Relaxed), 3);
    }

    #[test]
    fn steps_are_sampled_every_nth_and_when_slow() {
        let dir = scratch("steps");
        let config = config(
            &dir,
            &[
                ("RESIN_TELEMETRY_STEP_EVERY", "4"),
                ("RESIN_TELEMETRY_SLOW_STEP_MS", "50"),
            ],
        );
        let mut telemetry = Telemetry::start(&config, "test-model", 0).unwrap();
        for step in 0..10u64 {
            let elapsed = Duration::from_millis(if step == 5 { 80 } else { 5 });
            let plan = Some(PlanShape {
                prefill: step == 5,
                rows: 3,
                tokens: if step == 5 { 2048 } else { 6 },
            });
            telemetry.step(
                StepTiming {
                    started: Instant::now(),
                    elapsed,
                    plan,
                },
                || (2, 3),
            );
        }
        drop(telemetry);
        let records = lines(&dir, "steps").remove(0).1;
        let steps = &records[1..records.len() - 1];
        let picked = steps
            .iter()
            .map(|record| (record["step"].as_u64().unwrap(), record["sampled"].clone()))
            .collect::<Vec<_>>();
        assert_eq!(
            picked,
            [
                (0, json!("every")),
                (4, json!("every")),
                (5, json!("slow")),
                (8, json!("every"))
            ]
        );
        assert_eq!(steps[2]["phase"], "prefill");
        assert_eq!(steps[2]["prefill_tokens"], 2048);
        assert_eq!(steps[0]["decode_rows"], 3);
        assert_eq!(steps[0]["decode_tokens"], 6);
        assert_eq!(steps[0]["waiting"], 2);
    }

    #[test]
    fn content_retention_removes_only_old_closed_files() {
        let dir = scratch("retention");
        let mut config = config(&dir, &[("RESIN_TELEMETRY_CONTENT", "1")]);
        config.content_retention = Duration::ZERO;
        let (mut sink, _) = sinks(&config, "test-model", 0);
        sink.write(done("old", vec![1], 1), 0);
        sink.close(0);
        sink.write(done("open", vec![1], 1), 0);
        thread::sleep(Duration::from_millis(50));
        sink.sweep_content();
        let names = fs::read_dir(dir.join("content"))
            .unwrap()
            .flatten()
            .map(|entry| entry.file_name().to_string_lossy().into_owned())
            .collect::<Vec<_>>();
        assert_eq!(names.len(), 1, "{names:?}");
        assert!(
            names[0].ends_with(".jsonl.part"),
            "the open file stays: {names:?}"
        );
        let content = sink.content.as_mut().unwrap();
        content.rotate_age = Duration::ZERO;
        let left_by_a_killed_process = content.folder.join("content-0-r0-p1-00000000-0.jsonl.part");
        fs::write(&left_by_a_killed_process, "{}").unwrap();
        thread::sleep(Duration::from_millis(50));
        sink.sweep_content();
        assert!(!left_by_a_killed_process.exists());
        assert_eq!(
            lines(&dir, "requests").len(),
            2,
            "metrics records are not subject to content retention"
        );
    }

    /// CPU cost per record on each thread that records:
    /// `cargo test --release -p resin-py --lib telemetry::tests::overhead -- --ignored --nocapture`
    #[test]
    #[ignore]
    fn overhead() {
        let dir = scratch("overhead");
        let mut config = config(&dir, &[]);
        config.queue = 1 << 20;
        let per = |elapsed: Duration, count: usize| elapsed.as_secs_f64() * 1e6 / count as f64;
        for (prompt_tokens, rounds) in [(2_000usize, 20_000usize), (142_000, 300)] {
            let token_ids = (0..prompt_tokens as u32).collect::<Vec<_>>();
            let telemetry = Telemetry::start(&config, "bench", 0).unwrap();
            // Render worker: hashing the prompt it has just rendered.
            let hasher = telemetry.prompt_hasher();
            let begin = Instant::now();
            let prompts = (0..rounds)
                .map(|_| hasher.prompt(&token_ids))
                .collect::<Vec<_>>();
            let render = begin.elapsed();
            // Serving thread: per-token delivery tracking is a push per step; at the finish, the hand-off.
            let requests = prompts
                .into_iter()
                .enumerate()
                .map(|(index, prompt)| {
                    let mut request = done(&format!("chatcmpl-{index}"), Vec::new(), 444);
                    request.prompt_tokens = prompt_tokens;
                    request.prompt = prompt;
                    request.output = Vec::new();
                    request
                })
                .collect::<Vec<_>>();
            let begin = Instant::now();
            for request in requests {
                telemetry.finished(request);
            }
            let serving = begin.elapsed();
            drop(telemetry);
            // Writer thread: reuse lookup, ITL summary, serialization and the file write, measured synchronously.
            let (mut sink, _) = sinks(&config, "bench", 1);
            let requests = (0..rounds)
                .map(|index| {
                    let mut request = done(&format!("chatcmpl-{index}"), Vec::new(), 444);
                    request.prompt_tokens = prompt_tokens;
                    request.prompt = hasher.prompt(&token_ids);
                    request
                })
                .collect::<Vec<_>>();
            let begin = Instant::now();
            for request in requests {
                sink.write(request, 0);
            }
            let writer = begin.elapsed();
            sink.close(0);
            println!(
                "request, {prompt_tokens}-token prompt, 444 output tokens: render worker {:.1} us, serving thread \
                 {:.2} us, writer thread {:.1} us",
                per(render, rounds),
                per(serving, rounds),
                per(writer, rounds)
            );
        }
        let rounds = 1_000_000usize;
        let plan = Some(PlanShape {
            prefill: false,
            rows: 64,
            tokens: 256,
        });
        let mut telemetry = Telemetry::start(&config, "bench", 0).unwrap();
        let begin = Instant::now();
        for _ in 0..rounds {
            let timing = StepTiming {
                started: Instant::now(),
                elapsed: Duration::from_millis(20),
                plan,
            };
            telemetry.step(timing, || (5, 64));
        }
        let serving = begin.elapsed();
        drop(telemetry);
        let (_, mut sink) = sinks(&config, "bench", 1);
        let recorded = 100_000usize;
        let begin = Instant::now();
        for step in 0..recorded as u64 {
            let timing = StepTiming {
                started: Instant::now(),
                elapsed: Duration::from_millis(20),
                plan,
            };
            sink.write(
                StepDone {
                    step,
                    timing,
                    waiting: 5,
                    running: 64,
                    sampled: "every",
                },
                0,
            );
        }
        let writer = begin.elapsed();
        sink.close(0);
        println!(
            "step: serving thread {:.3} us per step (every 100th recorded), writer thread {:.2} us per recorded step",
            per(serving, rounds),
            per(writer, recorded)
        );
    }
}
