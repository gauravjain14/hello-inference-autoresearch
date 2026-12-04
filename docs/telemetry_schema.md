# Live traffic telemetry, schema version 1

The Resin HTTP server records the traffic it serves, so the product can profile a deployed engine, notice when its
traffic changes, and replay a window of it through the same load path AgentX runs use. This file is the contract
between the engine (writer) and `arc/` (reader). `docs/telemetry_schema.json` is the machine-checkable form: one
JSON Schema that every line of every file validates against.

## What is recorded, and what never is

By default the records hold **no prompt or output text, no token ids and no user identifiers**. A request is known
by a salted hash of the server's own request id. The client's `X-Request-Id`, the OpenAI `user` field and any
header value are never written.

What a default record does reveal: sizes and timings of each request, **salted hashes of 512-token prompt blocks**
(`prefix_blocks`), and which earlier request a request continues (`parent_hash`, `session_hash`). Two requests whose
prompts start with the same tokens share leading block hashes; that is how a replay reproduces prefix-cache reuse
without any text (the Mooncake trace convention). Someone who holds both the records and the salt can test a guess:
"did any prompt start with exactly these 512 tokens?", or, since the last block may be partial, "was any prompt exactly
this text?". Short prompts are the easiest to guess. So the salt is never written to the telemetry folder.
Without `RESIN_TELEMETRY_SALT` each process draws a random salt, and hashes from different processes cannot be
compared (`hash_scope` in the header says which files share a salt). Prompts are hashed on the render workers, where
they are rendered; the serving loop never hashes.

Prompt and output **content** (token ids) is recorded only when the operator turns it on
(`RESIN_TELEMETRY_CONTENT=1` or `2`). It goes to its own folder with its own retention (files older than
`RESIN_TELEMETRY_CONTENT_RETENTION_H` hours are removed by the writer), and the metrics records only point at it.
Retention applies to content only; metrics files are never removed by the engine. It works only while a server is
recording content into that folder, and it does not reach copies: a replay trace made from content
(`to_trace(content=...)`) holds the prompts and must be removed by whoever made it.

Hashes cover token ids only. Requests with different images or a different `cache_salt` but the same token ids look
like a shared prefix here, although the engine cannot share their cache, so reuse is overstated for such traffic.

The diagnostic `RESIN_REQUEST_LOG=<path>` (admit and finish lines keyed by the engine's sequence id, for
`infra/h200/serving_timeline.py`) is written by the same kind of writer thread and holds no client ids either.

## Settings

Read once when the server starts, from the environment of each serving process.

| Variable | Default | Meaning |
|---|---|---|
| `RESIN_TELEMETRY_DIR` | unset (off) | Folder to write into. Product deployments set it; recording is off when it is unset or empty. |
| `RESIN_TELEMETRY` | `1` | `0` turns recording off even when the folder is set. |
| `RESIN_SETTINGS_ID` | `unset` | The product's id for the engine settings being served. Written in every record. |
| `RESIN_ENGINE_COMMIT` | `unknown` | The engine build's commit. Written in every record. |
| `RESIN_TELEMETRY_SALT` | random per process | Salt for every hash. Set it (and keep it secret) to compare hashes across restarts. |
| `RESIN_TELEMETRY_STEP_EVERY` | `100` | Record every Nth scheduler step. |
| `RESIN_TELEMETRY_SLOW_STEP_MS` | `100` | Also record every step that took at least this long. |
| `RESIN_TELEMETRY_ROTATE_MB` | `64` | Close a file and start the next one at this size. |
| `RESIN_TELEMETRY_ROTATE_S` | `300` | ... or at this age, so a reader sees closed files at least this often. |
| `RESIN_TELEMETRY_QUEUE` | `4096` | Records waiting for the writer, per stream. A full queue drops the record and counts it. |
| `RESIN_TELEMETRY_CONTENT` | `0` | `1` also records prompt token ids; `2` records prompt and output token ids. |
| `RESIN_TELEMETRY_CONTENT_RETENTION_H` | `24` | Content files older than this are removed. |

Recording never blocks serving: the serving loop hands each record to a bounded queue and moves on; when the queue
is full the record is dropped and counted (`dropped_total` in headers and footers).

## Files

```
<RESIN_TELEMETRY_DIR>/
  requests/requests-<unix start s>-r<replica>-p<pid>-<8 hex>-<seq>.jsonl        closed, complete
  requests/requests-...jsonl.part                                               being written
  steps/steps-...jsonl[.part]
  content/content-...jsonl[.part]                                               only with RESIN_TELEMETRY_CONTENT
```

* Every file is JSON Lines. Line 1 is a `header`; a cleanly closed file ends with a `footer`. Files are opened only
  when there is a record to write, so an idle server adds no files.
* A file is renamed from `.jsonl.part` to `.jsonl` when it is closed (rotation or shutdown). Readers that want only
  complete data read `*.jsonl`; a live reader may also read the `.part` file and must ignore a last line that does
  not end in a newline.
* `<8 hex>` is random per process (containers can share pids). `<seq>` counts files per stream within one process,
  from 0; order a process's files by `<seq>` as a number.
* Attention-DP deployments write one set of files per replica (`r<replica>`); a single-replica server is `r0`.
* A process that is killed rather than shut down leaves its open files as `.part`, without a footer; everything up to
  about one second before is in them (the writer flushes every second).
* On Modal deployments (`engine/resin/deploy/modal_serve.py`) the folder is `/telemetry/<model>` on the
  `arc-resin-telemetry` volume: on by default, `RESIN_TELEMETRY=0` at deploy time turns it off.

## Records

Every line has `kind` and `v` (schema version, `1`). Times are unix seconds (float) unless a name says `_ms`.

### `header` (first line of every file)

| Field | Type | Meaning |
|---|---|---|
| `stream` | `"requests"`, `"steps"`, `"content"` | |
| `settings_id`, `engine_commit` | string | As in the settings above. |
| `model` | string | Served model name. |
| `replica` | int | Attention-DP replica (0 for a single engine). |
| `pid` | int | Writing process. |
| `started_at` | float | When this file was opened. |
| `hash_scope` | string | 16 hex chars identifying the salt (a salted hash of a constant). Equal scopes: hashes compare. |
| `block_tokens` | int | Tokens per `prefix_blocks` entry (512). |
| `step_every`, `slow_step_ms` | int, float | The step sampling rule, so step counts can be scaled. |
| `content` | int | 0, 1 or 2, as `RESIN_TELEMETRY_CONTENT`. |
| `dropped_total` | int | Records of this stream dropped by this process before the file opened. |

### `footer` (last line of a cleanly closed file)

| Field | Type | Meaning |
|---|---|---|
| `stream` | string | |
| `closed_at` | float | |
| `records` | int | Records in this file, header and footer excluded. |
| `dropped_total` | int | Records of this stream dropped by this process so far. |

### `request` (one per finished request, written when it finishes)

Every request admitted to the engine gets one record, however it ends. Requests that fail or are abandoned before
admission (rendering errors, a client gone while queued) are not recorded.

| Field | Type | Meaning |
|---|---|---|
| `settings_id`, `engine_commit` | string | |
| `replica` | int | |
| `request_hash` | string | 16 hex chars: salted hash of the server's request id. Unique per request. |
| `session_hash` | string | The `request_hash` of the first request of this request's conversation (its own when it starts one). |
| `parent_hash` | string or null | The request this one continues (the previous turn), or null. See *Sessions* below. |
| `arrived_at` | float | When the request reached the server (single engine: the HTTP handler; attention-DP: the replica). |
| `prompt_tokens` | int | Rendered prompt length. |
| `cached_tokens` | int | Prompt tokens served from the prefix cache at admission (realized hit). |
| `shared_prefix_tokens` | int, optional | The longest prompt prefix this replica's engine had already seen at admission (its prefix index: prompts in flight and published snapshots), rounded to prefix-cache alignment. The gap to `cached_tokens` is prefix the engine knew but could not reuse. Added by lane Q; absent from engines without it. |
| `reused_prefix_tokens` | int | Leading prompt tokens, rounded down to a multiple of 64, that an earlier request of this process (and replica) also started with, whether or not the cache still held them. Separates traffic structure from cache capacity. The writer remembers about the last two million 64-token blocks. |
| `prefix_blocks` | list of string | Salted, chained hashes (16 hex chars) of the prompt's 512-token blocks, the last one partial. Block *i* hashes blocks 0..i, so equal entries at index *i* mean equal prompts up to the end of block *i*. Mooncake `hash_ids`, before renumbering. |
| `output_tokens` | int | Tokens generated. |
| `max_tokens` | int or null | The client's output limit; null when it set none. |
| `finish_reason` | `"stop"`, `"length"`, `"abort"`, `"error"` | `abort`: the client went away or cancelled. `error`: the engine failed the request. |
| `queue_s` | float | Arrival to admission into the engine (prompt rendering included). |
| `ttft_s` | float or null | Arrival to first generated token; null if none was generated. |
| `e2e_s` | float | Arrival to finish. |
| `itl_ms` | object or null | Server-side inter-token latency over this request's tokens after the first: `mean`, `p50`, `p90`, `max`. Tokens that arrive together in one step (speculative decoding) share that step's gap evenly, so `mean` = (last token − first token) / (output_tokens − 1), the AgentX definition. Null with fewer than 2 tokens. |
| `in_flight_at_arrival` | int | Requests this server (replica) had admitted and not finished when it took this one from its queue, this one excluded. Equals concurrency at arrival unless the queue was backed up (then `queue_s` is large). |
| `content_ref` | string | Only with content recording: `content/<file name>` holding this request's content record. While that file is still open it exists as `<file name>.part`. |

### `step` (sampled scheduler steps)

A step is one engine step: plan a batch, run the forward pass, commit tokens. A step is recorded when its index is a
multiple of `step_every` (`sampled: "every"`) or it took at least `slow_step_ms` (`"slow"`); both: `"every"`.

| Field | Type | Meaning |
|---|---|---|
| `settings_id` | string | |
| `replica` | int | |
| `step` | int | Step index in this process, from 0; gaps are unsampled steps. |
| `t` | float | When the step started. |
| `step_ms` | float | Wall time of the step call. With overlapped decode this is the time between launches. |
| `phase` | `"prefill"`, `"decode"`, `"mixed"`, `"idle"` | What the batch planned in this step held. Resin plans are single-phase, so `mixed` does not occur today; `idle` means the step only collected an earlier launch. |
| `prefill_tokens` | int | Prompt tokens in the batch. |
| `decode_rows` | int | Sequences decoding in the batch. |
| `decode_tokens` | int | Query tokens across decode rows (more than `decode_rows` with speculative decoding). |
| `waiting` | int | Requests admitted to this replica and not yet running (rendering or queued in the scheduler). |
| `running` | int | Requests running in the engine. |
| `sampled` | `"every"`, `"slow"` | Why it was recorded. |

### `content` (only with `RESIN_TELEMETRY_CONTENT`)

| Field | Type | Meaning |
|---|---|---|
| `request_hash` | string | Joins to the `request` record. |
| `arrived_at` | float | |
| `prompt_token_ids` | list of int | The rendered prompt, exactly as the engine saw it. |
| `output_token_ids` | list of int | Only with `RESIN_TELEMETRY_CONTENT=2`. |

### Sessions

The engine sees no session ids, so it links turns by their prompts, at 64-token granularity, in the writer thread. A
request continues an earlier request P (its parent) when:

* its prompt starts with P's prompt up to P's last full 64-token sub-block, and is longer than P's;
* P finished before it arrived;
* P has not been continued yet (an agent loop or a chat sends its next turn after the previous one, so a second
  request starting the same way is another conversation that shares the prefix);
* P's prompt had at least one full sub-block that no earlier prompt had (so a request that is only a shared system
  prompt plus a few tokens is not a parent).

The longest such P wins. Known limit: when the first request of a conversation adds fewer than ~64 tokens to a
system prompt nobody sent before, the next conversation that starts with that system prompt is taken for its second
turn (and the real second turn then starts a new session). Templates that rewrite the end of the previous prompt
(dropping earlier reasoning) still link when every rewritten token comes after the previous prompt's last 64-token
boundary.

## Replay: the AgentX trace path

Custom traffic already replays through aiperf's `mooncake_trace` loader (`infra/launcher/loadgen.py`, workload kind
`trace`), the harness AgentX uses. `arc/telemetry_trace.py` converts a window of `request` records into that format
(`to_trace(records, t0=None, *, content=None, model="", warm_ms=0.0)`):

* `hash_ids`: `prefix_blocks` renumbered to small integers in order of first appearance; `input_length` =
  `prompt_tokens`; `output_length` = `output_tokens` (replays run with `ignore_eos`, so the length is reproduced).
* Sessions: `session_id` = `session_hash`. The first request of a session in the window gets `timestamp` (ms from the
  window start); later turns get `delay` = arrival − the parent's finish (the think time), so aiperf replays the
  conversation closed-loop, as AgentX does.
* A window cuts conversations that started before it. With `warm_ms`, each cut conversation first gets a warm-up row
  at time 0 (its `reused_prefix_tokens` in whole blocks, one output token, session `warm-<session>`) and every real
  row moves `warm_ms` later, so the replay starts with the context the engine had; score from `warm_ms` on.
* With content recording, a row can carry the exact prompt instead: `payload` with the prompt token ids in the
  raw-token form `RawTokenRecipe` serves (`infra/h200/arc_v41_proxy.py`), so speculative-decoding acceptance and
  prefix hits replay on the real tokens.

## Versioning

`v` changes when a field changes meaning or is removed. New optional fields may appear in version 1; readers ignore
fields they do not know.
