# agentx-harness 1.0.13 against 1.0.14

The question: InferenceX's vLLM TP4 rows for DeepSeek-V4.1-Flash on 4x H200 (run a3f74175, rows 447775 to 447781)
were measured with agentx-harness 1.0.13. The fixed benchmark names 1.0.14. Do the two versions replay the same requests,
measure time the same way, and count tok/s/GPU the same way?

Answer: yes. Every change between them is memory, CPU time or error logging. None changes which requests are sent,
what they contain, how time is stamped, or how a metric is computed. arc/fixed_benchmark.py HARNESS_SAME cites this file.

## How it was checked (2026-12-04, on the workstation, CPU only)

Both wheels came from PyPI with `pip download --no-deps --only-binary=:all: agentx-harness==1.0.13` (and `==1.0.14`).
They were unpacked, not installed, and diffed with `diff -ru`. The full diff is
[agentx_harness_1.0.13_vs_1.0.14.diff](agentx_harness_1.0.13_vs_1.0.14.diff) (816 lines).

| Version | Wheel sha256 | Build commit (`aiperf/_build_info.py`) |
| --- | --- | --- |
| 1.0.13 | 221707d8ac0f69f4b3aa19fa11912b695aabe1cd3e77a6f81fe8335b74218c01 | 60a094f256b42f55fde1efb3d45672e1d9a44566 |
| 1.0.14 | 43707f5377ef8095d9afec60aab1ecc8782aa878d022e528332a0b793d56ceaf | 18015a2d77a6077bee9750c6929a889d52c7df54 |

`agentx_cli.py` is byte-identical. The package metadata differs only in its version line, so the dependencies are the
same. Every other change is under `aiperf/`. The table lists them all.

## Every change

| File (lines added/removed) | What changed | Effect on the measurement |
| --- | --- | --- |
| `_build_info.py` (+1 -1) | the build commit | none |
| `common/environment.py` (+11 -2) | the socket buffer settings may now be 0 (they had to be at least 1024); new setting CONVERSATION_CACHE_MIN_ENTRIES, 16 | none at the defaults. SO_RCVBUF and SO_SNDBUF stay 10,485,760 in both, and neither the harness, InferenceX's reproduce commands nor our runner set them |
| `transports/http_defaults.py` (+11 -1) | a buffer value of 0 or less is not applied | none at the defaults (as above) |
| `common/loop_scheduler.py` (+36 -6) | an index from group to pending timers replaces a scan of all timers | none: the comment and code keep the same iteration order ("must produce the same order the `_handles` scan it replaces did") |
| `timing/branch_orchestrator.py` (+95 -11) | a per-parent count of tracked children (kept by a dict subclass) replaces a walk of all entries; an index from root to overlap markers replaces a set rebuild | none: the same predicate, and every write to `_overlap_dispatched_branches` (line 583) also updates the index (line 586) |
| `timing/strategies/agentic_replay.py` (+15 -4) | warm-up budget: a count of lanes that reached their quota replaces a scan of every lane | none: a lane is counted only while under quota, so `==` fires once per lane; the warm-up ends at the same request |
| `timing/trajectory_source.py` (+30 -6) | the per-lane warm-up primer counts are cached; the cache is dropped whenever the list of trajectories is replaced | none: the counts depend only on that list, which is frozen |
| `dataset/memory_map_utils.py` (+4 -1), new `dataset/string_dedup.py` | after decoding a conversation, equal strings of 256 or more characters are bound to one object | none: "the walk only rebinds equal values to one shared object, so every consumer sees identical content and identical wire bytes" |
| `workers/worker.py` (+95 -3), `workers/session_manager.py` (+3 -0) | a decoded conversation is cached per worker (LRU, keyed by conversation id and turn count), and each session gets a clone with its own lists, Text objects and payload dict; a failed push of a result is now logged | none to the requests: the cache-bust mutators (worker.py lines 196-262, 340-381) replace list slots and dicts, never edit a shared dict, and every container they write is private to the clone. A result that failed to push was dropped in 1.0.13 too |
| `zmq/push_client.py` (+15 -3), `zmq/pull_client.py` (+16 -3), `zmq/zmq_comms.py` (+7 -0), new `zmq/inference_results_wire.py` | results travel from worker to record processor as msgpack, not JSON | none: the chunk timestamps (`perf_ns`) are integers in both; the rest of the record is dumped with `mode="json"` and None fields left out (as `Message.to_json_bytes` does), then re-validated by pydantic as before |

## What is not ruled out

In 1.0.13 each new session decoded its whole conversation (several MB) on the worker's event loop. 1.0.14 decodes it once
per worker. While a decode runs, chunks of other requests that arrive in that time are stamped late. This is a
client-side timing effect, worst at high concurrency. Its size at 1 to 16 users has not been measured. One cross-check:
the DS lane found the published 16-user point within 1% of our own partial vLLM load on 1.0.14.
