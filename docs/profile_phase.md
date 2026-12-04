# The profile phase (stage v1)

Written by the profile agent, 2026-12-03. Owner's specification: docs/researcher_spec.md, main 1ae2757. If this file
and that one disagree, that one wins. Design only: nothing here has been built or measured yet, unless it says so.

## What it does, in one paragraph

It runs an engine in the situations that matter to the owner, records where the time goes with several profilers, and
saves one record per situation. Each record says: how long each part took (measured), what the fastest possible time
is (calculated, from the v0.5 stage), and which parts lose the most milliseconds. The planner and the app read these
records. It changes no setting and tunes nothing.

## Rules it follows

1. A saved job runs it. Nothing is typed by hand at run time.
2. Every number says **measured** (with tool, file, commit and settings) or **calculated** (with its formula). Anything
   else is written "not measured: reason".
3. A profile is never shown next to a benchmark, and is never called one.
4. It works on any model the engine can run, with no model names in the code. Two checks: Inkling, and a model nobody
   here has profiled.
5. Guesses never appear in a record. They go in a separate list, each with the test that decides it (end of this file).

## The situations (the scenario list)

Every scenario measures one thing with one prompt shape. "Short" is 512 tokens. "Long" is the smaller of 100,000
tokens and 90% of the model's context; a user may set another size in the job. Both prompt and reply sizes are written in
the record.

| Id | What | Batch | Prompt tokens | What it isolates |
|---|---|---|---|---|
| D1 | Decode, 1 user, short prompt | 1 | 512 | GPU speed for one reply |
| D2 | Decode, 1 user, long prompt | 1 | long | What a long history costs each reply step |
| D3 | Decode, max batch, short prompts | the engine's max | 512 | Batch size effect |
| D4 | Decode, max batch, long prompts | the engine's max | long | Memory and history at full batch |
| P1 | Reading one short prompt | 1 | 512 | The fixed cost of a prompt step |
| P2 | Reading one long prompt | 1 | long | Reading speed, and its growth with depth (3 windows: early, middle, late) |
| P3 | Reading 4 long prompts at once | 4 | long | Packing |
| M1 | Replies while a long prompt is read | 4 replies + 1 prompt | long | Stalls and scheduling |
| Q1 | More requests than the engine can run | 2 x max | 512 | Queueing time |
| T1 | D1 again in each data type the user names | 1 | 512 | Number formats. No names given: the model's own type, once |

Ten scenarios. Decode and reading are never in the same scenario, except in M1 on purpose. Speculative decoding and prefix
caching are written in every record as on or off, and v0.5's limit is calculated for the same choice.

## The profilers, and what each one gives

| Tool | Gives | Where it runs today | Limits |
|---|---|---|---|
| **Our recorder** (every GPU at the same time) | Each kernel's start, length, name; the gaps between kernels; CUDA API calls | Built 2026-12-03 in infra/h200; worked on all 4 GPUs for decode (window lengths differed between ranks) | It competes with the engine for the processor: windows ran longer than planned on 3 of 4 GPUs |
| **nsys** | Timeline of GPU, CUDA API, CPU threads, NVTX ranges, NCCL calls | Modal images can have it: docs/gpu_jobs.md says nsys 2024.6.2 worked on 1x H200 | Not yet tried inside the engine image. Big files |
| **ncu** | Counters per kernel: bytes read, cycles, occupancy | Works on 1x H200 with `--clock-control none` (same doc) | Replays kernels, so it can't profile a kernel that waits for another GPU. Only a few chosen kernels |
| **torch profiler** | Per-kernel time and operators | Already used by the app (`decode_regime` in resin_worker.py) | Misses graph internals unless CUPTI reports them |
| **Our counters** | Engine steps, tokens per step, queue time, cache hits (`/metrics`, the request log) | Used today | Steps and tokens can miss the last step, unless read one second later (fixed in infra/h200) |
| **nvidia-smi / allocator** | Memory per GPU, pool use, fragmentation | Used today | |

The phase uses the recorder for every scenario (cheap, all GPUs), nsys for the first scenario in a job and whenever
a gap above 1 ms is found, and ncu for at most 5 kernels, the ones that lose the most time.

## What each record holds

One file per scenario in `runs/<run>/profile/<job>/<scenario>.json`, plus a line in the run's ledger (stream
`profile`). Fields:

| Field | Meaning | Comes from |
|---|---|---|
| `settings` | Model, revision, engine commit, layout, data type, batch, prompt and reply sizes, spec-dec and prefix cache on or off | The job |
| `steps` | How many steps the window covers | The engine's own count |
| `split` | Milliseconds per step for: GPU kernels by group, gaps between kernels, CPU, CPU-GPU sync, collectives, scheduling and queueing | Each tool, one source per row |
| `memory` | Pool size, used, free, largest free block, per GPU | Allocator and the engine |
| `limits` | The v0.5 limit of each row (calculated) | accounting.floors and hwprofile |
| `lost_ms` | measured minus limit, per row, never below 0 | Arithmetic |
| `ranking` | The rows with the largest lost milliseconds, and which are "not calculated" | Arithmetic |
| `checks` | Every rank reports; ranks agree to within 10%; kernel groups cover 98% of kernel time; step count matches the engine's | Code |
| `sources` | Tool, command, file, commit and hash for every row | Code |

Rows with no v0.5 limit are listed, but never ranked. If a tool could not run, its row says why.

**Kernel groups** are read from one data file (a list of name patterns, `arc/profile_groups.json`). A kernel that
matches nothing stays in "other" under its own name; it is never guessed. The 98% check makes a bad grouping visible. The
DeepSeek grouping of today is the first content of the file.

## How the job runs, and how long it takes

```
job profile --run <run> --job <saved file>
   1. start the engine once, with the settings from the job file
   2. for each scenario in the job: warm up, record, save the record
   3. save the raw recordings to the volume (size and hash in the record)
```

Each job stays under 30 minutes, including the engine start (10 to 11 minutes for DeepSeek on 4 GPUs today).
So scenarios are split over jobs:

| Job | Scenarios | Extra tool |
|---|---|---|
| A | D1, D2, D3, D4 | recorder, nsys on D1 |
| B | P1, P2, P3 | recorder |
| C | M1, Q1, T1 | recorder |
| D | D1 again | ncu on the 5 kernels that lost the most in job A |

Each job writes its records before it ends, so a job that is stopped still leaves what it measured.

## Acceptance: the DeepSeek fixture

Today's measurement (app ap-Yq8pWPC0jHxaE1qJxyoTXd, 1 user, overlap off) is the first fixture. The phase must
reproduce its table within 10% per row, from the saved recordings (a test that needs no GPU), and again on a fresh
GPU run of D1 with the same settings. Rows below 0.1 ms per step are checked within 0.02 ms instead.

| Row of the fixture (rank 0) | ms per step |
|---|---|
| Sum of kernel times | 15.80 |
| GPU busy (kernels overlap) | 14.11 |
| Gaps between kernels (overlap off) | 5.00 |
| Dense multiplies (Triton `_block32_gemm`, lane K3; first written as TileLang, wrong) | 5.21 |
| MoE experts (Humming) | 2.17 |
| Sparse attention | 1.77 |
| Messages between GPUs (NCCL) | 1.71 |
| Hyper-connections | 1.28 |
| MoE routing and bookkeeping | 1.18 |
| Other matmuls | 0.79 |

Two facts the fixture shows, which the phase must handle: the ranks' windows can have different lengths (each rank has
its own step count), and kernels on different streams overlap, so sums are larger than busy time.

## The code

| File | Holds |
|---|---|
| `arc/profile_phase.py` | Scenarios, records, limits, ranking, the readers of recordings. No GPU, no Modal: tests run on the CPU |
| `infra/launcher/profile_worker.py` | The engine side: run one scenario on any Resin engine (submit and step only), and record |
| `infra/launcher/profile_app.py` | The Modal job: engine start, scenarios, saving |
| `infra/launcher/job.py` | A new job name, `profile` |
| `arc/profile_groups.json` | The name patterns |
| `arc/tests/test_profile_phase.py` | The tests |

The phase list in `arc/spec.py` is not changed yet: other lanes depend on it. The lead decides when to add a `profile`
phase between `engine` and `accounting`.

## Not known yet, each with the test that decides it

| Question | Test |
|---|---|
| Does nsys run inside the engine image on Modal, and can it trace CUDA graphs on 4 ranks? | Build the image (CPU), then a 2-minute nsys run of D1 |
| Can ncu profile kernels that wait for other GPUs? | `ncu --clock-control none` on D1 with 1 GPU, then on one collective kernel on 4 GPUs with a 2-minute limit |
| Why do the recorder's windows differ in length between ranks? | Time the recorder's start and stop on each rank with the engine idle, then busy |
| Does grouping cover 98% of kernel time on a model nobody has profiled? | Run P1 and D1 on Inkling, then on that model |
| Is the v0.5 limit available for every row? | List every row of the first record against accounting.floors |

## First GPU run: prediction, written before it (2026-12-03 12:12)

Job A-1 (runs/profile-dsv41-h200x4-1203/jobs/A-1.json): D1 to D4 on DeepSeek, 4x H200, the product's default setting
(`gated`: 4 attention replicas, prompt pieces of 2,048 tokens, replay off, at most 64 requests). The DeepSeek fixture was
measured on another setting (one replica over 4 GPUs, 4,096-token pieces). Main's settings file marks that setting
"waiting", so the product will not start it, and this run cannot reproduce the fixture's table. The fixture is
reproduced from its saved recording instead (test `test_the_phase_reproduces_the_measured_table_from_the_saved_recording`).

Predicted, from the layout test of 2026-12-03 (this setting's layout, 100k context, one reply: 21.8 ms per step):
- D1, D2: 18 to 25 ms per step. GPU 0 does the attention; the other three take every step too (the experts are split).
- D3 (64 replies, short prompts): 30 to 50 ms per step.
- D4 (64 replies of 100,000 tokens): its prompts are not all read within the 180 s limit. The record then says how far
  it got.
Wrong if D1 is outside 15 to 30 ms per step.

## Second GPU run (job B-1): prediction, written before it (2026-12-03 12:16)

D1 to D4 on setting `frozen-1203` (main 1d44e0b, gate passed): one replica over 4 GPUs, 4,096-token pieces, at most 32
requests. This is the fixture's setting, except that the engine overlaps steps (the fixture had overlap off).
- D1's kernel groups match the fixture's table within 10% per row (overlap changes the gaps between kernels, not the
  kernels). Gaps between kernels: well under the fixture's 5.0 ms per step.
- D1 step (driver's wall time): 13 to 15 ms (13.8 ms measured today with overlap on, Tetris prompt).
Wrong if any of the fixture's 11 kernel rows is off by more than 10%.

## Job A-1: failed (2026-12-03 12:12 to 12:23)

| | |
|---|---|
| Job file | runs/profile-dsv41-h200x4-1203/jobs/A-1.json |
| Result | runs/profile-dsv41-h200x4-1203/jobs/A-1.result.json, runs/profile-dsv41-h200x4-1203/profile/A-1/job_result.json |
| Worker log | runs/profile-dsv41-h200x4-1203/artifacts/resin/worker.log |
| Modal app | ap-yjMRLkbs4BMBmISJKzyzjc |
| Code | commit 6b276a5 (before the rebase onto main; the same change is ca2bbcc after it) |
| What happened | GPU 2's process died with code -11 (segmentation fault) after graph capture began at 326 s, about 11 minutes in. No scenario ran. No Python stack was left |
| Since then | commit 3b961c9: each GPU writes its last stage, and its threads' stacks on a crash, to crash_rank<r>.txt in the job's folder |
| Rerun | not until the owner of the start-up crashes (agent a1c335c5f9ee66952) names the test to run |

The prediction for A-1 (above) is neither confirmed nor refuted: nothing was measured.

## Job B-1: measured (2026-12-03 12:24 to 12:43)

App ap-dHoL7z6NZwCNJkp0I9SVHZ, code 7236083 (job file runs/profile-dsv41-h200x4-1203/jobs/B-1.json), setting frozen-1203,
4x H200, one replica over 4 GPUs, 4,096-token pieces, overlap on. No crash. Records: runs/profile-dsv41-h200x4-1203/profile/B-1/.

| Scenario | Driver's step (median) | GPU busy per step | Kernel time per step | Gaps | GPUs agree |
|---|---|---|---|---|---|
| D1: 1 user, 512 tokens | 14.37 ms | 13.84 ms | 15.56 ms | 0.55 ms | yes |
| D2: 1 user, 100,000 tokens | 14.57 ms | 13.73 ms | 15.44 ms | 0.61 ms | yes |
| D3: 32 users, 512 tokens | 59.13 ms | 57.28 ms | 60.31 ms | 0.69 ms | yes |
| D4: 32 users, 100,000 tokens | 61.21 ms | 59.17 ms | 62.20 ms | 0.90 ms | yes |

GPU 0's numbers; the other three are within 1%. 99.7 to 99.8% of kernel time is in named groups.

**D1 against the fixture (GPU 0, ms per step): 10 of 11 rows within 10%; the GPU message row is 23% lower.**

| Row | Fixture | Job B | Difference |
|---|---|---|---|
| Dense multiplies | 5.212 | 5.243 | +0.6% |
| MoE experts | 2.166 | 2.335 | +7.8% |
| Sparse attention | 1.772 | 1.773 | +0.1% |
| **Messages between GPUs (NCCL)** | **1.711** | **1.311** | **-23.4%** |
| Hyper-connections | 1.282 | 1.281 | 0.0% |
| MoE routing | 1.177 | 1.156 | -1.8% |
| Other matmuls | 0.785 | 0.779 | -0.7% |
| Small glue | 0.693 | 0.713 | +2.9% |
| Long-history search | 0.326 | 0.310 | -4.9% |
| Sampling | 0.279 | 0.272 | -2.6% |
| Norms and KV writes | 0.249 | 0.257 | +3.0% |

The prediction said every row would be within 10%: **wrong for one row.** The step time (13 to 15 ms predicted, 14.37
measured) and the gaps (well under 5 ms predicted, 0.55 measured) were right.

**Against v0.5's roofline (row "CP4 + EP4, chunk 4,096/decode/1", calculated bound 3.31 ms), D1, GPU 0:** kernels that read
memory 10.40 ms against a 3.31 ms bound (7.09 lost); messages between GPUs 1.42 ms against 0.01 (1.42 lost); work the
roofline counts as zero (glue, norms, routing, sampling, hyper-connections, gaps) 4.31 ms (4.31 lost). D3 and D4: "not
calculated", because the roofline file has rows for 1, 16 and 64 users, not 32.

## Open questions, each with its test

| Question | Test |
|---|---|
| Why is the NCCL row 23% lower than the fixture's? Guess: with overlap off (the fixture) an all-reduce kernel waits longer for the slowest GPU, and that waiting counts as kernel time. In the fixture, GPU 0's NCCL was 1.71 ms and the others 1.34 to 1.44 | D1 on frozen-1203 with overlap off (engine_config enable_overlap false), same job; compare the NCCL row with the fixture's |
| Does the roofline need a row for 32 users (frozen-1203's max batch)? | Ask the planner agent; until then D3 and D4 stay "not calculated" |

## Job D-nsys-1: nsys captured, the record was not written (2026-12-03 12:43 to 12:54)

App ap-IoDN1pYimu8C8VPekcAX1f, code 7236083 (job file runs/profile-dsv41-h200x4-1203/jobs/D-nsys-1.json). nsys recorded
the 20 decode steps of D1 on all four GPUs (report on the arc-results volume: profile/profile-dsv41-h200x4-1203/D-nsys-1/
nsys_report.nsys-rep, 4.2 MB, and its SQLite export). Then it ended the engine, and the job reported "ended without a
result". No crash: each GPU's stage trail ends normally. The numbers below were read from the saved report by hand
(arc.profile_phase.read_nsys and split, 20 steps), not by the product's job.

All four GPUs: 1,756 kernels per step, busy 13.74 to 13.78 ms, gaps 0.53 to 0.57 ms, 99.7% in named groups. Against job
B (our recorder, same setting): every row within 10%. Against the fixture: the GPU message row is 21% low, as in job B.

Fix in commit 1373f63 (not yet run on a GPU): the step count is saved before the capture ends, nsys is told to end the engine
there (stop-shutdown), and the job makes the tool's report the record.

## Prediction for D-off-1 (D1 on frozen-1203 with overlap off), written before it

If the guess is right, the GPU message row comes back to the fixture's: 1.54 to 1.88 ms (1.71 within 10%), and the gaps
between kernels near the fixture's 5.0 ms. The other ten rows stay within 10% of the fixture. If the message row stays near
1.3 ms, the guess is wrong.

## Jobs A-2, D-off-1 and D-ncu-1 (2026-12-03 12:54 to 13:56)

Limits from here on: v0.5's parallelism file, runs/deepseek-v4-1-flash-h200x4-1203-124154/artifacts/parallelism.json
(arc.parallelism/1, measured H200 numbers: 4.36 TB/s read, 1,417 FP8 TFLOP/s). Resin's CP4 is the file's "CP4 x EP4" row
(decode copied to each GPU); prompts of 512 tokens use its "decode_short", 100,000 tokens its "decode". All saved records
(A-2, B-1, D-off-1) were compared again with `python -m arc.profile_phase relimit`.

**A-2: job A again, setting `gated` (4 replicas, 2,048-token pieces), main 440083e.** App ap-TEiUB3B6lairby2tjk5nng, 14.7
minutes, no crash. Its coverage check found 49% of kernel time in a kernel no group named (`fp8_gemm_kernel__kernel`, the
dense FP8 multiply this setting uses); the groups file now names it and the all-to-all helpers, and the records were
regrouped from the raw recordings (`resplit`; coverage now 99.4 to 99.9%).

| Scenario | Driver's step | GPU 0 busy | Memory work, bound, lost | GPU messages, bound, lost | Zero-bound work |
|---|---|---|---|---|---|
| D1: 1 user, 512 | 23.70 ms | 23.64 ms | 20.48, 3.65, 16.83 | 5.19, 0.045, 5.14 | 4.95 |
| D2: 1 user, 100,000 | 23.95 ms | 23.32 ms | 20.21, 3.69, 16.53 | 5.03, 0.045, 4.98 | 5.01 |
| D3: 64 users, 512 | 136.25 ms | 135.17 ms | 70.16, 19.00, 51.16 | 78.66, 0.71, 77.94 | 30.54 |
| D4: 64 users, 100,000 | not reached: 0 of 64 prompts read after 7 steps and 180 s | | | | |

At 1 user, the dense FP8 multiply alone takes 14.42 ms per step on this setting (`fp8_gemm_kernel`, TileLang,
deepseek_v41/kernels.py), against 5.24 ms for frozen-1203's (`_block32_gemm_kernel`, Triton, lane K3,
deepseek_v41/sm90/k3_fp8_gemm.py, chosen by ARC_HOPPER_FP8_GEMM=native). An earlier version of these notes called the
5.24 ms kernel TileLang: wrong. In D3 the GPUs disagree by 36%: GPU 0 is busier. **D3 is not a max-batch measurement on this setting:** the scenario
runner submitted all 64 requests on GPU 0's replica, because only the lead submits. With 4 replicas a server spreads them,
16 each. The runner is fixed (each replica submits its share); D3 and D4 on `gated` need a rerun. Setting frozen-1203 has
one replica, so B-1's D3 and D4 are not affected.
Predictions for A (written before A-1): D1 and D2 at 18 to 25 ms: right (23.70, 23.95). D3 at 30 to 50 ms: wrong (136).
D4 not finished in 180 s: right.

**D-off-1: D1 on frozen-1203 with overlap off (the fixture's own condition).** App ap-XFmc6oU5O1xVBl36lr8kPQ, 11.1 minutes.
GPU 0 matches the fixture on all 11 rows within 10%; its GPU message row is 1.604 ms (fixture 1.711, -6.3%). Gaps between
kernels 4.84 ms (fixture 5.00). The prediction (message row back to 1.54 to 1.88, gaps near 5.0) was right. So the 23%
difference in job B is measured to go with overlap: with overlap on, the message kernels are shorter. Why is not measured.
GPUs 1 to 3 show 1.44 to 1.54 ms here (the fixture's were 1.34 to 1.44).

**D-ncu-1: failed.** App ap-1R2WvieWfeDIDig98ISQ9Q, ran into the 29-minute job limit. Every GPU started the window (its
ready files exist), none finished it, and ncu wrote no report. Under ncu the 20 decode steps did not complete. The cause is
not measured. Guess: ncu replays each chosen kernel inside the decode graph while the other GPUs wait for it in their
messages. Test: ncu on one GPU only (one process, `--target-processes` limited to rank 0's), or ncu with
`--graph-profiling graph` (a whole graph as one result, no node replay), each with a 10-minute limit.

## Job D-ncu-2: ncu on GPU 0 only, failed with a stated reason (2026-12-03 14:08 to 14:25)

App ap-lEMqkfp6sMVKPisgsZKgIA. ncu (`--devices 0`, `--graph-profiling node`, the big multiplies by name) attached to every
process and stopped at the first chosen kernel:

```
==ERROR== Failed to save memory for replay. If the issue persists, consider using --replay-mode application to avoid
saving and restoring accessible memory.
==ERROR== Failed to profile "_block32_gemm_kernel" in process 99
==PROF== Trying to shutdown target application
==ERROR== The application returned an error code (9).
```

Measured: ncu's kernel replay failed to save the memory the kernel can reach before its extra passes, with the engine
holding 85% of the GPU's 141 GB (gmu 0.85). ncu's suggested `--replay-mode application` reruns the whole program per pass,
which an engine serving requests can't do. Next, in order (lead, 14:30): (1) ncu in a kernel job: one kernel, its recorded
shapes, its own GPU, built into the profile phase so every model gets per-kernel bytes and FLOPs; (2) later, one test of ncu
inside the engine with a small cache pool (memory fraction low enough that the replay save fits), one rank, 10-minute
limit, only when 4 GPUs are free and nobody waits.

## ncu probe (1x H200, no engine): predictions, written before the run (2026-12-03, lease taken 14:30:19)

infra/launcher/ncu_probe_app.py. A program holds `hold_gb` of GPU memory, written, then runs a BF16 matmul (4096 x 8192
by 8192 x 8192: 5.50e11 FLOPs; reads at least 64 + 128 MiB, writes 64 MiB) and a 1 GiB copy (reads and writes 1 GiB);
ncu measures launches 3 and 4 of the matched kernels.

| Case | Held | ncu | Prediction |
|---|---|---|---|
| small-sections | 8 GB | SpeedOfLight + MemoryWorkloadAnalysis (several passes) | works; the copy reads and writes 1.07e9 bytes within 10% |
| big-sections | 120 GB | the same | fails with "Failed to save memory for replay", as in the engine. If it works instead, the engine's failure has another cause than the amount of memory (the next suspect: memory mapped from the other GPUs, which the MoE all-to-all uses), and that is the next test |
| big-single | 120 GB | 6 metrics, one pass (time, DRAM bytes read and written, BF16 and FP8 tensor ops, FFMA instructions) | works in one pass; DRAM bytes within 10% of small-sections; BF16 tensor ops 5.50e11 or half of it (ncu's "math ops" may count an FMA as one) |
| big-sections-nosave | 120 GB | the sections, application replay | works (the program reruns per pass); not usable inside an engine |

### Probe run 1 (lease 14:30:19 to 14:33:58): every case ran (rc 0)

- small-sections (8 GB held): worked, as predicted.
- **big-sections (120 GB held, 16.8 GB free): worked. Prediction wrong.** ncu backed up the memory the kernel could
  reach (the row shows 128,857,409,120 bytes, about 120 GiB, which did not fit in the 16.8 GB free, so not on the GPU)
  and replayed 11 passes. So the amount of GPU memory alone is not what failed inside the engine.
- big-single (6 metrics): worked; the row seems to show 3 passes, not 1 (prediction of one pass: wrong, if that column
  is the pass count; the header was lost, see below).
- big-sections-nosave (application replay): worked, the program ran 10 times.
- No ncu internal log (`/tmp/nsight-compute-*.log`) was written in any case; ncu writes one on errors.
- **My mistake:** the probe kept only the last 6,000 characters of each CSV, which lost the header row, so the measured
  bytes and FLOPs can't be read reliably from run 1. Run 2 keeps everything.

Next suspects for the engine's failure (each needs its own test): memory mapped from the other GPUs or multicast memory
(the MoE all-to-all), or host memory for the backup in the engine's container (4 engine processes in one container).
The profile job now copies ncu's internal log into its results folder, so an in-engine failure keeps its reason.

### Probe run 2: predictions, before the run

| Case | Prediction |
|---|---|
| small-sections, big-sections, big-single | work again |
| big-single | BF16 tensor ops of the matmul 5.50e11 (or half, if ncu counts an FMA as one op); the copy's DRAM bytes read and written 1.07e9 each, within 10% |
| big-dram (time, DRAM read and written) | one pass, nothing backed up |
| big-tensor (BF16, FP8 tensor ops, FFMA) | one pass, nothing backed up (less sure than big-dram) |

### Probe run 2 (lease 14:35:05 to 14:38:24): all five cases ran (rc 0); whole CSVs in runs/profile-dsv41-h200x4-1203/ncu_probe_run2.json

ncu's own counters of its replay, per measured launch (120 GB held unless said):

| Case | Passes | Memory backed up for replay |
|---|---|---|
| small-sections (8 GB) | 11 | 8,606,713,440 bytes (everything the kernel could reach) |
| big-sections | 11 | 128,857,409,120 bytes |
| big-single (6 metrics) | 3 | 128,857,409,120 bytes |
| **big-dram (time, DRAM bytes read and written)** | **1** | **none (no backup counters in the row)** |
| big-tensor (BF16 and FP8 tensor ops, FFMA) | 3 | 128,857,409,120 bytes |

- Predictions: big-dram one pass, nothing backed up: right. big-tensor one pass: wrong (3 passes, backed up).
  big-single one pass (run 1's prediction): wrong.
- So time and DRAM bytes per kernel can be read with no replay at all; tensor ops and FFMA need 3 passes and a backup of
  everything the kernel can reach.
- **My second probe mistake:** the kernel filter (`gemm|cutlass|nvjet|copy|elementwise`) also matched the program's
  fill of the held memory, and launches 3 and 4 were fill launches, not the matmul and the copy. So the check against
  known bytes and FLOPs did not happen. Each fill launch wrote 1.986e9 bytes and read 2.0e4 to 1.5e5; I don't know the
  fill's launch size well enough to call that a check.

### Probe run 3: predictions, before the run

Filter `nvjet|gemm|xmma|cutlass|direct_copy` (the matmul and the copy only), launches 3 and 4.

| Case | GPUs, host memory | Prediction |
|---|---|---|
| known-dram (8 GB held; time, DRAM) | 1, 256 GB | 1 pass. The copy reads and writes 1.07e9 bytes each, within 10%; the matmul reads at least 2.0e8 bytes (64 + 128 MiB) and writes 6.7e7 (64 MiB), within 10% |
| known-tensor (8 GB; BF16, FP8 tensor ops, FFMA) | 1, 256 GB | 3 passes. The matmul's BF16 tensor ops 5.50e11 or 2.75e11 (if ncu counts an FMA as one op); the copy's 0 |
| big-dram-tensor-inst (120 GB; time, DRAM, GMMA and HMMA instruction counts) | 1, 256 GB | more than 1 pass (instruction counters with DRAM counters) |
| big-tensor-host64 (120 GB; the 3-pass set) | 1, **64 GB cap** | fails: the 129 GB backup can't fit in 64 GB of host memory; either ncu's "Failed to save memory for replay" or the container killed for memory. Which of the two decides whether host memory can be the engine's cause |
| peer-tensor (2 processes map each other's 4 GiB with FlashInfer SymmDeviceMemory, as the engine's MoE all-to-all does; ncu on GPU 0; the 3-pass set) | 2, 256 GB | fails with "Failed to save memory for replay" (the suspect) |
| peer-dram (the same, 1-pass set) | 2, 256 GB | works: nothing to back up |

### Probe run 3, one-GPU part (lease 14:41:41 to 14:44:53); whole outputs in runs/profile-dsv41-h200x4-1203/ncu_probe_run3a.json

Measured on the BF16 matmul (4096 x 8192 by 8192 x 8192, kernel `nvjet_sm90_tst_256x128_64x4_1x2_h_bz_coopA_NNT`). The
copy did not match the filter (`direct_copy`), so only the matmul has a row: a third filter miss.

| Case | Passes | Backed up | Measured | Prediction |
|---|---|---|---|---|
| known-dram (8 GB) | 1 | none | 0.673 ms; DRAM read 637,593,600 bytes, written 63,453,696 | 1 pass: right. Read at least 2.0e8: right (3.2x the operands: tiles are read again). Written 6.7e7 within 10%: right (-5.4%) |
| known-tensor (8 GB) | 3 | 12,239,331,094 bytes | BF16 tensor ops 549,755,813,888 = exactly 2 x 4096 x 8192 x 8192; FP8 0; FFMA 0 | 3 passes: right. ncu counts 2 ops per multiply-add (the 5.50e11 branch) |
| big-dram-tensor-inst (120 GB) | **1** | none | DRAM as above; GMMA instructions 8,388,608, HMMA 8,388,608 | more than 1 pass: **wrong**. The tensor-pipe instruction counts join time and DRAM bytes in one pass |
| big-tensor-host64 (120 GB, host capped at 64 GB) | failed (rc 9) | tried 132,490,026,774 bytes | `==ERROR== LaunchFailed`; ncu's own log: "Failed to optimize backing store", "Failure while looping over the copy units" | failure: right. But the message is **not** the engine's "Failed to save memory for replay", so the host-memory cap does not reproduce the engine's failure |

So the default `ncu-metrics` set is now time, DRAM bytes read and written, and GMMA and HMMA instruction counts: one
pass, nothing backed up, and a matmul shows up by its tensor instructions. Exact FLOPs (`ncu-tensor`) need the backup.

### Probe run 3, two-GPU part (lease 14:45:33 to 14:46:26): the suspect was not tested

Both processes mapped each other's 4 GiB (FlashInfer SymmDeviceMemory: "rank 0 peer memory mapped at 0x402000000 size
4297064448", the same on rank 1), but ncu printed "No kernels were profiled" in both cases: the filter `direct_copy`
matched nothing. ncu matched the filter against its default name base ("function"), which leaves out the template
arguments where `direct_copy` sits. Third filter mistake of mine. The probe and the job now match against the whole
demangled name (`--kernel-name-base demangled`). The peer-memory suspect is still open. Also: probes 3a and 3b took
GPUs from app runs (my lease used lane priority); from now on probes take only free GPUs through the low-priority lease,
one GPU each unless the lead says otherwise.

## Jobs P-1 (job B: P1-P3) and C-1 (job C: M1, Q1, T1) on frozen-1203: predictions, before any run

Saved as runs/profile-dsv41-h200x4-1203/jobs/P-1.json and C-1.json; they run only on free GPUs at low priority, when the
lead places them in the 4-GPU queue.

| Scenario | Prediction |
|---|---|
| P1 (1 x 512) | one step, no longer than 1.5x D1's step (14.4 ms in B-1) |
| P2 (1 x 100,000, chunk 4,096: about 25 steps; windows at steps 4, 12, 20) | the late step at least 1.2x the early one (attention reads a longer history) |
| P3 (4 x 100,000) | its windows' steps within 10% of P2's at the same depth (the engine reads one chunk per step either way) |
| M1 | the mixed window's steps at least as long as P2's early prompt step (the 4,096-token chunk dominates a step with 4 replies) |
| Q1 (64 requests of 512 tokens, 64 tokens out, max batch 32) | TTFT p50 under 1 s (first wave); TTFT p90 at least 3.5 s (the second 32 wait for about 64 decode steps of 32 users, 59 ms each in B-1's D3) |
| T1 | same as D1 (the model's own dtype): no window, `same_as` D1 |

## Hypotheses still open (2026-12-03, after the ncu probes), each with the test that decides it

Answered since the lists above: nsys runs in the image and traces CUDA graphs on 4 ranks (D-nsys-1, D-nsys-2); the NCCL
row's 23% goes with overlap (D-off-1); ncu on all four GPUs never finished a window, on GPU 0 it failed its replay backup
(D-ncu-1, D-ncu-2).

| Hypothesis | Test |
|---|---|
| ncu's replay backup fails inside the engine because GPU 0's process has memory mapped from the other GPUs (FlashInfer SymmDeviceMemory). Not the amount of GPU memory (probe run 1), and a host-memory cap gives a different error (run 3a) | Inkling on 1 GPU (no peer memory) with `ncu-tensor` (the Inkling-stages agent's follow-up run): a failure there clears this suspect. If not settled: probe 3b once more with the fixed filter (2 GPUs, low priority, lead approved) |
| `ncu-metrics` (time, DRAM bytes, GMMA and HMMA instructions: one pass, no backup) works inside the engine on every kernel node | The Inkling D-ncu follow-up run; then D1 on DeepSeek GPU 0 |
| At 32 users, the nvjet kernels under "other matmuls" (9.66 ms per step in B-1's D3) are mostly K3's BF16 multiply, launched by `_dequant_path` | The sites window on D3 (graphs off, Python stacks; attributed only where launches per step match) |
| The graphs-off window launches the same kernels per step as the graphed one, for most names | The first sites window: the record lists every name that differs |
| Turning decode graphs off from the recorder thread is safe on 4 ranks (every rank votes the same) | The first sites window on DeepSeek: every rank's `graphs_switched_off` true, no error file, the engine keeps serving |

## Prompts like the benchmark's: what the trace holds (measured 2026-12-03, CPU container, AgentX venv, offline cache)

- `semianalysisai/cc-traces-weka-062126`: 393 rows (sessions); columns `id`, `models`, `block_size`, `hash_id_scope`,
  `requests`; each request `t`, `model`, `in`, `out`, `hash_ids`, `api_time`, `type`, `ttft`. **No text and no token
  ids**: lengths and block hashes only.
- The harness (agentx-harness 1.0.14) makes the tokens itself: aiperf's `PromptGenerator`
  (aiperf/dataset/generator/prompt.py) samples each hash id's block from a token corpus (`assets/shakespeare.txt` by
  default; a `coding_content` generator also exists) with a per-hash-id random generator seeded from the run's seed
  (42), through the model's tokenizer; the loader is aiperf/dataset/loader/semianalysis_cc_traces_weka.py.
- So "the same token ids the benchmark sends" means calling that generator in the container (the AgentX venv, the
  model's tokenizer, seed 42) for the chosen requests. Not built yet; until then the job's prompts stay repeated
  English text, and acceptance length from them is not the benchmark's.

## Host sampling on Modal (measured 2026-12-03, CPU container)

`nsys status --environment`: "Linux perf_event_open syscall available: Fail", "CPU Profiling Environment
(process-tree): Fail" (kernel 4.19.0-gvisor); a busy Python loop under `--sample=process-tree --python-sampling=true`
gave no sample tables. So the recorder samples the host itself (`host_sampling`), Python frames only.

## Prompts from the benchmark's own requests (measured 2026-12-03, CPU container; lead's ruling)

`prompts: "agentx"` runs infra/launcher/agentx_prompts.py with /opt/agentx/bin/python in the engine image: the same
`agentx profile` flags the benchmark passes, then aiperf's own resolve_config, plan, run seed and public-dataset
composer (nothing of the harness copied). Each request is built as the harness sends it: the trace's context mode is
`deltas_with_responses` (all 9,843 conversations), so a request is every earlier turn's new messages, each followed by
the server's reply, then its own; a `reset_context` turn starts a fresh history. **First turns are exact** (nothing of
the server's in them). **Later turns are labelled "replies approximate (deltas_with_responses)"**: the earlier replies
are filler text of the recorded length (the turn's max_tokens, which the server generates in full); their content is the
model's own in the benchmark and can't be known offline. The model's chat template is applied, and each scenario takes
the requests closest to its length, exact first turns first.

DeepSeek-V4.1-Flash, build of 16:20 (runs/profile-dsv41-h200x4-1203/agentx_prompts_build.json; file on the results
volume /results/prompts/agentx/deepseek-ai--DeepSeek-V4.1-Flash-50fc71b329551c8c.json):

- harness 1.0.14, seed 42, scenario agentx: 9,843 conversations (subagents included), 98,827 turns, 198 s.
- Built length against the trace's own input length (requests that have one):

| Kind | n | median | p10 | p90 | min | max |
|---|---|---|---|---|---|---|
| exact first turn | 211 | 1.067 | 1.000 | 1.067 | 1.000 | 1.078 |
| replies approximate | 200 | 1.018 | 1.001 | 1.169 | 1.000 | 1.564 |

- Picks: 512 tokens: 64 exact first turns, built 478 to 542 tokens (median 478). 100,000 tokens: 32 exact first
  turns, built 98,424 to 101,613 (median 100,606.5). Every record lists each request's kind, conversation, turn,
  built length and the trace's length.

### Where the first turns' extra 6.7% comes from (measured 2026-12-03, 40 first turns with a trace length)

runs/profile-dsv41-h200x4-1203/agentx_prompts_decompose.json. For DeepSeek-V4.1-Flash every first turn is one user
message with no system prompt and no tools; its length splits into:

- **the harness's message text, tokenized by the model's tokenizer**: within -25 to +6 tokens of the trace's input
  length over the 40 (the harness writes each hash block as tokens, decodes them to text, and the text is tokenized again);
- **the chat template: 30 tokens on every request** (built minus message tokens).
- **cache-bust marker: none** (the agentx scenario's cache-bust target is `none`, so no `[rid:...]` prefix is added
  when the request is sent).

The harness does not apply the chat template itself (`apply_chat_template` false): it sends the messages and the
server applies the model's template, so those 30 tokens are in what the engine reads, and the first turns are exact.
The median of 1.067 is 30 tokens on the many 448-token first turns (478 / 448). Each pick in the prompt file now carries
`message_tokens` and `template_and_system_tokens`, and the build carries these facts under `wire`. Not checked: that the
serving engine's chat template call uses the same defaults as `apply_chat_template(add_generation_prompt=True)`.

## Job P-2 (job B: P1-P3 on frozen-1203, the benchmark's own first turns, host sampled): prediction, before the run

Written 2026-12-03 18:11 PST (by `date`). Saved as runs/profile-dsv41-h200x4-1203/jobs/P-2.json: P-1's job with
`prompts: "agentx"` (exact first turns of the benchmark's requests: 512 -> built 478-542 tokens, 100,000 -> 98,424-101,613)
and `host_sampling` (the recorder now keeps copy calls, 92a77d8, so the idle splits at the call that ended it). Engine:
main a8ca317c's (this branch changes no engine file), setting frozen-1203, chunk 4,096, 4x H200, the same engine as B-1
and A-2. Run with `python -m infra.launcher.saved_job profile profile-dsv41-h200x4-1203 <params> --gpus 4 --records-home
<this checkout>` (low-priority lease), only when the lead places it in the 4-GPU queue (after the DeepSeek benchmark run
and the v2 reference job). For the v2 lane's ranking (prompt-reading kernels by name at depth) and v3 (the prompt steps'
idle).

| Scenario | Prediction | Wrong if |
|---|---|---|
| P1 (1 x about 478 tokens) | one step, at most 1.5x B-1's D1 step (14.37 ms): under 21.6 ms | 21.6 ms or more |
| P2 (1 x about 100,600; 25 chunk steps; windows at 4, 12, 20) | the late window's step at least 1.2x the early one's (attention reads a longer history) | late under 1.2x early |
| P3 (4 x 100,000) | its windows' steps within 10% of P2's at the same depth (one chunk per step either way) | more than 10% apart |
| P1, P2, P3: GPU idle per prompt step | under 3% of the step at every depth (B-1's decode: 0.55 of 14.37 ms, 3.8%; a prompt step is 10-100x longer with the same host work) | above 5% of any window's step |
| P2: the idle split | at least 80% of the idle matched to a call (before the launch, or launched and waiting), not "not matched" | "not matched" above 20% of the idle (the copy calls did not close the gap in the split) |

## Jobs T-1A and T-1C (DeepSeek at the benchmark's own traffic regimes): prediction, before the run

Written 2026-12-03 18:56 PST (by `date`). Why: the bench lane's traffic shares of our DeepSeek frozen-1203 c16 load
(ledger run fixedbench-deepseek-v4-1-flash-h200x4-1203, stream accounting; source
runs/fixedbench-deepseek-v4-1-flash-h200x4-1203/analysis/traffic_shares_c16_ours_frozen1203.json; client side: chunk
gaps by batch in flight, 41 keys, idle 1.7%) put **58.7% of busy time in decode at 3-11 users holding 86k-221k tokens,
41.1% in mixed steps (4-11 replies while a 76k-221k prompt is read), 0.25% in prompt-only steps**. The profile's
scenarios sit elsewhere: D1/D3 hold 512 tokens, D4 32 users at 100k, P1-P3 are prompt-only, and M1 (job C) never ran
on DeepSeek. So jobs P-1/P-2 cover 0.25% of the traffic; these two cover 0.784 (the nine largest keys: 0.470 decode, 0.314 mixed). Both: setting
frozen-1203, chunk 4,096, the benchmark's own requests (`prompts: "agentx"`, the closest lengths), the host sampled,
one engine start each, main a8ca317c's engine (the benchmark run's). Saved as runs/profile-dsv41-h200x4-1203/jobs/T-1A.json
and T-1C.json; queued behind P-2 (low priority, `saved_job --after`).

| Shape (key, its share, the client's mean gap) | Prediction | Wrong if |
|---|---|---|
| T-1A D4@b6p169690 (decode/6/169690, 0.153, 27.0 ms) | driver's step median within 25% of the client's gap: 20.2-33.7 ms | outside |
| T-1A D4@b6p108854 (decode/6/108854, 0.085, 26.6 ms) | 20.0-33.3 ms | outside |
| T-1A D4@b4p170492 (decode/4/170492, 0.080, 21.3 ms) | 16.0-26.6 ms | outside |
| T-1A D4@b11p105945 (decode/11/105945, 0.079, 45.8 ms) | 34.4-57.3 ms | outside |
| T-1A D4@b10p164901 (decode/10/164901, 0.073, 44.0 ms) | 33.0-55.0 ms | outside |
| T-1C M1@b6p75719 (mixed/6/75719, 0.086, 73.2 ms) | mixed step median 54.9-91.6 ms | outside |
| T-1C M1@b11p76994 (mixed/11/76994, 0.082, 97.6 ms) | 73.2-122.0 ms | outside |
| T-1C M1@b11p176002 (mixed/11/176002, 0.076, 106.8 ms) | 80.1-133.5 ms | outside |
| T-1C M1@b6p214741 (mixed/6/214741, 0.070, 78.0 ms) | 58.5-97.5 ms | outside |
| Every window: GPU idle per step | under 5% of the step (B-1: D4 1.5%, D2 2.2%) | 5% or more in any window |
| T-1C: acceptance length in the mixed windows | 1.0: no draft accepted while a prompt is read (as Inkling M1, run 1) | above 1.2 |

If the steps are inside, the v2 lane ranks DeepSeek's kernels at these shapes (by each key's share), not at D1/D3; if the
mixed windows accept no drafts, 41% of the benchmark's busy time runs without speculative decoding, a scheduling lever
for the v3/v2 queue (measured, not assumed, by the T-1C acceptance column).

Run order and checkout of T-1A, T-1C, P-2 (2026-12-03 19:12 PST, by `date`): the lead ordered T-1A, then T-1C, then P-2,
behind the v2 reference job and the DeepSeek quality job (60-minute bound on the latter). This branch now holds main
4e650b35, whose engine/ differs from a8ca317c's (1,499 lines from the merge train), so the three jobs run from a detached
checkout of a0ac7525 (/home/gaurav/Work/Compilers/autoresearch-claude-profile-frozen: engine/ identical to a8ca317c's,
which the DeepSeek benchmark run served from); params, results and records stay in this checkout (--records-home).
