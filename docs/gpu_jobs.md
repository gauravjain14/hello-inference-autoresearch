# GPU jobs through the spool (interface spec)

Status: lane P, 2026-12-02 (revised with lane K's twelve requests). Orchestrator side: `arc/gpu_jobs.py` (rules),
`arc/orchestrator.py` (intake, scheduling, verdicts), `infra/launcher/gpu_job.py` (the driver). kar's `arc-spool`
backend is lane K's.

## Why
Code a lane writes (a kernel, a benchmark, a kar task) is untrusted. It runs in the sandbox (`arc/sandbox.py`) with no
network and no credentials. Work that needs a GPU therefore can't start a Modal job itself. It **asks the
orchestrator**, which validates the request, runs it on Modal with its own credentials under the run's GPU lease and
budget, and returns the results through files the agent can read but not write.

## The request
One line in the agent's own spool, `runs/<rid>/spool/<agent>/requests.jsonl`, normally written by
`lane_tools job --run R --agent A --spec job.json`. The request id is `j-<agent>-<seq>`.

```jsonc
{"seq": 7, "cmd": "job", "args": {
  "name": "moe-b32-eval",                      // [A-Za-z0-9._-]{1,64}
  "image": "cuda-torch",                       // a name in the operator's image catalog
  "inputs_from": "spool",                      // "commit" (default) or "spool"
  "inputs": ["bundle-0007"],                   // files or folders, relative to the source (below)
  "workdir": "bundle-0007",                    // an input, or a folder inside one: the command's working directory
  "command": ["python", "entry.py", "--shape", "b32"],   // argv, never through a shell
  "outputs": ["results/*.json", "**/*.nsys-rep"],        // globs under the workdir, collected after the command ends
  "progress": "progress.json",                 // optional: a file under the workdir, copied to live/ while running
  "gpu": {"type": "H200", "count": 1},
  "max_seconds": 900,                          // the command's own time limit
  "max_usd": 2.0,                              // the most this job may cost, start-up and collection included
  "env": {"KAR_SHAPE": "b32"},                 // optional: plain settings only
  "cache": true,                               // optional: the agent's compiler-cache volume at /cache
  "commit": "<40 hex>"                         // with inputs_from "commit": set by the lane tool to the clean HEAD
}}
```

**Input sources.**
- `"commit"`: the files as they are in `commit`. The commit must be on the agent's branch, and the lane tool requires a
  clean tree.
- `"spool"`: the files under `runs/<rid>/spool/<agent>/inputs/`. This folder is writable by the agent, so bundles
  can be built per job with nothing committed, and several jobs can be in flight at once.

Either way, the orchestrator **snapshots** the inputs into a folder of its own when it reads the request. It opens
every path component without following links, and refuses links, devices and FIFOs. Later changes to the source
don't reach the job.

**Cancel.** A spool line `{"cmd": "cancel", "args": {"request": "j-<agent>-<n>"}}`, normally written by `lane_tools
cancel`. An agent can cancel only its own jobs.
- A queued job ends `cancelled` without running.
- A running job gets SIGTERM, then the grace period, then its outputs are collected, and it ends `cancelled`.

## Validation
Each rule is checked when the request is read. A failure records `spool_refused` with the reason (`lane_tools wait`
shows it), and nothing runs.

| Field | Rule |
|---|---|
| `name` | `[A-Za-z0-9._-]{1,64}` |
| `image` | a name in the catalog |
| `inputs` | 1–32 relative paths, without `..` or `.`; they exist in the source; at most 256 MB and 5,000 files in total (operator: `job_input_mb`, `job_input_files`); no links, submodules or special files |
| `workdir` | an input, or a folder inside one |
| `command` | 1–64 strings of at most 4,096 characters; argv only; `command[0]` has no `=` and no leading `-` |
| `outputs` | at most 32 relative globs without `..` (every path in a request, and every input and output name, must be printable: no escape sequences, newlines or bidirectional controls) |
| `progress` | optional; a relative path |
| `gpu` | `type` is the run's GPU type; `count` is between 1 and the run's GPU count |
| `max_seconds` | 10–3,600 (operator: `job_max_seconds`) |
| `max_usd` | above 0; at most what the agent has left under `lanes.max_job_usd`, after its finished jobs and the jobs it still has queued or running (their `max_usd` is **reserved**) |
| `env` | at most 20 names `[A-Z][A-Z0-9_]{0,63}`, values up to 1 KB. Refused: names that look like a credential (`KEY`, `TOKEN`, `SECRET`, `PASSW`, `AUTH`, `CRED`, `COOKIE`), or that steer the runtime (`LD_*`, `PYTHON*`, `MODAL_*`, `NVIDIA_*`, `CUDA_VISIBLE_DEVICES`, `PATH`, `HOME`, `TMPDIR`, and the cache paths the orchestrator sets) |
| `cache` | true or false |
| `commit` | with `inputs_from: "commit"`: a full sha on the agent's branch, and the clone's `.git/config` is the one the orchestrator wrote |

## Images
The catalog is `gpu_jobs.DEFAULT_IMAGES`; the operator's `state/operator.json` key `job_images` adds or replaces
entries. Agents can't define images. Each entry is `{base, python, apt, torch_index, pip}`.

| Image | Base | Contents |
|---|---|---|
| `cuda-torch` | `nvidia/cuda:12.8.1-devel-ubuntu22.04` (the default of kar's own Modal backend) | Python 3.11; torch from the cu128 index; numpy; `cuda-python>=12.6,<13` |
| `cuda-profile` | the same base | as `cuda-torch`, plus apt `cuda-nsight-systems-12-8` and `cuda-nsight-compute-12-8` (nsys, ncu) |

Modal builds each image once and caches it, so its package versions stay fixed after the first build.

**Checked on Modal, 2026-12-02** (three jobs on 1x H200 through this driver, under a `lane-p-*` lease; 17-25 s of
box time each, $0.09 in all):
- `cuda-profile` builds and runs: torch 2.11.0+cu128 sees the H200 (`NVIDIA H200`, driver 620.70.06, cc 9.0, as
  each verdict's `gpu` records); nvcc compiles; `nsys` 2024.6.2 (at `/usr/local/cuda/bin/nsys`) profiles, and its
  `.nsys-rep` comes back as an output.
- No network (`Network is unreachable`), and the command's environment is exactly `PATH`, `HOME`, `LANG`, `LC_ALL`,
  the request's `env` and the cache paths.
- The cache volume persists: the second job read the file the first wrote.
- **Profiler counters are exposed** (no ERR_NVGPUCTRPERM): `ncu --clock-control none` on 1x H200 reported
  `dram__bytes_read.sum`, `sm__cycles_elapsed.avg` and `sm__throughput.avg.pct_of_peak_sustained_elapsed` (9
  passes). `ncu` 2025.1.1 with its default settings fails with "Failed to lock GPU clock frequencies": a Modal
  container cannot lock clocks, so always pass `--clock-control none` (ncu then warns that frequencies were not
  fixed; compare A/B runs within one job).

**What a job can see of Modal** (checked 2026-12-02, a job on 1x H200 through this driver, $0.012): the command
runs as root in the container and can read every process's environment, including `/proc/1/environ`. The Modal
variables there are identifiers only: `MODAL_TASK_ID`, `MODAL_SANDBOX_ID`, `MODAL_IMAGE_ID`, `MODAL_REGION`,
`MODAL_CLOUD_PROVIDER` and `MODAL_CONTAINER_ARGUMENTS_PATH`; no variable is named like a token, secret, key or
identity (no `MODAL_IDENTITY_TOKEN`; the sandbox is created without `include_oidc_identity_token`). There are no
Unix sockets (`/proc/net/unix` is empty and none is on the filesystem), and no network. The file
`MODAL_CONTAINER_ARGUMENTS_PATH` names (`/__modal/.container-arguments/data.bin`) is empty in a sandbox (0 bytes,
root-owned, 0644; checked in a CPU-only sandbox); the rest of `/__modal` is start-up markers, Modal's in-container
tools (`modal-sandbox-fs-tools`, `pty-shell`, `cuda-checkpoint`) and a debug shell, with no credential: nothing to
strip. The same run confirmed the forgery fix: the job wrote
a B300 GPU list and `rc 0` into `/job`, left a process rewriting them, and exited 3; the driver reported exit 3 and
the H200 it had read before the job ran.

## Execution
- **Where it runs.**
  - A **Modal Sandbox** in the run's app `arc-run-<rid>-job`, so billing attributes the spend to the run.
  - `block_network=True`, no secrets, no Modal client inside. GPU `<modal type>:<count>`, 4 CPUs and 32 GB per GPU.
  - Dry runs use a local bubblewrap box instead (no GPU, no network) through the same driver.
- **The box.**
  - Inputs land in `/job/work/` under their relative paths, and the command runs in `/job/work/<workdir>`.
  - Its environment is built from scratch: `PATH`, `HOME=/job/work`, `LANG`, the request's `env`, and with `cache`:
    `TRITON_CACHE_DIR`, `CUDA_CACHE_PATH` and `TORCHINDUCTOR_CACHE_DIR` under `/cache`.
- **The time limit.** The box's lifetime is the shorter of `max_seconds + 150 s` and the time `max_usd` (or the
  run's money left) buys at the list price, so **a job never costs more than its `max_usd`**. The command gets the
  lifetime minus 150 s: 30 s of grace and 120 s for start-up and collection. Then:
  - At its limit (or on cancel) the command's process group gets SIGTERM; 30 s later, SIGKILL.
  - The outputs are collected either way.
- **Nothing the job can write decides its record.** Before any input or command is in the box, the driver reads
  the GPUs itself (`nvidia-smi` in its own exec: name, driver, compute capability, memory) and keeps the answer. The
  exit status is the wrapper process's own (the sandbox API's return code, or bwrap's exit), the wrapper exiting
  with the command's status; timeout and cancel are judged by the driver's own clock and actions. Files in the box
  (stdout and stderr tails, outputs) are data only.
- **While it runs**, `results/<agent>/<request>/live/` holds the last 64 KB of `stdout.txt` and `stderr.txt` and a
  copy of the `progress` file, refreshed about every 20 s. A `job_started` record marks the start: the lease is held
  and the box is up.
- **Scheduling.** The run's jobs run in parallel, up to `job_parallel` (default 4) and the run's GPU count, each
  under the operator's GPU lease. When the run's money left (after the running jobs' reservations) can't cover a
  queued job's `max_usd`:
  - it waits while other jobs are running;
  - otherwise it ends `over_budget`.

  Queued jobs of an agent that has ended are cancelled. Lane jobs yield like gates: a higher-priority caller stops
  them, and they run again from the start, with what is left of their `max_usd`.
- **Restarts.** Each Modal box is tagged `arc_run`, `arc_request` and `arc_attempt`. An orchestrator that starts
  again charges any attempt an earlier process launched and never accounted its whole box lifetime (an upper bound
  of its cost: a `job_interrupted` record), stops the run's orphaned boxes by tag, and queues the job again with what
  is left of its `max_usd`.
- **Cost** is the box's measured lifetime at the list price (`arc.spec.GPUS`) times the GPU count. Billing reconciles
  it like any other job of the run. In dry runs the cost is simulated and nothing is spent.

## The result
**Files.** They are in `runs/<rid>/results/<agent>/<request>/`, a folder **read-only inside the agent's sandbox**,
written only by the orchestrator:
- `outputs/`: the collected files. At most 1 GB and 2,000 files (operator: `job_output_mb`, `job_output_files`).
  Only regular files, under names that stay in the folder.
- `stdout.txt` and `stderr.txt`: the last 64 KB of each.
- `live/`: as above, while the job runs.
- `result.json`: the verdict record, as written to the ledger.

**Ledger.** Stream `jobs`, written only by the orchestrator. Record kinds:
- `job_requested`, with `request`, `agent`, the normalized `job`, `commit`, `request_sha256`, `inputs_sha256`, and
  `inputs` (count and bytes);
- `job_cancel_requested`;
- `job_started`, with `attempt` (1, 2, ...): one per attempt, so a run again after a yield writes its own;
- `job_yielded`, with that attempt's `attempt`, `seconds` and `usd` (the next attempt runs on what is left of
  `max_usd`);
- `job_interrupted`: an attempt cut off by an orchestrator restart, charged its whole box lifetime;
- `job_verdict`;
- `gpu_info`, once per run, from the first job to run: `gpu` as in the verdict, with its own `sig` and `mac`.

A refused request is a `spool_refused` record in stream `spool` with `request` (`j-<agent>-<seq>` for a job line,
`c-<agent>-<seq>` for a cancel line) and `why`.

The `job_verdict` fields:

| Field | Meaning |
|---|---|
| `request`, `agent` | the job |
| `status` | `ok` (exit 0) · `failed` (non-zero exit, or an infrastructure error in `reason`) · `timeout` · `cancelled` · `over_budget` |
| `rc`, `reason` | the exit code; why, when it isn't `ok` |
| `seconds`, `usd`, `simulated` | the box's lifetime, its cost, and whether it was a dry run |
| `gpu` | `[{name, driver, cc, memory}]`, from `nvidia-smi` before the command ran |
| `outputs`, `outputs_note` | `[{path, bytes, sha256}]`, and what was skipped |
| `stdout_sha256`, `stderr_sha256` | of the 64 KB tails in the results folder |
| `request_sha256` | `sha256(_canon(args))`: the spool line's `args`, canonical JSON (`arc.ledger._canon`) |
| `inputs_sha256` | sha256 of the sorted lines `relpath NUL sha256(file) LF` over the snapshot |
| `results`, `app`, `cache_volume` | the results folder (relative to the repo), the Modal app, the cache volume (if any) |
| `mac` | the orchestrator's HMAC (`arc/signing.py`) |
| `sig` | **Ed25519** (hex) over `arc.ledger._canon(record minus t, mac and sig)` |

**The public key** is `runs/<rid>/keys/job_verdict.pub`: 64 hex characters and a newline. Its folder is mounted
read-only into the run's sandboxes, so a driver can check a verdict, or a copy of `result.json`, without the private
key (`state/job_verdict_key`, never mounted).

**Waiting.** `lane_tools wait --request j-...` prints the verdict, the refusal, or the job's state (`queued`, `running`
or `spooled`).

## Spend caps and owner alerts
Each cap applies to one lane agent and to the whole run, for both kinds of spend:

| Spend | Per lane agent | Per run | Enforced by |
|---|---|---|---|
| Model API (agents' tokens) | `lanes.max_agent_usd` | `lanes.max_api_usd` (or derived: `RunSpec.api_cap()`) | the model-API proxy: an upper bound reserved before each request, settled to its `usage` |
| GPU jobs | `lanes.max_job_usd` (default $20) | `budget_usd` (shared with gates and every other job) | the job runner: `max_usd` reserved at intake (agent) and at launch (run) |

- **Alerts.** At 80% (`approaching`) and 100% (`reached`) of each cap, the orchestrator records a `spend_alert` in
  the `alerts` stream; a request refused at a cap counts as `reached`. Each threshold fires once per scope. Scopes: `agent:<name>:api`, `run:api`,
  `agent:<name>:jobs`, `run:budget`. They appear in `GET /v1/runs/{id}/alerts`, the event stream and the
  orchestrator's log.
- **`lane_tools budget --run R --agent A`** shows the agent its API spend (from its proxy) and its GPU-job spend and
  reservations (from the ledger), against its caps.

## kar on this interface (for lane K)
- kar's driver and its agents run inside the lane's sandbox. KAR_REPO is mounted read-only. kar's agents reach the
  model through the same proxy and are charged to the lane agent.
- kar's GPU backend `arc-spool`, for each evaluation:
  1. writes the bundle under `spool/<agent>/inputs/<bundle>/`;
  2. runs `lane_tools job` with `inputs_from: "spool"`;
  3. waits with `lane_tools wait`;
  4. reads `results/<agent>/<request>/`;
  5. checks the verdict's `sig`, `request_sha256` and `inputs_sha256` if it wants to.
- `kar stop` and process exit send `lane_tools cancel`.
- GPU details for `info()`:
  - `spec.json`: the GPU type and count;
  - `arc.spec.GPUS`: the compute capability;
  - the `gpu_info` record, and each verdict's `gpu`: the name and driver.

## Not in scope here
- Network at run time (dataset downloads). Pre-stage data in the image, or ask the operator.
- Any volume other than the agent's own compiler cache.
