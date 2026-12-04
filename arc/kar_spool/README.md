# arc-spool: kar's GPU jobs through the GPU-job spool

In a product run, kar's driver and its agents run inside the lane's sandbox, where there are no Modal credentials
and no network. Every GPU job kar needs goes out as a request to the run's GPU-job spool. The orchestrator validates
the request, runs it on Modal with its own credentials, and answers with the results and a signed `job_verdict`.
The interface is `docs/gpu_jobs.md`.

## Usage

kar's driver runs in its own sandbox (`agents.kar_driver_argv`). That sandbox sets `HOME=RUN`, `ARC_HOME`, `ARC_RUN`
and `ARC_AGENT`, has no Modal credentials and no state folder, and allows the user namespaces the agents' views need.
Its command:

```sh
python -I $ARC_HOME/arc/kar_spool/launch.py run RUN --agent claude --lanes N [budget options]
python -I $ARC_HOME/arc/kar_spool/launch.py eval TASK cand.py --backend arc-spool:H200
```

In product mode the launcher refuses to start unless kar's checkout is on a read-only mount, as the driver's sandbox
mounts it. Run the launcher by path. `python -I` ignores `PYTHONPATH`, `PYTHONDONTWRITEBYTECODE` and every other `PYTHON*`
variable, and puts no script folder on `sys.path`. So `launch.py` puts its own repository root there and stops
bytecode writes itself. kar comes from `$KAR_REPO`, else `arc.agents.KAR_REPO`. Without `-I`,
`python -m arc.kar_spool.launch` works too. Product mode is the default (`mode.py`).

`arc-spool:GPU[:MAX_BOXES]` takes options as `--backend-opt key=value`: `image`, `profile_image`, `cache=1`,
`max_usd`, `timeout_s`, `overhead_s`, `wait_s`, `poll_s`, and `env.NAME`; in dev mode also `run`, `agent`, `home` and
`verify_key`. `backend.py` lists them with their defaults.

## One request from the orchestrator: `orchestrate`

```sh
python -I $ARC_HOME/arc/kar_spool/launch.py orchestrate --task TASK --run RUN --cmd init|run|gap|profile|eval \
    --minutes M --agent claude --lanes 1
```

1. Before anything imports the task, the launcher checks where it came from (`provenance.py`). It accepts:
   - a folder inside kar's own checkout, on a read-only mount; or
   - a task the orchestrator signed: `task.manifest.json` (each file's size and sha256), `task.sig` (Ed25519 over the
     manifest's canonical JSON, under the run's verify key), and a signed `kar_task` ledger record naming the folder
     and the manifest's sha256.

   It refuses anything else, every folder an agent can write included. A signed task's files are hashed again right
   before kar loads them.
2. `init` creates the kar run RUN: the evaluator's proof, calibration and the baseline's profile. `run` does the same,
   then drives a team of agents. `gap`, `profile` and `eval` run kar's own command on the task's baseline.
3. `RUN/result.json` gets the status, the reason and, for a kar run, the best candidate's id and kernel path. Over
   the scored shapes it also gets the weighted mean `ref_us` (baseline), `best_us` and `floor_us`, kar's measured
   `speedup` and the best's fraction of speed of light (`sol`). The exit status is 0 when the command succeeded.
   kar is stopped 30 s before the minutes run out, the way `kar stop` stops it, so the result is still written.

## The data-only task layer: `orchestrate --data-only`

With `--data-only` (off by default), kar's driver imports and compiles none of the task's code (`data_only.py`).
It runs under `arc/kar_guard.py`, which refuses any import or compile of anything in the run folder or the lane's
clone.

- **Where kar reads task code.** kar's driver goes through `Task.attr` for:
  - the shape lists (`shape_list`);
  - the op model's bytes and flops functions (`kar/sol/gap.py`'s floors, used by gap tables, profiles and
    speed-of-light figures);
  - a task-defined score and a judge's output parser.

  Its lint also parses candidates. The reference, the inputs, the baseline, the canaries and every candidate already
  run in kar's job worker, a GPU job through arc-spool.
- **The metadata job.** `task_meta.py` runs in a narrower view (`arc/sandbox_nest.py`): everything read-only, kar's
  run hidden. It evaluates the shape lists and the op model on every scored and nearby shape, and prints JSON. That
  JSON must have a fixed shape and size, and must match the task files kar freezes (`task_sha`).
- **The record.** `RUN/task_meta.json` keeps the data the run was made with, and its sha256. A later driver refuses
  data that differs from it, or a record that no longer matches its own hash.
- **What the driver is served.** `Task.attr` returns the shape lists and op-model lookups from that data, and
  refuses anything else. A task-defined score or judge parser is a function of what kar measures, so no table can
  hold it; such a task is refused before anything of it runs, and the data may hold exactly the task's shape lists
  and op model. `Task.activate` puts no task folder on `sys.path`, and kar's lint parses source as data under a
  neutral name.
- **Only on the kar it was checked against.** The layer installs only on kar 0.3.0 whose files listed in
  `KAR_PINNED` (`spec.py`, `lint.py` and every driver-side caller of `Task.attr`) have the pinned sha256. Another
  kar may read task code where these patches do not reach, so the inventory has to be redone first.

## The sandbox split: kar's driver and its agents

kar's driver checks verified GPU results and scores candidates; kar's coding agents are the ones scored. They share
a uid, so each agent runs in a narrower view of the driver's sandbox. The launcher installs this (`split.py`):

- **The queue** (`queue.py`) replaces kar's request server:
  - a lane's requests go in `ws/queue/in/<lane>/<rid>.req.json`, writable by that lane only;
  - answers go in `ws/queue/out/<rid>.res.json` and the heartbeat in `ws/queue/out/server.json`, both written by
    the driver only.

  A request's lane is its inbox; its id must start with `<lane>-`.
- **Each lane's tool** `./lanes/<lane>/kar` starts `client.py` by path under `python -I`. There is no in-process
  fallback: with a stale heartbeat it stops and says so. The workspace's own `./kar` sends agents to their lane's
  tool.
- **Each agent's command** becomes
  `python -I arc/sandbox_nest.py --kar-agent RUN LANE --home RUN/ws/home/LANE --ro arc -- <command>`, with that
  HOME. In that view:
  - the lane folder, the lane's inbox and the HOME are writable;
  - the rest of `ws` is read-only;
  - the run folder outside `ws` (state, ledger, candidates, verified results) is hidden.

The Modal backend is still the default for our development runs (`kar/bin/karl`). This backend is used only when a
command names it.

## Why a plugin

kar (`kernel-autoresearch-public`) is another team's code, and the sandbox mounts it read-only. So the backend lives
in this repository and is installed at runtime. `install.install()` wraps `kar.backends.make` and
`kar.backends.parse_spec` in the current process. kar always calls both through the module, so the CLI, the runner,
a run's session and the task validator all accept `arc-spool`, and every other backend spec still goes to kar's own
code. The launcher installs the plugin and then runs `kar.cli.main`.

It refuses kar's `--detach`, because that restarts kar as `python -m kar`, which does not load the plugin.

## What one job does

1. `kar.backends.remote.pack` bundles the job: the harness, the task folder, the candidate and the supervisor's spec.
2. The bundle and `job_entry.py` are staged under `runs/<run>/spool/<agent>/inputs/<name>/`. The backend then
   appends a `job` request with `inputs_from: "spool"`, holding one of `max_boxes` local slots until the answer
   comes.
3. In the box, `job_entry.py` does what kar's Modal function does, using kar's own code from the bundle. It unpacks
   the bundle, runs kar's supervisor (which enforces kar's per-phase and total limits), and packs the job folder into
   `job.tar.gz`. If the box sends SIGTERM, it still packs whatever is there.
4. The backend checks the verdict (`verdict.py`):
   - the Ed25519 `sig` verifies under `runs/<run>/keys/job_verdict.pub`, and the backend refuses that key if its
     file or folder is writable from inside the sandbox;
   - the verdict names this request and agent, and the `request_sha256` and `inputs_sha256` of what the driver sent;
   - `job.tar.gz` matches the verdict's output manifest.

   It then unpacks the folder with `remote.unpack` and returns `remote.result`, the same dict a local job returns.
5. How answers map to kar's statuses:

   | Answer | kar result |
   |---|---|
   | `timeout` | `timeout` |
   | `cancelled`, or `failed` without a job folder | `error` |
   | `spool_refused` or `over_budget` | raises `BackendError` |
   | a verdict that fails a check | `error`, and nothing from that job is used |

   If the process stops (`kar stop`, then exit) or no answer comes within `wait_s`, the backend writes a `cancel`
   line. Every job folder gets a `spool.json` that records the request, its hashes and the verdict.

`info()` uses signed records only: the run's newest `gpu_info` record (or a verdict's `gpu`) that names a GPU of the
run's type, else one small info job, checked like every job. It keeps the answer in memory, never in a file the
agents next to the driver could write.

## No credentials

kar's driver imports task code and starts agents. It must never be able to reach a Modal token. The launcher and
the backend refuse to start if `MODAL_TOKEN_ID`, `MODAL_TOKEN_SECRET`, `$MODAL_CONFIG_PATH`, `~/.modal.toml` or
`~/.modal.toml` under the account's home folder is visible (`credentials.py`). This matches the lane's sandbox, which
builds the environment from scratch and mounts nothing from the user's home, so inside it none of those exist. The
check only looks at whether they are present; it never reads their contents.

## Tests

```sh
/home/gaurav/anaconda3/bin/python -m pytest -q arc/tests/test_kar_spool.py
```

The tests run on the CPU against a fake orchestrator (`arc/tests/kar_spool_fake.py`) and need no Modal account and
no GPU. kar's worker needs CUDA, so the fake replaces only the worker command in the bundle and fakes `nvidia-smi`.
Everything else is the real code: the bundle, the entry script, kar's supervisor and its limits, the spool and the
verdict checks.

The end-to-end tests run `kar eval` on kar's toy rmsnorm task through the launcher twice: once in-process, and once
inside a bubblewrap sandbox laid out like a lane's (skipped when bubblewrap is missing).

`arc/tests/test_kar_spool_orchestrator.py` runs the backend against the real orchestrator side, dry:
- intake, scheduling, cancel and signed verdicts in `arc/orchestrator.py` and `arc/gpu_jobs.py`;
- the local driver `infra/launcher/gpu_job.py`, a bubblewrap box with no GPU and no network.

A dry run takes no GPU lease and uses no Modal. The test is skipped where that code (`arc/gpu_jobs.py`) is not in the tree.
