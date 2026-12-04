# GPU smoke jobs: the pass rules

Status: lane G4, 2026-12-02. This file is written, and committed, before either job has run on a GPU. A rule below changes
only in its own commit, and that commit says why.

## Why
Before these jobs, nothing showed that the product works on a GPU. Every end-to-end test of the launcher runs on the
mocks (`arc/mocks.py`, `arc/tests/test_launcher_dry.py`). The engine's CI runs CPU tests only
(`engine/resin/.github/workflows/python-checks.yml`, `tests/runtime`). Both jobs below are short and cheap, and they
are meant to run nightly. Each one ends in PASS or FAIL. Its verdict lists every check, with what the check saw.

Tool: `infra/launcher/gpu_smoke.py`. Settings: `infra/launcher/gpu_smoke.json`. Rules as code: `arc/smoke.py`.
Verdicts are written to `state/gpu_smoke/<label>-<time>.json` in the canonical checkout.

## Job 1: the product, end to end (`gpu_smoke.py product`)
The tool sends the settings' fixed spec to the running launcher (`POST /v1/runs`, the route the app uses). It then waits
for the run to end. It never sends a stop or a signal: the run ends by its own `max_rounds` setting. Then it applies
the rule below to the run's ledger, its report and the GPU lease log.

The spec:
- `openai/gpt-oss-20b` on 1x H200;
- a fixed workload: ISL 1024, OSL 128, concurrency 1, 60 s per point;
- GSM8K subset n=20;
- mock lane agents, so no model-API spend: everything that runs on a GPU is real, and only the agents' code edits
  are stand-ins;
- `max_rounds: 1`, so exactly one round;
- the kernels lane off: a mock kernels lane would also start kar and a lane GPU job through the spool, which this
  smoke does not cover;
- a budget of $10, a hard cap far above the expected cost.

The product under test is whatever the canonical checkout holds (`runs.start` runs `arc.orchestrator` from `ARC_HOME`),
served by the launcher on `127.0.0.1:8431`. The verdict records that checkout's commit, and whether it was clean.

**Before it starts (preflight; any failure means no run and no spend):**
- The launcher answers, and its OpenAPI `RunSpec` has `max_rounds`. Without it, the run would not stop after one round.
- The canonical checkout has lane P's GPU guard (`arc/remote_end.py`). Without it, check P5 cannot pass, so the run
  would spend money on a known FAIL. There is no override.
- After the run is created, `runs/<id>/spec.json` holds `max_rounds: 1` and `dry_run: false`.

**PASS only if every check holds:**

| # | Check | Exactly what is read |
|---|---|---|
| P0 | Launched through the product API, with the smoke's spec | `spec.json` matches the settings' spec in model, hardware, workload, `max_rounds`, `lanes.agents` and `dry_run: false`. The control stream has `run_created`, then a `priority_set` with `default: true`. Only `POST /v1/runs` writes that pair. |
| P1 | The engine phase ran on the real GPU | `phase_done` for `engine` exists, and its `gpus` is a list of the spec's count of names, each containing `H200`. The engine's `job_done` (tag `engine`) has rc 0, a Modal `app_id`, no `mock` and no `error`. Every round-0 `ours` point has `gpu_names` that are all H200, and a finite `p90_intvty` > 0. |
| P2 | At least one gate verdict with real numbers | At least one `gate_verdict` whose orchestrator signature verifies (`arc.signing.verify`). Its verdict is `confirmed`, `neutral` or `rejected` (not `failed`). It has a finite KL (`fidelity.kl_k3_mean`, or `fidelity.practical.short.kl_topk_mean`) and a finite `perf.delta_pct`. It has at least one point, and every point has a finite `p90_intvty` > 0, a finite `p90_ttft` > 0 and `gpu_names` that are all H200. Its job's `job_done` (tag = the gate request) has rc 0, a Modal `app_id` and no `mock`. |
| P3 | The report was written | `runs/<id>/report.md` exists and is not empty. The last `phase_done` for `report` names that path. The report has no dry-run banner, and it has a `Spend: $` line. |
| P4 | Spend was recorded | The report phase's `spend_usd` is > 0 and ≤ the budget. The lease log has at least one lease labelled `run-<id>-`. Their leased GPU-hours are > 0. None is still active, and none is lost (owner dead, no release). |
| P5 | Every GPU lease was released only after Modal confirmed the app stopped | For every lease labelled `run-<id>-<tag>`: the lease has a `release` line. There is a `job_end_confirmed` record (lane P's guard) for that tag's app (the `app` of the latest `job_start` with that tag before the release). The record has `modal_gone: true`, was not confirmed by a person (`confirmed_from_this_computer` false), and has at least two looks. Its time is at or after that `job_start` and at or before the release line. Times are whole seconds. |
| P6 | The run ended by its own rule, with an intact ledger | After the last `orchestrator_start`, the control stream has `run_done`, and no `run_failed`, `run_stopped`, `run_refused`, `run_budget` or `run_timeline`. The loop's last `stop` has verdict `max_rounds` (or `at_floor` or `no_open_levers`, which can only come earlier). Exactly one `round_done` exists. `ledger.verify` holds for every stream. |

Not part of the rule (recorded as information): the gate's verdict itself, which is noise-dependent at 60 s; the
billed spend, which `modal billing report` shows about an hour later (`gpu_smoke.py check <id>` adds it); the numbers'
values beyond being finite and positive.

**What a PASS does not prove:**
- Real lane agents (Claude) were not exercised.
- Neither were multi-GPU layouts, AgentX's long-context load, or a full-length run.
- A PASS is one run on one day.

**Expected cost** (1x H200 at $4.99/h list). This is an estimate, scaled from run `gpt-oss-20b-h200x1-1202-001304`'s
measured job minutes:

| Job | GPU minutes | Cost |
|---|---|---|
| reference | ~7 | |
| calibration | ~4.5 | |
| engine, with its 300 s diagnostic pass | ~12 | |
| one gate | ~5 | |
| **Total** | **~28** | **~$2.40** |

- Wall time is 45-60 min plus any wait for a GPU lease. The run waits at lane priority, as `/v1/runs` runs do.
- If the gate is `confirmed`, the cost goes up. At concurrency 1, noise alone can do this: a 5% faster p90 TTFT counts.
  - A mock lane's first attempt may then be blocked by the (mock) review on purpose, and the lane gates again: about
    +5 min.
  - The merge is re-gated with the diagnostic pass: about +12 min.
  - In all: up to about 45 GPU-min, about $3.80.
- Later nights reuse the reference and calibration (`arc/reuse.py`, same key): about 17 min, about $1.40.

## Job 2: the engine's CUDA tests (`gpu_smoke.py engine-tests`)
The tool runs pytest on 1x H200 through `infra/launcher/resin_gpu_tests.py`, on the product image with the tested
checkout's `engine/resin`, under a GPU lease.
- Each file runs in its own pytest process, killed after `file_timeout_s` (600 s). One hung test then costs its own
  file's timeout, not the job's hour; pytest-timeout is not in the image.
- A file starts only if its timeout still fits in the Modal function's `timeout_s` (5400 s) less 180 s. A file that
  doesn't fit is listed as not run, and the result still comes home.

The files are every match of the settings' globs, resolved in the tested checkout and listed in the verdict:
- `tests/test_*cuda*.py` and `tests/test_*_gpu.py`: the runtime's CUDA tests;
- `models/cuda/tests/test_*.py`: every CUDA model test.

**PASS only if every check holds:**

| # | Check | Exactly what is read |
|---|---|---|
| E0 | The tested code is named | The commit of the tested checkout is recorded, and `git status --porcelain -- engine/resin` is empty there. |
| E1 | It ran on the real GPU | The job's `nvidia-smi` names exactly one GPU, `NVIDIA H200`. |
| E2 | Nothing failed | Every file's pytest rc is 0. There is no `FAILED` and no `ERROR` line; a file killed at its timeout gets an `ERROR` line. The summary line (the sum over the files) says some tests passed. |
| E3 | Every file ran | Every selected file has at least one `PASSED` or `SKIPPED` line. A file with none was not collected, or was not run because the job's time ran out. |
| E4 | Not vacuous | At least one test passed. Once `infra/launcher/gpu_smoke_baseline.json` exists, no file passes fewer tests than it lists, so a test that starts skipping fails. The baseline is written only on purpose (`--write-baseline`, from a result whose E0-E3 hold; an older one is renamed, never overwritten), never by a nightly run. |
| E5 | The GPU lease was released only after Modal confirmed the app stopped | The result carries lane P's confirmation (`modal_gone: true`, at least two looks, not by a person), and the lease's release line is at or after it. Until lane P's guard is wired into this job, E5 fails. |

**Expected cost:** unknown until the first run. My estimate for 101 files is 35-70 min of 1x H200 ($2.90-5.80) the
first time, while kernels compile into the `arc-launch-kernels` cache, and less after that.
- That includes about 10-15 s per file to start a fresh pytest process (torch, CUDA, the engine's modules), about
  17-25 min in all.
- The Modal function's timeout (`timeout_s`, 5400) caps one run at 90 min, $7.50.

## Nightly
Both jobs run from the canonical checkout of main. Nothing is installed: a cron line for the owner to add, if wanted:
```cron
30 2 * * * cd /home/gaurav/Work/Compilers/autoresearch-claude && /home/gaurav/anaconda3/bin/python -m infra.launcher.gpu_smoke engine-tests --label nightly-engine && /home/gaurav/anaconda3/bin/python -m infra.launcher.gpu_smoke product --label nightly-product
```
