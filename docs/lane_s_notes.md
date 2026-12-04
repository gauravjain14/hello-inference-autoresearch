# Lane S notes: steering (handoff, 2026-12-02)

The owner's requirement (2026-12-02): what the autoresearch agent proposes must be editable and interruptible; the
product is driven by the user, not just watched. Zero-handholding stays the default; steering is first-class; the
correctness gates never relax because of it.

## Status
- On main since a239699 (17:47). The follow-up to the re-review is on branch `lane-s-steering`, **not merged**: it
  waits until run `inkling-2-mini-h200x1-1202-184257` has finished (the lead, 2026-12-02; see the product bug below).
  Before merging: check the run really ended (its control stream, not only that the process exited), rebase onto main,
  rerun the suites on that tree, and have a clean independent review of the follow-up.
- The launcher serves the API since lane P's restart on a239699 (~17:48). Lane U's run page drives it (steer card,
  Pause/Resume and Redirect in the header, command bar, Change the plan, the optimization queue).
- Tests: `arc/tests/test_steering.py` (unit and API, CPU, seconds) and `arc/tests/test_steering_dry.py` (two dry
  runs on the real orchestrator, about 5 min). Run with a fresh `--basetemp` and the no-delete retention options.

## How it works (code: `arc/steering.py`, `arc/api_steering.py`; API: docs/api.md "Steering")
- **Proposals** (`proposals` stream, orchestrator-only): `plan-<n>`, `levers-r<n>`, `lane-<agent>`, `merge-r<n>`.
  Each waits `window_s` (spec.steering.window_s, default 0; `POST /review-window`) for the owner, then the run accepts
  it (`by: "orchestrator", auto: true`).
- **Requests** (`control` stream, written by the API): the operator token and an owner on the owners list, signed with
  the operator secret like review acceptances (`arc/review.py`). Validated at the API (422/409/403/404) and again when
  applied.
- **Answers** (`steering` stream, orchestrator-only, byte-checked by the anchor): `steer_applied` (with `effect`;
  `partial: true` when a request failed after acting) or `steer_refused`, signed with the orchestrator's key.
- **Checkpoint**: `Orchestrator.check()` calls `Steering.checkpoint()` first: apply pending requests, stop vetoed
  agents whose grace period is over, hold while paused. A review window also polls requests.
- **Agents**: `arc/lane_tools.py` holds every call while the run is paused (100 s, then exit 3; `steering --wait`
  holds up to 9 min), and prints new direction on stderr, acknowledged in the spool (`seen`) and recorded as
  `agents/nudge_seen`: the proof of delivery the UI shows as `seen_by`. New agents get an "Operator direction" section
  appended to their brief. Reviewers get nothing.
- **Report**: `runs.interventions(control, steering)` lists every act with who, when, why and effect.

## Rules a change here must keep
- A vetoed lever never merges or reopens except by the owner (`set_lever` guard; `integrate()` filter; gate requests
  for it get verdict `vetoed`). A lever its round is merging can't be vetoed until the round ends (`merging()`).
- `conc` locks once calibration starts, `candidate` once the engine phase starts; any re-plan after the engine phase
  keeps the deployed candidate, the one saved when that phase started (in that phase's first `phase_start`, read by
  `steering.deployed_plan`; older runs: the last plan before the phase). Main (from a239699, until this branch merges)
  loses it when the new plan leaves it off its list.
- Nothing in a request is trusted until its signature verifies; a malformed or failing request is refused (or
  recorded as partly applied), never crashes the orchestrator.
- `spec.json` never changes: accepted plan edits are overlays read from the ledger (`effective_spec`).

## Product bug for lane P: a running run reads live code from the main checkout
Each run should use a pinned snapshot of its own code, taken at launch. Today a merge to main changes a run that is
already going, part by part, while its orchestrator keeps the old code in memory. Found by reading the code (main
f27420e, 2026-12-02) when ec31340 was about to merge under run 184257; a mixed run was not tested. What is read live:
- the lane tool: every agent runs `arc/lane_tools.py` from the main checkout, with all of `arc/` mounted from there
  (`LANE_TOOLS` and the read-only list in `arc/agents.py`), and it imports `arc/steering.py` afresh on every call;
- GPU jobs and the jobs' helper processes: new processes started in the main checkout (`infra.launcher.job`,
  `infra.launcher.gpu_job`; `cwd=ROOT` in `arc/orchestrator.py` and `arc/gpu_jobs.py`);
- the sandbox's start script (`arc/sandbox_exec.py`), for every agent;
- modules the orchestrator imports late (`arc.planner`, `arc.kb.registry`, `infra.launcher.registry`, `.job`);
- agent briefs and the review rubric, read when an agent starts;
- the run's integration branch, which starts from main's HEAD when it is first created, not when the run launched;
- everything, when a run is resumed (a new orchestrator loads whatever main holds then).

Until it is fixed, `arc/`, `infra/` and `engine/` on main are frozen while a run that matters is going (the lead).
A fix has to decide what a resume does (the pinned snapshot by default) and record the snapshot's commit in the
ledger, so the report can say which code produced the run. Nothing here is fixed on this branch.

## Open items
- Display only, from the last review of e27cd7f (nothing blocking; left so the reviewed code does not change again):
  - if the planner fails before the engine phase, the plan and its proposal show no layout until that phase starts,
    though the run will use the planned one (show the layout in force there);
  - an older run's corrected `deployment` can keep another layout's `pd_ratio`, `af_ratio` or `host_kv`, which the app
    reads first (drop them in `keep_deployed` when the layout changes);
  - an unknown launch pick that has its own label is not marked unknown in the label (the summary does say so).
- The engine job doesn't deploy the plan's layout yet: a candidate edit says "plan recorded; engine layout unchanged
  in this version" until lane P maps `spec.deployment` in `job_resin`/`resin_app` and sets `LAYOUT_FROM_PLAN` in
  `infra/launcher/registry.py` (lane P, after the launch, with a TP2/EP test).
- A lane's budget can only be lowered, before its agent starts: raising it needs per-agent caps in `caps.ApiMeter`.
- A paused agent spends about 7 model turns an hour (`steering --wait`); freezing agents (SIGSTOP) was ruled out
  because bwrap's `--new-session` puts them outside the process group and in-flight model calls would stall.
- Proposal ids repeat if the orchestrator restarts mid-round (the latest is shown; the ledger keeps both).
- Lane U's UI does not draw `lane-<agent>` proposals yet (brief note, budget).
- A nudge never changes the planner's numbers (it takes structured edits only); the effect text says so.
