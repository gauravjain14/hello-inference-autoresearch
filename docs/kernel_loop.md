# The kernel loop

The kernel loop makes the stack find slow kernels, write the work for them, run it, check it, and keep only real gains.
Nobody has to ask. It is **off by default** (`spec.kernel_loop.enabled`, settings in `arc/kernel_spec.py`).

**Status, 2026-12-03:** it runs by itself, round after round, on the mock engine (no GPU). It has **not** run on a GPU.
What that still takes is at the end.

## One round

1. **Profile.** The engine as it is now: time of each op ("site"), the shapes it really runs, and its floor.
2. **Rank.** Gaps are sorted by seconds lost per hour of served traffic, against the floor.
3. **Write tasks** for the largest gaps. Each task starts from the best kernel so far.
4. **Run kar** on them, side by side.
5. **Check** each candidate: right results, planted faults, fidelity, accuracy, review, and its own measured time.
6. **Merge** one at a time, gate the combination, and measure the engine again. If it got worse, take the merge back.
7. **Start again** from that new measurement: new times, new floors, new gap list.

In the same round it looks at what kernels cannot show: tokens per step, what stalls what, batching, fusion, one large
kernel instead of many, prefetch, host time, expert balance. Each comes with the most seconds it could save, and goes to
the normal lanes as a lever. If the number was never measured, the lever is "measure it", with no promised gain.

## What ran by itself before this branch, and what was missing

Line numbers for "before" are `main` at 1eaf747; for "now", this branch.

| step | before | missing | now |
|---|---|---|---|
| profile | `arc/accounting.py:74`, one row per phase | per op, with shapes; a check that it is of this engine | `kernel_loop.py` `build_profile` :101, `profile` :298 |
| which engine op a kernel belongs to | nothing | a map the tracer can use | `map_sites` :556, `arc/briefs/ksites.md` |
| shapes from traces | nothing | a tracer, also inside CUDA graphs | `infra/launcher/kernel_trace.py` |
| floor | per phase, spec-sheet numbers (`accounting.py:54`) | per op, from rates probed on this GPU | `kernel_probe.py`, `kernel_tasks.py:66` |
| rank by seconds lost | levers only (`orchestrator.py:1126`) | gaps against floors | `rank` :401 |
| write the task | an agent, if it chose to (`arc/briefs/kernels.md`) | the stack | `write_task` :693, `kernel_tasks.py:230` |
| the reference | an agent wrote it, unchecked | a check against what the engine really returned | `reference` :777, `kernel_check.py:261` |
| run kar | only on an agent's spool request (`orchestrator.py:1426`) | a trigger | `turn` :219, called from `orchestrator.py:2345` |
| op test | kar's own | a second, separate one with planted faults | `kernel_check.py` |
| speed | the whole engine only (3% or 20% of a phase) | the op's own time, and never kar's claim | `judge` :1021, `compare` :171 |
| engine runs the new kernel | an agent wired it by hand | a binder that proves it was called | `infra/launcher/kernel_slots.py` |
| merge and gate | `integrate` (`orchestrator.py:2223`) | nothing: reused | same, with its own tag |
| after a merge | accounting per phase | floors and gaps again; rollback of a small regression | `merge` :1062, `roll_back` :1099 |
| stop | "no open levers" | numbers for every gap | `closing_numbers` :51, `stopping` :607 |
| after a crash | levers, merges, jobs | kernel tasks | every step looks for its own record; `settle` :241 |

Changes in the orchestrator are about 20 lines: it creates the loop, calls `turn()` once per round, lets a kernel task's gate add
its own verdict, and does not end a run while `more()` is true. The engine worker has one call (`kernel_slots.hook`).

**A bug in main, found by the kill tests and fixed here** (`arc/agents.py` `merge`). When a stop or a crash interrupts a
merge, the merge is undone. Merging the same commit again then did nothing, because git counts it as already merged. The
run would have recorded the change as merged while it was not in the engine. This affects every lane, not only kernels.

## Which ops become one kernel

This is a search, not a fixed choice (`arc/kernel_groups.py`). Each round puts these next to each other:

| approach | what it is |
|---|---|
| `kernel` | one op on its own |
| `fusion` | a region (an engine function that runs several ops) as one kernel |
| `megakernel` | a region with 60% or more of the kernel time |
| `split` | a fused region that stopped improving: one op back on its own, with the fused kernel taken out |

Each is worth the seconds it could save, times how often that kind of change has worked in this run. The first guess is
1 in 2 for one op, 1 in 3 for a fusion and 1 in 4 for a megakernel; measured results move it. An op and the region around
it are never open together. Every task, lever and merge carries its `approach`. Levers that agents propose can get one from
`kernel_groups.approach_of`. The full list of names is `kernel_groups.APPROACHES`.

## What came from Together's post

Their numbers are theirs; we have not checked them.

| their point | here |
|---|---|
| time kernels on real inputs | **Added.** The tracer records real calls of the engine. The task's scored shapes, kar's timing and our check run on them, and our check times real against random. Shapes with no recording stay random, and say so. The decision is still the op's time in the live engine. |
| several agents share a board | **Added in part.** Three kar agents work on each task and share kar's own board. A run-wide board of measured facts goes into every task when it is written. **Not added:** messages between tasks while they run; kar's agents cannot see outside their own task. |
| search which ops to fuse or split | **Added**, as above. |
| expert strategies and a knowledge base made it worse | Kernel tasks carry measured facts only: no strategy text and no knowledge base. |

## Why a result can be trusted

- **kar's claim decides nothing.** The gain is the op's time in the engine, before and after, with one fixed set of
  weights. (A faster engine spends its time differently. Without fixed weights, a kernel nobody had touched looked 6%
  faster in the mock run. Found and fixed while building this.)
- **Noise is measured, not assumed.** Kernels the change did not touch show how much two measurements differ. A gain must
  be at least 2% and twice that noise. If untouched kernels moved over 8%, the measurement is void and taken once more.
- **The correctness check must be able to fail.** Each time, the same candidate with seven planted faults is run too. If
  one fault passes, the check is void. Shapes the kernel is not scored on are tested as well.
- **The task cannot be loosened.** Shapes, inputs, tolerance, floor and rules are written by the stack and hashed. The
  reference must reproduce outputs recorded from the engine.
- **The new kernel must really have run.** The engine reports which bound kernels it called. If the new one is missing,
  nothing was measured.
- **A new kernel's time is found.** The site map knows the old GPU kernel's name. A name never seen before counts for the one
  op that changed, once.
- **kar's output is data.** Its file must be a plain file inside its own run folder. It is checked for forbidden calls,
  and runs only in a box with no network.

## When it stops

A gap ends in one of two ways, and both need numbers. A written reason alone is refused (`closing_numbers`); "at the
limit" and the like are refused by name.

- **Closed:** measured within 10% of a floor that was probed on this GPU. A spec-sheet floor never closes a gap. If a
  kernel beats its floor, that floor is wrong: it is probed again, and the gap cannot close on it.
- **Stopped, still open:** `no_progress` (3 attempts in a row with no accepted gain, with the best gain measured),
  `too_small`, `attempts`, `could_not_run` (nothing was measured, so it says nothing about the kernel) or
  `waiting_on_review`. Each is listed in the report with the seconds it still costs.

A stopped gap opens again when its numbers move by 10%, or when it grows. When kernel attempts stop paying, the loop also
proposes changing what surrounds that kernel. `all_at_floor` is the only verdict that means done.

Bounds: open tasks (2), rounds (12), tasks per gap (8), tries per task (2), money (30% of the run's budget), and
kar's time (60 minutes per task).

## Files

| file | what it does |
|---|---|
| `arc/kernel_loop.py` | the loop, the gate's kernel rule, merge and rollback, the rules for ending a gap |
| `arc/kernel_tasks.py` | floors, and the kar task folder |
| `arc/kernel_check.py` | the correctness check; runs in a box |
| `arc/kernel_probe.py` | the GPU's real rates; runs in a box |
| `arc/kernel_groups.py` | the search over groupings, and the approach names |
| `arc/kernel_structural.py` | what costs time outside single kernels |
| `arc/kernel_mocks.py` | the mock engine's kernels and planted outcomes |
| `infra/launcher/kernel_trace.py`, `kernel_slots.py` | in the engine: the tracer and the binder |
| `infra/launcher/kernel_smoke.py` | the cheapest GPU proof |
| `arc/tests/test_kernel_loop.py`, `test_kernel_loop_dry.py` | fast tests; whole runs through the real orchestrator |

State is in the ledger stream `kloop`.

## What still needs a GPU

None of this has been run. Every step needs the lead's word, because it costs money. Times are limits or guesses, not
measurements; prices are $4.99 per H200-hour.

**Needed first, no GPU:** merge lane K's kar launcher (`merge-lane-k-kar-spool-9`). Without `arc/kar_spool/launch.py`, every
kar request on main is refused, and the loop ends with `could_not_run`.

| # | proves | command | GPU time |
|---|---|---|---|
| 1 | the probe, and the check with a right and a wrong BF16 kernel, on a real H200 | `python -m infra.launcher.kernel_smoke --dir runs/kernel-smoke-1 --gpu H200 --rid kernel-smoke` | about 3 min, $0.30 |
| 2 | the tracer: shapes inside captured graphs, recorded calls, op times; the binder on a real engine | create a run (below) with `"max_rounds": 1, "max_open": 1, "kar_minutes": 1`, then `python -m arc.orchestrator RUN` | up to 3 h, $15 |
| 3 | one whole task: kar, check, gate, merge, measured again | the same with `"kar_minutes": 60` | up to 4 h, $20 |
| 4 | that rounds build on each other | `"max_rounds": 4, "max_open": 2` | up to 16 h, $80 |
| 5 | several GPUs (4x H200): sites and floors per rank, collectives | the same on 4x H200 | up to 12 h x 4, $240 |

To create the run for 2 to 4 (the lanes are off, so only the kernel loop changes the engine):

    python -c 'from arc import runs; from arc.spec import RunSpec; print(runs.create(RunSpec.model_validate({
      "model": "openai/gpt-oss-20b", "budget_usd": 100, "timeline_h": 24, "workload": {"kind": "fixed", "isl": 1024,
      "osl": 256, "conc": [1, 8], "duration_s": 120}, "lanes": {k: False for k in ("kernels", "step", "sched", "runtime",
      "specdec", "arith")}, "kernel_loop": {"enabled": True, "budget_usd": 80, "max_rounds": 1, "max_open": 1}})))'

## Only designed, or known to be short

- **Ops that are not plain functions of tensors.** The binder replaces an op whole, so the new kernel must take the same
  arguments. An op that reads weights from its object, or takes non-tensor arguments, needs a small wiring change that no
  code here writes. Such a task fails loudly at the gate.
- **Prepared weights and shared workspaces.** A kernel that wants its weights in another layout has no place to build it.
- **Fused tasks need regions.** A fused kernel replaces an engine function that already runs those ops and returns one
  tensor. A group that no function covers stays a lever for the lanes.
- **Recordings are limited.** A call with over 64 MB of inputs is not recorded, so an op that takes its weights as arguments
  (a large MoE) has no recorded outputs, its reference cannot be accepted, and it gets no task. This is the first thing to
  fix with a GPU. Recordings over 16 MB check the reference only; the task then runs on random inputs.
- **The engine's own timing load** is one prompt of real text, not the user's traffic.
- **The expert lookups of a MoE.** Its floor should count the experts a batch really touches. The trace field exists
  (`touched`, `bytes`); nothing fills it on a GPU yet, so a floor may come out too high. Then kernels beat it, and the loop
  says the floor is wrong.
- **FP8 peak** is taken as twice the measured BF16 peak.
- **A review that blocks** waits for an owner, as it does for every change. The loop carries on with other kernels.
