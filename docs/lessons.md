# Lessons from the DeepSeek-V4.1-Flash on 4x H200 run → where the product encodes them

Written by the lead on 2026-12-02 from the first night of the run. Each lesson goes in exactly one of five places:

- **Phase order** in the orchestrator. It can't be skipped.
- **Check**: a gate, a preflight, or an invariant in the code.
- **Default**: a setting that applies unless the user changes it.
- **Knowledge base (KB)**: a finding tied to its evidence, stored per model family and hardware. The orchestrator
  treats it as a prior that new data can overturn.
- **Setting**: the owner's business choice, made per run or per organization. The engine never treats it as truth.

The acceptance test for the orchestrator is a dry-run replay of this scenario. It must make the right first moves by
itself: plan, calibrate, measure the real workload, account for the time, then attack the largest measured gap.

| # | Lesson | What happened | Encoded as | Status |
|---|---|---|---|---|
| 1 | Start with a first-principles deployment plan: GPU count, TP/EP/DP-attn/PP/CP, PD and attention-FFN disaggregation, KV tiers, with the reasons | DeepSeek's 4x H200 ADP4/EP4 setup was chosen by hand; the owner had to ask for a planner | Phase order (phase 0 `plan`) | in progress (lane P backend, lane U UI) |
| 2 | Never put operator limits into the product | The 5-GPU workspace cap leaked into the spec and UI | Setting (operator queue), removed from the product | in progress (lanes P, U) |
| 3 | Calibrate the harness against a published reference before trusting any comparison | Fast mode read 31% low; official mode reproduced InferenceX within 2% | Phase order (calibration before engine work) and a check (calibration error reported) | built (phase 4) |
| 4 | Measure the real workload and account for its time **before** staffing optimization lanes | Decode was optimized first; AgentX turned out prefill-bound and decode-starved (measured at 00:55, ~5 h in) | Phase order: no lever lane starts until the workload-regime time accounting exists | **to build** (lane P) |
| 5 | Rank levers by measured share × gap to the floor | The prefill kernels (MoE 35%, indexer 22%, GEMM 20%) were found late | Check in lever ranking | partly built; tie it to #4 |
| 6 | Compare only like with like: same mode, warmup excluded, same hardware | TTFT read 1.9 s when warmup was included, 1.2 s without | Check (`arc/agentx_metrics.py`, mode tags) | built |
| 7 | Seed from the best existing kernels, then beat them with our own | Our stand-ins were 7x slower than vLLM's Hopper path | Default (kernel lanes start from the best open implementation; ledger tags each kernel's origin) | in progress (lane K) |
| 8 | Fidelity: no regression against the last accepted engine on top-K KL (short rows) and top-1 (long rows); exclude rows both engines fail; accuracy within CI. The reference's own A/B band is information only | A k3 of 0.81 on gpt-oss came from tail tokens and two degenerate prompts; vLLM is deterministic on short chats and non-deterministic on long ones | Check (merge gate) and KB (estimator behavior) | built |
| 9 | An independent review of each merge, plus a negative control for anything touching the KV cache or captured graphs | Reviews found an empty-table crash (K1) and two mixed-step bugs; the negative control exposed a test blind spot (dropped DSpark commit) | Check (merge gate) | built (manual); automate in the gate |
| 10 | A rank-local error must travel through the collective, and every rank's error must be reported | An `IndexError` on one rank looked like a GPU trap on another, and only rank 0's error was shown | Check (shared runtime) | in progress (lane M) |
| 11 | Cheap preflights before expensive loads | Two 16-minute model loads were wasted: the dataset was unreachable offline, and an observer thread copied memory during graph capture | Check (preflight phase) | partly built; generalize |
| 12 | Don't pay for measurements whose outcome is already known; stop searches at plateau; batch gates | The 4,096-cap run was stopped; the c64/c128 sweep of the stage-1 engine was stopped | Default (loop policy) | partly built |
| 13 | GPU scheduling: atomic multi-GPU leases, priority order, anti-starvation, one driver per run folder | Hold-and-wait with 3 idle GPUs; two kar drivers on one folder | Check (lease library, driver lock) | built |
| 14 | Optimize for the user's real traffic; a benchmark's rules (for example AgentX's forced acceptance length) apply only to that benchmark | The spec-dec plan had been anchored on AgentX's rule | Default | built (spec field) |
| 15 | Speculative decoding: use the model's best existing drafter, with no ablations unless asked | Owner's decision | Setting (`specdec` lane off by default) | built |
| 16 | Fidelity strictness (KL threshold) | 1e-5 was too tight; vLLM itself doesn't meet it | Setting | built |
| 17 | Code quality: Resin modularity, PR-quality code, shared-code flags default off until a gate, nothing special-cased to a benchmark | Owner's standing rule (and the OKC bar) | Check (review rubric in the gate) | built (manual rubric) |
| 18 | No stopping at targets: stop only when no scope remains, or on budget or time, and report the open gaps | Owner's definition of autoresearch | Phase order (stop rule) | built |
| 19 | Status every 30 minutes, measured numbers only, never claimed ahead of the ledger | The owner saw no updates for hours | Default (check-in cadence) and a check (claims come from the ledger) | built for the lead; give the orchestrator the same |
| 20 | Model and hardware facts: Resin's DeepSeek and Inkling runners are Blackwell-only; vLLM's H200 recipe uses an FP8 indexer cache, BF16 `wo_a`, FP8-128 MoE activations and 128-token replay; AgentX at 142k median context is prefill-bound; capping prefill at 8,192 measured worse on DeepSeek/AgentX before the mixed step | Measured tonight | KB, with evidence links | **to build** (KB store, lane P) |

## What gets built next (after the planner)
1. **The KB store**: `arc/kb/`, one record per finding with model family, hardware, evidence, date, confidence and
   who measured it. The orchestrator reads it when planning and ranking, and writes to it after each run.
2. **Phase-order enforcement for #4.** Lever lanes are refused until a time-accounting record exists for the run's
   workload regime.
3. **An automated independent review in the gate (#9)**: a fresh reviewer agent gets the diff and the rubric (#17),
   and its findings block the merge until they're fixed or accepted.
4. **The acceptance test**: a dry-run replay of DeepSeek on 4x H200 under AgentX. It checks the orchestrator's first
   ten decisions against this table.

## Added 2026-12-02 12:30 (lead)
| 21 | An isolated fidelity spike may be numerical bistability, not a bug. Before calling a regression, run a stability probe: the same row at other prompt lengths and other attention paths | chat02 position 33: KL 12.6 at 34/40 tokens and 0.01 at 69 tokens on the same code, with a flip by attention path too; row 32 diverges alone through MoE routing at layers 17-21. It was first read as a causal leak introduced by batch 1 (it wasn't), and staffed as a bug hunt | Check (the gate's automatic stability probe on isolated-position findings) and KB (bistable positions per model) | to build (lane A, batch 4) |

## Added 2026-12-02 21:18 (lane L2, from the owner)
| # | Lesson | What happened | Encoded as | Status |
|---|---|---|---|---|
| 22 | The loop continues after launch on live traffic: nobody knows the traffic in advance, so a deployed engine is watched and re-optimized when its traffic changes | The loop ended at the report; the owner pointed out that the traffic the engine was optimized for is a guess until it is served | Phase order: a live run's `watch` phase runs profile, drift test, re-run proposal, child run (its own plan to report phases, gated against the deployed engine on the new trace), deploy proposal, canary, then promote or roll back, and back to `watch` with the new reference. A deploy cannot skip the canary, and a re-run cannot skip the gates. Check: a drift alert needs k consecutive trusted windows that are both real (KS, alpha derived from `false_trigger_days`) and material (`shape_shift`, a change of measured envelope, or a regime flip), with at least `n_min` valid requests; garbage never counts (`docs/live_loop.md`) | in progress (lane L2): profile, drift and latency tests, re-run proposal and the canary's per-window verdict built; the `watch` phase process, re-runs starting from the parent's commit, steering types (lane S), release actuator (lane G5) and app (lane U) to build |
