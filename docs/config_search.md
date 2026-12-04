# Config search: tune the engine's own settings before crediting agents (lane G11)

**Why.** InferenceBench (arXiv 2607.20468): agents given 2 h on an H100 beat default vLLM but lose to a plain
hyperparameter search, because they lock onto one framework and test few configurations. Our loop only had agent lanes
writing changes, measured against the engine's *default* settings. Two costs: easy wins a setting gives were left to
agents (or missed), and an agent's gain could be a setting change in disguise, credited as a lever.

**What it does.** A `config_search` step (`arc/config_search.py`, called by the orchestrator):

1. **Search space = settings the engine and harness already expose**, each declared once (`KNOBS`) with its values,
   `numerics` (can it change the math applied to a request?) and `change` (`restart` or `live`). Today's harness
   passes `max_batch`, `chunk`, `gmu`, `prefix_cache`, `enable_overlap`, `draft_tokens` (arc_engine.json) and
   `ARC_ROUTER_MODE` (env; a gpt-oss fidelity probe, not a speed setting, so it is declared `off` and searched only
   when the operator's settings list it under `on`); the engine also exposes CUDA-graph buckets, graph modes and
   the expert backend, declared `wired: False` until the worker passes them through. Unsure about numerics means
   `numerics: True`; the cost of a wrong "True" is one fidelity gate, the cost of a wrong "False" is an unchecked
   numerics change. Operator settings (`state/operator.json`, key `config_search`) override values, budget, repeats
   and which knobs are `off`/`on`; no constant lives in the code path.
2. **Budgeted successive halving** on short measured points of the run's own workload (its concurrency points, the
   judge's metric: geomean p90 interactivity, TTFT within 10% of the incumbent). Candidates: every one-setting change
   of the incumbent, plus the combination of each setting's best value after rung 0. Each rung doubles the point
   duration and keeps the top 1/eta. **Noise** is the incumbent measured `repeats` times; a candidate only counts as
   better when it beats the incumbent by more than that spread (and `min_gain_pct`). **Stop rule:** the budget (a
   point that would cross it never starts, and the confirmation's cost is held back from the screening), no candidate
   above the noise band at a rung, or one survivor, which is then confirmed against the incumbent with interleaved
   repeats. **Every setting of a combination must earn its place:** the confirmed combination is measured again without
   each setting (weakest first); one whose removal costs no more than the noise is left out (`dropped` in the record),
   and the rest are checked again. The time for this is held back before a combination is tried; a check that cannot
   finish adopts nothing. A search whose smallest useful form does not fit its share spends nothing and records why. The share is
   `budget_frac` of what is left of the run's budget *and* timeline (whichever is smaller).
3. **Gates.** Numerics settings enter the space only when the run has a fidelity gate (the reference oracle);
   otherwise they are refused and recorded. The adopted configuration is committed to the integration branch's
   `arc_engine.json` and measured with the normal engine job; the existing `judge` checks fidelity + accuracy (needed
   for numerics changes), the SLO, reliability and speed, and any of its rejections stops the adoption. A search point
   whose engine failed or whose load is not valid counts as an error, never as a score. If it fails on fidelity, the speed-only part of the winner is tried instead.
4. **Credit.** The adopted measurement becomes the run's baseline (`baseline()` reads `config_baseline` records in the
   loop stream alongside integrations), so every lever is judged against the tuned engine, and lanes branch from the
   tuned `arc_engine.json`. Records: stream `tune` (`config_point` per measurement, `config_rejected` per adoption
   the gate refused, `config_search` per search with the refused settings, noise, spend and decision), stream `loop`
   (`config_baseline`, the adopted measurement), a `decision`, and one KB `measurement` finding per search
   (structured: the first-rung gain of every setting, the noise, the pick, the refusals).
5. **When.** Before the winner pass and the agent lanes (so levers are proposed and judged on tuned measurements), and
   again after an integration that moved the metric by at least `retune_gain_pct`, with a smaller budget share.

**Dry-run tests (mock engine).** The mock engine now responds to its settings (a planted best, deterministic noise
per repeat; defaults measure exactly as before). Tests: finds the planted best; refuses a numerics setting with no
fidelity gate (and a failing one through the gate); never spends past its budget; a lever that only re-does a setting
is confirmed against the untuned baseline and neutral against the tuned one.

**Limits today.** (1) Every real point is its own engine job, so a restart (`restart_s`, 300 s) dominates: the
smallest search with numerics settings (3 incumbent repeats, 1 candidate, the 9-point confirmation held back) needs
about 2.4 h of the deployment at one concurrency point, and a full one (~30 points) 4-5 h. On the default $25 / 4 h run the share is too small and the search records "budget" and
spends nothing; it pays for itself on long runs until (b) below lands. (2) When the winner fails fidelity the fallback
drops *every* numerics setting, not just the one that failed. (3) The adoption is not yet a steering proposal the
owner can veto. (4) Parallel layout and router placement stay with the planner (arc/planner); "decode steps per
turn" is not a setting this harness exposes.

**GPU plan (later, needs the lead's word).** (a) Wire `decode_batch_sizes`, `decode_graph`, `expert_backend` through
`resin_worker.py`. (b) A `sweep` job mode: one container, one engine start per restart-group, live settings changed
in place, many short points per job; this cuts the per-point restart (the dominant cost of real search points).
(c) First real run: gpt-oss-20b on 1x H200, AgentX fast, budget share 15%: compare tuned-vs-default on the full
harness and re-judge the last run's confirmed levers against the tuned baseline to measure the mis-credit.
