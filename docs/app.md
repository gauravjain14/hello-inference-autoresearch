# The product app

Lane U, 2026-12-02. This is the customer-facing app for the autoresearch stack. A user brings a model, picks GPUs and a
budget, and launches a run. The stack then builds and tunes an inference engine for that workload. The app shows the
result against vLLM and SGLang on the same hardware, every optimization and its evidence, the correctness gates, the
live engine view, and an audit trail. The report it produces can be forwarded as is.

The working name is **Arc**. It lives in one place, `app/src/config.ts` (`PRODUCT.name`, `PRODUCT.tagline`). The
header, the page titles (`index.html` too, through a Vite plugin), the report footer and the Markdown export all read it.

## Run it
```bash
cd ~/Work/Compilers/autoresearch-claude
/home/gaurav/anaconda3/bin/python -m arc.launcher        # lane P's API on :8431 (usually already running)
/home/gaurav/anaconda3/bin/python -m arc.app_api         # the app's read-only additions on :8441
cd app && node_modules/.bin/vite                          # http://127.0.0.1:8440
```
**Demo server.** Demos and live runs use a built copy on **http://127.0.0.1:8442**, so a commit never hot-reloads a
page someone is using:
```bash
cd app && node_modules/.bin/vite build && node_modules/.bin/vite preview   # or: npm run demo
```
It proxies the same two APIs as the dev server. To publish new commits to it, run `vite build` again. Pages already
open keep working, and they pick up the new build on their next full load. The dev server (:8440) stays for
development.

`app/node_modules` is a symlink to `~/Work/inference/inference-observe/board/node_modules`, which provides Vite 8,
TypeScript and Playwright. Nothing was installed. Vite's cache is in `app/.vite-cache`, so the
board's `node_modules` is never written to.

Checks:
- `node_modules/.bin/tsc --noEmit -p .` checks types.
- `node scripts/evaluate.mjs [filter] [--widths=1440,1920] [--docs]` is the visual and interaction suite (below).

## Pages
| Page | Path | What it shows |
|---|---|---|
| Runs | `/runs` | Each real run's model, hardware, status and phase, its result against the reference in one sentence, spend against budget, and start time. Dry runs are hidden by default. A quiet **Show test runs** switch reveals them, and the setting is remembered. The page also has an empty state, a loading skeleton, an error state, and a partial-outage banner for when one of the two APIs is down. |
| New run | `/runs/new` | Seven steps: **Model, Hardware, Workload, Plan, Goal, Budget, Review**. The GPU count is the user's: "Let the plan decide" (the default), or a fixed number up to the hardware's scale-up domain (8 for an NVLink node, 72 for an NVL72 rack). The Workload step also takes the service level: tok/s per user and first-token time, p90. The **Plan** step is described below. A live **fit check** sits beside every step, debounced through `POST /v1/preview`. It shows the memory split per GPU (weights, working memory, KV cache, reserve), KV room, full-length sessions, $/h and the GPU-hours the budget buys. When a model doesn't fit, it says why, offers the GPU count that fits (if that is within the cap), and blocks Launch. **Advanced** is behind a disclosure: optimization lanes, the correctness gate, the agent caps, dry run, and a note. Prefill links such as `?model=&gpu=&count=` open on the Hardware step. |
| New run: Plan | `/runs/new`, step 4 | The deployment plan, full width. **Recommendation cards** for best at your service level (marked Recommended), best for latency, best for throughput and best for cost; a deployment that wins several categories shows once. Each card has the GPU count, the layout and its parallelism chips (TP, PP, EP, DP-attention, CP, prefill/decode and attention/FFN splits, each explained on hover), predicted tok/s per GPU, tok/s per user, first token and $ per million output tokens, and the KV tiers. **One chart** overlays the recommended deployments' predicted curves, with the service level shaded; a Table toggle gives its twin. The selected deployment's **why**: what limits each phase (HBM bandwidth, compute, NVLink, with its share of a step), a GPU layout map, memory per GPU and KV tiers. **All deployments considered**, sorted by throughput at the service level, each selectable. **How accurate is the planner**: predicted against measured results with errors and the mean error. In sample mode no error figure is shown at all, only "Calibration against InferenceX's published results appears when the planner service is live." **Use this plan** carries the choice to Review and into the launch spec (`deployment`). The plan comes from lane P's live `POST /v1/plan` (`arc/planner`). The planner's mean error against measured results (throughput, interactivity, first token) sits directly above the cards, and an **Extrapolated** tag marks any prediction outside its calibration data. Points the planner predicts past a cliff (`healthy: false`) are left off the curves. Its knowledge-base findings are under "What earlier runs found". When the endpoint is unreachable or `?mock=plan` is set, a clearly marked **sample planner** stands in, and it shows no calibration figures. |
| Run: Overview | `/runs/:id` | The headline result with the key figures, budget and time burn, the nine-phase progress with what the stack is doing now, recent ledger activity, and an optimization summary. |
| Run: Plan | `/runs/:id/plan` | The deployment the run's phase 0 chose: who chose it, the layout and its pools, the predicted point, the planner's error on this hardware, and any extrapolation. Also the **capabilities** turned on and off from the template engine's registry, each with its reason; the model features the registry matched; the engine settings it applied; and the findings the run recorded for the knowledge base. The Overview carries a compact Deployment card and a Capabilities card. |
| Run: Performance | `/runs/:id/performance` | The Pareto chart: throughput per GPU against p90 interactivity, yours against the reference, with the goal curve drawn. A Chart/Table toggle switches to the table view of every point, mode column included. Below it: the load-by-load comparison table, **Where the time goes** (each part of a step against its hardware floor, per load regime), the targets with met / not met / not measured, and time to first token by load. |
| Run: Optimizations | `/runs/:id/optimizations` | Every optimization lever, with filter chips for Merged, Measured, Testing, Proposed, Parked and Rejected. Rows expand to show the evidence, owner, branch, commit, gate and history. Kernel rewrites show before, after, speedup, hardware floor and correctness. Rows with per-shape benchmarks expand. **Lanes** lists every agent: its area, lever, state, turns, API spend and outcome. |
| Run: Correctness | `/runs/:id/correctness` | Output fidelity against the reference's own band, or against the gate threshold for launcher runs, with a per-change KL strip. Also accuracy against the reference and floor, every gated change (rows expand to steps and notes), with its **negative control** (whether the change's test failed with the bug planted) and its **verdict signature**. "Signed" means the orchestrator signed the verdict; it is shown as verified only once the launcher reports the signature checks out. Also the operator test runs. |
| Run: Live | `/runs/:id/live` | The inference-observe board embedded unchanged: Engine (Plate I on the collector feed) or Run figures (Plate II). A designed offline state appears when the board isn't running. |
| Run: Audit | `/runs/:id/audit` | Ledger integrity: every hash chain is re-verified on each load, and the latest hash per stream is shown. The records are filterable and searchable, and each expands to its JSON and hashes. Downloads: the report as Markdown, and the ledger as JSONL with hashes. |
| Results | `/results/:id` | One run's measured results against the reference engines on the same GPUs, for publishing. Sections: where it stands (the like-for-like headline and progress at that load); the throughput-against-interactivity chart; load by load (every load InferenceX publishes or we measured, with "Not measured yet" where our engine has no point); fidelity (GSM8K and the latest gate verdict); and what the loop did (gates, merges, optimizations). It refreshes itself every 30 seconds while the run is live, so points fill in as they are posted. Reached from the **Results** button on a run that has measurements. Screenshot: `docs/img/app_results_1440.png`. |
| Report | `/runs/:id/report` | A printable, shareable report: facts, result, chart, targets, optimizations, kernel rewrites, correctness, progress, and verification (stream hashes). **Print or save as PDF** uses a dedicated print stylesheet (A4). **Copy link** and **Markdown** are also offered. |

## Data
- **Launcher runs** come from lane P's `/v1` (`docs/api.md`) through the Vite proxy: `/api/v1/*` goes to :8431.
- **The lead's run, `dsv41-h200`,** comes from `arc/app_api.py` (`/api/app/*` goes to :8441).
  - It is served in the same shape as a launcher run.
  - It also carries `extras`: InferenceX's published vLLM and SGLang TP4 curves on 4× H200 (`data/infx`), the run's
    targets, and lane A's parity, KL and GSM8K records.
  - Its phases are derived from the first ledger record that shows each one done. They are marked `derived` and the UI
    says so.
- Requests for `/v1` changes that would remove these workarounds are in `docs/app_api_requests.md`.
- **Plan, capabilities, signatures, negative controls, findings and report limits** come from `GET /v1/runs/{id}` fields
  that lane P is adding. Until those land, `app/src/run-extras.ts` reads the run's ledger streams: `phases` (the plan
  phase's result), `capabilities`, `gate`, `negctl`, `alerts`, `kb`, and the report markdown's "Limits of this run".
- **Writes.** The app makes only three: launch (`POST /v1/runs`), stop and resume. Stop and resume each need a
  confirmation dialog.
- **The plan.** It comes from `POST /v1/plan` (live since 2026-12-02; the app reads the launcher's OpenAPI schema to
  find it). The sample planner in `app/src/mock/plan.ts` stands in only when that endpoint is missing, or with
  `?mock=plan`. Every figure from it is labelled **Sample**, and it shows no calibration at all.
- **No GPU cap in the product.**
  - The count goes up to the hardware's `max_gpus` from `/v1/hardware`: 64 H200, 8 per NVLink node; 72 for an NVL72
    rack.
  - The operator's limit queues a run rather than refusing it. Review says "This run will queue" and Launch stays
    enabled.
  - Only plan-only hardware (`launchable: false`, such as GB300 NVL72 or MI355X) disables Launch, with the reason.

## Steering
The owner's direction (2026-12-02): an app you act in, not a dashboard you watch. Every proposal the agent makes is a
live object you can change, and the run can be interrupted.
- **Overview, first card: Steer this run.** A free-text nudge to the whole run, with suggestions. Beside it, what is
  up next in the queue (veto in place). Below, your steering so far.
- **Header: Pause / Resume and Redirect.** Redirect opens the command bar aimed at the whole run, and sends a nudge
  plus a forced re-plan. **⌘K** (Ctrl+K) opens the same bar on any tab of a run: aim at the whole run, the plan, the
  queue or one optimization, or pick a quick action (pause, change the plan, reorder the queue).
- **Plan tab: Change the plan.** What each control changes is written next to it. The rules are in `src/controls.ts`. A
  control is on only if the tests that show what it changes are in `arc/tests/test_steering*.py`.
  - Loads: on until measuring starts.
  - Speed targets: change the plan, and so the layout saved when the engine phase starts, which the engine runs. Agents
    aren't told. On until the engine phase starts.
  - Deployment: read only in the app. The engine runs the layout saved when its phase starts.
  - Redirect: agents get the text; the re-plan happens in the loop.
  - Stop always works, in every phase.
- **Optimizations tab: Queue.** The agent's proposed and in-flight optimizations, in order.
  - Drag to reorder, or use the arrow buttons (keyboard).
  - Veto one (an in-flight one says Stop); vetoed ones sit below with Undo.
  - Nudge one: an inline composer with its own thread.
  - **Accept this order** accepts the queue as it is.
  - "Why the agent proposes it" opens the agent's reasoning.
- **Replies.** The run's responses (proposal history entries with an `effect`, and nudge effects) show inline under
  what they answer, as "Agent". Until a reply arrives: "Waiting for the run to respond". Requests not yet applied
  show as "N requests pending".
- **The API** is lane S's (`/v1/runs/{rid}/proposals`, `.../{pid}/edit|approve|veto`, `/nudge`, `/redirect`, `/pause`,
  `/resume`; the spec is in `docs/api.md`). `src/steer.ts` adapts its shape to the app's.
  - Writes carry `X-Arc-Operator-Token` and `by`. A sign-in dialog asks for your name and the token once per page, and
    keeps them in memory only, never in storage.
  - A 403 asks again. A 422 or 409 reason is shown at the field.
- **Tested against lane S's API** (lane-s-steering 4e2747c) on a staged launcher: a scratch `ARC_HOME`, a dry run only
  (mock agents, local jobs), stopped afterwards. `app/scripts/steer-staged.mjs` drives every control there: nudge,
  pause, resume, plan edit, plan nudge, redirect, queue reorder and veto. It refuses the real servers' ports; never
  point it at a real launcher.
- **Preview until lane S is live.** The app switches to the real API when the launcher's OpenAPI schema lists
  `/v1/runs/{rid}/proposals`. Until then (and always for the lead's run, which the launcher does not serve), steering
  runs a preview (`src/mock/steer.ts`):
  - The proposals are the run's real ones (its plan and its queue).
  - What you do is kept in this browser (`localStorage`, `arc.steer.<run>`) and is not sent to the run.
  - Every steering surface says so, and no agent reply is ever made up: the thread reads "Preview: no agent replies
    here".
  - `?mock=steer` forces the preview.

## What every number means (the honesty rules)
- **Headline result.** It compares your engine with the reference only like for like: the same load and the same
  measurement mode (fast or official).
  - If at least two reference points of that mode bracket your interactivity, the result is stated at equal
    interactivity, for example "2.1× vLLM throughput at 147 tok/s/user". The reference value is interpolated
    (log-log) between those two loads and never extrapolated. The interpolation is stated under the headline.
  - Otherwise the result is stated at equal load, for example "0.09× vLLM throughput at 16 concurrent users".
  - With no like-for-like pair, the app shows the raw measurement and says "No like-for-like vLLM measurement yet".
  - With no measurement at all, it says "No measurement yet".
- **Every point names its run.** Our points and our vLLM runs carry the run tag (and Modal app id) from the ledger;
  InferenceX's points carry their row id as `infx:<id>`. The Results page drops any point without one.
- **Our engine's curve.** Our latest points are joined by a line only when one engine build (commit) measured them
  all; otherwise they are separate dots, since a line would read as one engine's curve.
- **The lead's run at 16:30 on Dec 2.** It reads **0.42× vLLM throughput at 16 concurrent users (fast mode): 7,582 vs
  17,957 tok/s per GPU** (runs 20261202-132956-agentx and 20261201-204847-agentx-c16).
  - The engine's c1 point has no fast-mode vLLM point, so it isn't compared.
  - The chart notes that your engine's points so far are fast-mode measurements, while the published curves are
    official. It quotes vLLM's own gap between the two modes: 17,957 against 26,696.
  - The two hollow vLLM points are this run's own measurements, labelled **fast** and **official**.
- **Merged.** A change counts as Merged only when an integration with verdict `confirmed` merged it and nothing
  reverted it.
  - **Measured** means the change is in use, or passed its own gate, and was measured, but it hasn't been through
    the integration gate.
  - **Pass or fail** comes only from an explicit verdict record (lane A's `gate_verdict`), check by check. A check the
    verdict did not judge reads "not judged". A pass that rests on an override says so. Later corrections are shown next
    to the verdict. AgentX at 16 users is never a pass: it shows what was measured.
  - A merged gate reads **Confirmed**, the word in its record.
  - **Not verified** marks results that were withdrawn, such as Inkling on H200 (`src/errata.ts`).
  - On the Results page, a gate's merged list is read from its `gate_done` record. A re-judgement (it confirms an
    earlier merge under a newer rule) is counted as re-judged, not as new merges.
- **Dry runs.** These are hidden from the default Runs view. Where they are shown, they carry a **Dry run** badge and a
  banner on each tab, every number is called simulated, and spend says "simulated". The documentation screenshots
  contain no dry run with a multiplier.
- **Gaps in the data are shown, not filled in.** Missing values read "Not measured", "Not recorded" or "None yet", and
  per-shape kernel tables use a faint dash with a note. Nothing is zero-filled.

## Design system
Editorial-technical: light first, warm stone neutrals, near-black ink and one accent. The direction is the lead's
(2026-12-02); it replaced the earlier zinc-and-blue look, which read as stock VS Code blue.
- **Type.**
  - One scale: 12, 13, 14, 16, 20, 24, 32 and 48 px (`styles/tokens.css`).
  - UI face: the system font. No font is bundled or downloaded. (Inter was used for a few hours on 2026-12-02 and set
    aside; see `release_checklist.md`.)
  - Every figure uses tabular numerals (`font-variant-numeric: tabular-nums` on `body`), right-aligned in tables.
  - The system's monospace font, only for ids, hashes and code.
- **Spacing.** An 8 px grid (4, 8, 16, 24, 32, 40, 48, 64), with 4 px as the only half step. Controls are 32 or 36 px
  tall, and table rows 40 px or more.
- **Color.**
  - Surfaces: stone, `#fafaf9` page, `#ffffff` cards, hairline `#e7e5e4` borders.
  - Ink: `#1a1917` text, with greys `#57534e` and `#78716c` (`#a8a29e` only for decoration). Primary buttons are ink;
    links are ink with a hairline underline.
  - One accent, violet `#6a4ce2`: our engine in charts and the active state (the selected tab, a selected card, the
    phase running now). No blue anywhere.
  - Status (good `#3b8a4b`, warn `#b7832b`, bad `#c0483d`) is desaturated and reserved for state, always with an
    icon and a label. Every status text colour clears 4.5:1 on its background.
- **Dark theme.** Its own values (`:root[data-theme="dark"]`), not an inversion: `#0e0e0d` page, `#171716` cards, ink
  `#edecea`, accent `#9887ef`, and the dataviz palette's dark steps for the series. Light is the default; the header's
  sun/moon button switches, and the choice is kept per browser (`localStorage` `arc.theme`). Printing always uses the
  light theme.
- **Components** (`src/ui.ts`): buttons (primary, secondary, ghost, danger), inputs, segmented controls, chips, a
  switch, badges, tags, cards, stat tiles, meters, a thin segmented bar, tabs, tables with expandable rows, a tooltip
  (hover and focus), an id chip, empty / error / loading states, banners, a disclosure, a toast and a confirm dialog.
- **Accessibility.**
  - Every control is keyboard-reachable, with a visible 2 px focus ring.
  - Table rows expand with Enter or Space.
  - Chart points are focusable, and focusing one shows its tooltip.
  - Tooltips are wired with `aria-describedby`.
  - The app honors reduced motion.
- **Long ids** (run ids, hashes, branches, commits) are abbreviated in the middle. The full value is in the tooltip,
  and a click copies it.

### Charts
They follow the dataviz method in the bundled skill:
- One axis per chart. An axis goes log only when its data spans more than 8×, and its title says so.
- Each axis uses one tick style (all K above 10,000).
- 2 px lines, markers of at least 8 px with a 2 px surface ring, hairline solid grid.
- A legend is always shown, plus selective direct labels: series ends, your engine's loads, and the fast and official
  calibration points. A label that would collide is left to the legend.
- Hover and focus targets are 24 px.
- Every chart has a table twin: the Chart/Table toggle, or the comparison and points tables.

Palette (`src/palette.ts`, values in `tokens.css`): our engine violet, vLLM orange, SGLang aqua: the dataviz reference
palette's slots 7, 2 and 3, chosen with its method (no blue near `#007acc`). A chart carries at most these three
identity colours (the all-pairs cap for scatter plots); earlier measurements are a neutral grey. Validated in both
modes:
```
node scripts/validate_palette.js "#6a4ce2,#f47230,#00b894" --mode light --pairs all --surface "#ffffff"
  [PASS] Lightness band   [PASS] Chroma floor   [PASS] CVD separation (worst all-pairs ΔE 12.6)
  [PASS] Normal-vision floor (worst 28.1)   [WARN] Contrast < 3:1 for orange and aqua -> relief: direct labels + table view (both shipped)
node scripts/validate_palette.js "#9887ef,#e76624,#00a888" --mode dark --pairs all --surface "#171716"
  [PASS] Lightness band   [PASS] Chroma floor   [PASS] CVD separation (worst all-pairs ΔE 12.8)
  [PASS] Normal-vision floor (worst 23.7)   [PASS] Contrast vs surface
```

### No empty cards
- A failed run's overview leads with what failed, the cause in one sentence, the next step, and the error behind
  **Error details**. It shows no empty Result card.
- An active run with nothing measured leads with what it is doing now.
- Deployment, Capabilities and Optimizations cards are left out when they have nothing to show. An odd last card
  spans the row.
- Activity lines are plain English ("Reference job failed", "CPU tests passed (90 passed)"). Raw error text is only in
  the Audit tab and behind **Error details**.

## Evaluation
`app/scripts/evaluate.mjs` uses Playwright with headless Chromium at widths 1440 and 1920, in the light theme; `--theme=dark` runs every case in the dark theme (screenshots `<case>-<width>-dark.png`).
- **Cases (52 per width).**
  - Runs: loaded, test runs shown, loading, empty, error, and partial outage.
  - New run: every step, an invalid id, a model that doesn't fit, an uploaded trace, a fixed GPU count, review with
    Advanced open, a review blocked by the operator's limit, and a launch error.
  - The Plan step: gpt-oss-20b on H200, DeepSeek-V4.1-Flash on H200, a 72-GPU GB300 NVL72 plan, the NVL72 hardware
    step, a chart hover, the plan loading, and the plan failing.
  - Every tab of the lead's run, including a chart hover, the table view, kernel shapes expanded, a ledger record
    expanded, and Live online and offline.
  - Every tab of a finished dry run, plus a lever expanded and a status filter.
  - A refused run and an active run.
  - The run page loading, failing, and not found; an unknown page; keyboard focus; and the report on screen and in
    print media.
- **Each case fails on:**
  - console errors or page errors (cases that simulate a failing API may log that network error, and nothing else);
  - horizontal overflow of the page or of any element;
  - overlapping text boxes, HTML or SVG, clipped to their scroll and clip containers;
  - any visible `undefined`, `NaN`, `null`, `[object Object]`, `TODO`, `Infinity` or lorem ipsum.
- **Safety.** The suite intercepts every `POST /runs`, `/stop`, `/resume` and every steering write, so it never launches,
  stops or steers a real run. Tests sign in as `lane-u-test`, never under the owner's name.
- **Result.** On 2026-12-02, 79 of 79 cases passed at 1440 in light, and 79 of 79 in dark. The report is written to
  `app/shots/report.json`.

Screenshots (`docs/img/app_*_{1440,1920}.png`):
- `app_runs`, `app_runs_empty`
- `app_new_model`, `app_new_refused`, `app_new_review`
- `app_new_plan`, `app_new_plan_h200`, `app_new_plan_nvl72`, `app_new_hardware_nvl72` (all sample plans, labelled)
- `app_run_overview`, `app_run_performance`, `app_run_performance_hover`, `app_run_optimizations`,
  `app_run_correctness`, `app_run_audit`
- `app_report`, `app_report_print`
- `app_refused`

## Files
| Path | What |
|---|---|
| `app/index.html`, `app/vite.config.ts` | Entry and dev server (port 8440, proxies `/api/v1` and `/api/app`, product-name plugin). |
| `app/src/config.ts` | Product name and tagline. |
| `app/src/api.ts` | Typed client for both APIs; merges their run lists; a failure in one source still shows the other. |
| `app/src/model.ts` | Plain-English view models: status and phase labels, like-for-like comparisons and the headline, lever states (Merged and Measured), gains, kernels, correctness, ledger event text. |
| `app/src/format.ts` | Number, money, time and id formatting, in one place. |
| `app/src/ui.ts`, `app/src/dom.ts`, `app/src/icons.ts`, `app/src/router.ts` | Components, DOM helpers (text only goes in through text nodes), icons, history router. |
| `app/src/charts/` | Scales, the run's series, the Pareto chart, the TTFT dot plot, band bullets, the KL strip. |
| `app/src/pages/` | Runs, New run, the run shell and its six tabs, shared parts, the report. |
| `app/src/report-md.ts` | The Markdown export. |
| `app/src/pages/plan-step.ts` | The Plan step: recommendations, the overlay chart, the why, all candidates, calibration. |
| `app/src/mock/plan.ts` | MOCK: the sample planner and the domain-size fallbacks, until `/v1/plan` and the extended `/v1/hardware` land. |
| `app/src/styles/` | Tokens, base, components, charts, pages, print. |
| `app/src/pages/results.ts` | The Results page. |
| `app/src/steer.ts`, `app/src/mock/steer.ts` | Steering: lane S's API adapted to the app's shape, and the labelled preview. |
| `app/src/pages/steer-ui.ts`, `app/src/pages/command-bar.ts` | The nudge composer and thread, the queue, the plan editor, the operator sign-in, and the ⌘K command bar. |
| `app/src/palette.ts` | Chart colours by role (CSS variables, so both themes). |
| `app/scripts/evaluate.mjs` | The evaluation suite. |
| `arc/app_api.py` | The read-only additions on :8441. |

## Ledger verification
`arc/app_api.py` checks every stream's hash chain. Two of the lead's records (kar line 149, lane_m line 104) contain
dicts with integer keys. The ledger hashed them with integer keys, and JSON reads them back as strings, which sort
differently. They verify when hashed as written and are counted as `numeric_keys`, not as breaks. The app uses
`arc.ledger.row_check` when the ledger module has it (lane P's fix), and the same rule otherwise. Any other mismatch
still fails the check.

## Known limits
- **Runs list.** It loads each launcher run's detail to state the result (request 1 in `docs/app_api_requests.md`).
- **The lead's run.**
  - Its levers carry no measured gain of their own; they show "Not measured" or "Not measured separately".
  - Its kernel floors are not recorded yet.
- **SGLang as the reference** is shown but disabled in New run, because the jobs don't support it yet (lane P).
- **Live tab.** It shows whatever engine is streaming to the collector, which isn't necessarily this run's engine. The
  card says so.
