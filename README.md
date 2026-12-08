# Arc · Neon (`v1.0.0`)

**Autonomous GPU Inference Optimization & Per-Regime Static Engine Compilation**

Arc · Neon compiles specialized, self-contained inference engine builds per `(model, GPU topology, traffic regime)` — driven autonomously by a **Chief Architect**, **Web ResearchAgent**, **Valley-Crossing**, **Meta-Learner**, and parallel CUDA/Triton/scheduler workers gated by real H200 benchmarks, 1,319-question GSM8K accuracy, top-K KL fidelity checks, planted-bug negative controls, and independent code review.

Instead of forcing every workload through one compromised runtime binary, Arc keeps [`engine/resin/`](engine/resin/) as a clean base template and compiles independent static targets under [`targets/`](targets/). When live production traffic shifts over a user-configured window `X` (e.g., short-context chat vs. 131K multi-turn coding agents), Arc loads the matching compiled static build or synthesizes and verifies a new one.

---

## Strictly Measured H200 Scoreboard (`v1.0.0`)

Every number below is directly measured on NVIDIA H200 (`141 GB HBM3e`, `4.8 TB/s`) with `0` serving errors and full `1,319`-question GSM8K verification.

### 1. DeepSeek-V4.1-Flash · `4× H200` · `1M` Context · Official 3,600s AgentX (`Release Ready`)
- **Target:** [`targets/deepseek-v4.1-flash/h200x4/fp8_tp4-ep4_1m/`](targets/deepseek-v4.1-flash/h200x4/fp8_tp4-ep4_1m/)
- **Static Build Branch:** `builds/deepseek-v4.1-flash-h200x4-1m-agentx` (`neon-tp4-v15`, merged on `main`)

| Engine (`c=16`, 3,600s AgentX) | Throughput / GPU | p50 / p90 Interactivity | p50 / p90 TTFT | Cache Hit | Accept Len | GSM8K (1,319 Q) | Errors |
|---|---:|---:|---:|---:|---:|---:|---:|
| vLLM v0.33 (reference) | `26,463.2 tok/s` | `188.7 / 114.3 tok/s/u` | `275 / 726 ms` | — | — | `96.66%` | `0` |
| **Arc · Neon `neon-tp4-v15`** | **`26,788.5 tok/s`** | **`199.7 / 104.6 tok/s/u`** | **`205 / 901 ms`** | **`96.72%`** | **`3.513`** | **`97.27%`** (`+0.61 pts`) | **`0`** |

### 2. Qwen4-35B-A3B-FP8 · `1× H200` · `2K` Short-Context (`Release Ready`)
- **Target:** [`targets/qwen4-35b-a3b/h200x1/fp8_tp1_32k/`](targets/qwen4-35b-a3b/h200x1/fp8_tp1_32k/)
- **Static Build Branches:**
  - `builds/qwen4-35b-a3b-h200x1-2k-autonomous` (100% autonomous Neon valley-crossing winner `bf3d3a39a2`, zero manual hints)
  - `builds/qwen4-35b-a3b-h200x1-2k-integration` (clean merged `integration-r801` `9e89a14035`)
  - `builds/qwen4-35b-a3b-h200x1-2k-turbo-v5` (compiled reference blueprint `ad92cec`)

| Build (`1× H200`, `ISL=2048/OSL=256`) | `c=1` Tput / p90 | `c=8` Tput / p90 | `c=16` Tput / p90 | `c=16` TTFT | GSM8K (1,319 Q) | Errors |
|---|---:|---:|---:|---:|---:|---:|
| vLLM (reference) | `2,769 / 330.0` | `9,841 / 135.0` | `12,864 / 86.3` | `249 ms` | `96.97%` | `0` |
| Arc · Neon `integration-r801` (merged) | `2,199 / 260.2` | `8,242 / 127.2` | `13,505 / 104.1` | `874 ms` | `96.82%` | `0` |
| **Arc · Neon Autonomous (`g-step-r802-1-8`)** | **`3,090.7 / 359.0`** | **`13,168.2 / 152.4`** | **`17,243.1 / 96.3`** (`137.1 p50`) | **`154 ms`** | **`97.27%`** (`+0.30 pts`) | **`0`** |
| **Arc · Neon `turbo-v5`** | **`2,990.9 / 339.4`** | **`12,864.3 / 160.8`** | **`17,612.8 / 114.5`** | **`61 ms`** | **`97.04%`** (`+0.07 pts`) | **`0`** |

### 3. Qwen4-35B-A3B-FP8 · `1× H200` · `131K` Real AgentX Traces (`Beta / Active Climb`)
- **Target:** [`targets/qwen4-35b-a3b/h200x1/fp8_tp1_131k_agentx/`](targets/qwen4-35b-a3b/h200x1/fp8_tp1_131k_agentx/)
- **Static Build Branches:**
  - `builds/qwen4-35b-a3b-h200x1-131k-agentx` (`c1db511895`: `+26.2%` p90 interactivity, shifted `MTP_GROUP=2` prefix persistence)
  - `builds/qwen4-35b-a3b-h200x1-131k-agentx-batched` (`6ac85df66c`: `49,055.3 tok/s`, `97.04%` GSM8K)

| Build (`1× H200`, `max_context=131,072`, AgentX) | `c=1` Tput / p90 | `c=8` Tput / p90 | `c=16` Tput / p90 | Cache Hit | GSM8K (1,319 Q) | Errors |
|---|---:|---:|---:|---:|---:|---:|
| vLLM (reference) | `10,808 / 272.3` | `38,154 / 251.9` | *timed out >25m* | `91.7–95.4%` | `96.97%` | `0` |
| **Arc · Neon (`g-specdec-r1-1-28`)** | `9,663 / 197.8` | `35,729 / 137.8` | **`48,303.6 / 106.8`** | **`90.0–92.2%`** | `96.66%` | **`0`** |
| **Arc · Neon (`g-specdec-r1-3-15`)** | `9,613 / 200.1` | `36,720 / 112.9` | **`49,055.3 / 86.0`** | `87.5–91.3%` | **`97.04%`** (`+0.07 pts`) | **`0`** |

*(Next post-launch climb step for `131K`: apply Round 20 decode-boundary fusion + 131K QSA top-512 fusion to lift `c=1`/`c=8` interactivity past vLLM.)*

---

## Architecture & Key Modules

- [`arc/orchestrator.py`](arc/orchestrator.py) — Autonomous optimization loop with parallel H200 gates, valley-crossing, planted-bug negative controls, independent code review, and `429` quota reset backoff.
- [`arc/architect.py`](arc/architect.py) & [`arc/researcher.py`](arc/researcher.py) — Hardware Speed-of-Light anchored Chief Architect (`80%` decode / `72%` prefill SoL bars) + zero-secret Web ResearchAgent.
- [`arc/live/sol_watch.py`](arc/live/sol_watch.py) & [`arc/roofline.py`](arc/roofline.py) — Real-time HBM3e bandwidth & FP8 TFLOPS roofline floor tracking.
- [`arc/app_api.py`](arc/app_api.py) & [`arc/targets_api.py`](arc/targets_api.py) — FastAPI REST + CORS backend (`:8461`) serving `/app/targets`, `/app/runs`, `/app/runs/{rid}/live`, `/app/runs/{rid}/inflections`, `/app/runs/{rid}/agents`, and `/app/insights`.
- [`targets/`](targets/) — Self-contained per-target compiled manifests, invariants (`policy.py`), and regime build references.
- [`app/`](app/) — Web dashboard (`:8460`) consuming `:8461/app/*`.

---

## Running Locally

```bash
# 1. Start the launcher (:8465), live API (:8461), and UI (:8460)
ARC_HOME=$PWD PYTHONPATH=$PWD ARC_LAUNCHER_PORT=8465 python -m arc.launcher &
ARC_HOME=$PWD PYTHONPATH=$PWD ARC_APP_API_PORT=8461 python -m arc.app_api &
npm --prefix app run demo

# 2. Verify live targets feed (CORS open for all localhost:* frontends)
curl -s http://127.0.0.1:8461/app/targets | jq '.summary, .live_pulse'
```
