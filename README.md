# Arc · Neon

**Bring any model, any hardware, any traffic shape. Climb to the speed of light.**

Arc · Neon is an autonomous GPU inference compiler and optimization console. Instead of forcing every model and traffic shape through one compromised runtime binary, Arc keeps [`engine/resin/`](engine/resin/) as a clean base template and compiles **independent static engine builds** per `(model, GPU topology, traffic regime)` under [`targets/`](targets/).

Autonomous coding agents — guided by a **Chief Architect**, **Web ResearchAgent**, **Valley-Crossing**, and **Meta-Learner** — profile real GPU forward passes with CUPTI, fuse CUDA/Triton kernels, capture CUDA graphs, tune prefix caching and speculative decoding, and iterate until every phase approaches the **physical hardware speed of light** (measured HBM bandwidth and tensor compute floor).

> **Note on reference benchmarks:** Where vLLM numbers are shown in the console or tables below, they appear strictly as a familiar sanity-check reference on identical hardware and prompts — **not the finish line**. The goal is the hardware speed of light.

---

## Verified H200 Scoreboard (`v1.0`)

Every number below is directly measured on NVIDIA H200 (`141 GB HBM3e`, `4.8 TB/s`) with `0` serving errors and full `1,319`-question GSM8K verification.

### Release-Ready Static Builds

#### 1. DeepSeek-V4.1-Flash · `4× H200` · `1M` Context · AgentX (`Release Ready`)
- **Target directory:** [`targets/deepseek-v4.1-flash/h200x4/fp8_tp4-ep4_1m/`](targets/deepseek-v4.1-flash/h200x4/fp8_tp4-ep4_1m/)
- **Static build branch:** `builds/deepseek-v4.1-flash-h200x4-1m-agentx` (`neon-tp4-v15`, merged on `main`)

| Build (`c=16`, official 3,600s AgentX) | Throughput / GPU | p50 / p90 Interactivity | p50 / p90 TTFT | Decode `b=16` Step | Cache Hit | GSM8K (1,319 Q) | Errors |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Arc · Neon `neon-tp4-v15`** | **`26,788.5 tok/s`** | **`199.7 / 104.6 tok/s/u`** | **`205 / 901 ms`** | **`20.1 ms`** (`41.5 tok/step`) | **`96.72%`** | **`97.27%`** | **`0`** |
| *Ref · vLLM v0.33* | *26,463.2 tok/s* | *188.7 / 114.3 tok/s/u* | *275 / 726 ms* | *20.96 ms* | — | *96.66%* | *0* |

#### 2. Qwen4-35B-A3B-FP8 · `1× H200` · `2K` Fixed Prompts (`Release Ready`)
- **Target directory:** [`targets/qwen4-35b-a3b/h200x1/fp8_tp1_32k/`](targets/qwen4-35b-a3b/h200x1/fp8_tp1_32k/)
- **Static build branches:**
  - `builds/qwen4-35b-a3b-h200x1-2k-autonomous` — 100% autonomous Neon valley-crossing winner (`g-step-r802-1-8`, `bf3d3a39a2`)
  - `builds/qwen4-35b-a3b-h200x1-2k-integration` — clean merged autonomous engine (`integration-r801`, `9e89a14035`)
  - `builds/qwen4-35b-a3b-h200x1-2k-turbo-v5` — compiled blueprint (`turbo-v5`, `ad92cec`)

| Build (`1× H200`, `ISL=2048/OSL=256`) | `c=1` Tput / p90 | `c=8` Tput / p90 | `c=16` Tput / p90 | Decode `b=1` | Prefill `ms/1K tok` | GSM8K (1,319 Q) | Errors |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Arc · Neon Autonomous (`g-step-r802-1-8`)** | **`3,090.7 / 359.0`** | **`13,168.2 / 152.4`** | **`17,243.1 / 96.3`** (`137.1 p50`) | **`5.35 ms`** (`-31%`) | **`26.7 ms`** (`-49%`) | **`97.27%`** | **`0`** |
| **Arc · Neon `turbo-v5`** | **`2,990.9 / 339.4`** | **`12,864.3 / 160.8`** | **`17,612.8 / 114.5`** | `5.77 ms` | — | **`97.04%`** | **`0`** |
| Arc · Neon Merged (`integration-r801`) | `2,199.1 / 260.2` | `8,241.6 / 127.2` | `13,505.4 / 104.1` | `7.69 ms` | `26.8 ms` | `96.82%` | `0` |
| *Ref · vLLM* | *2,769 / 330.0* | *9,841 / 135.0* | *12,864 / 86.3* | — | — | *96.97%* | *0* |

### Preview · Actively Improving

#### 3. Qwen4-35B-A3B-FP8 · `1× H200` · `131K` Real AgentX Traces (`Improving · Preview`)
- **Target directory:** [`targets/qwen4-35b-a3b/h200x1/fp8_tp1_131k_agentx/`](targets/qwen4-35b-a3b/h200x1/fp8_tp1_131k_agentx/)
- **Static build branches:** `builds/qwen4-35b-a3b-h200x1-131k-agentx` (`c1db511895`) & `builds/qwen4-35b-a3b-h200x1-131k-agentx-batched` (`6ac85df66c`)

| Build (`1× H200`, `max_context=131,072`, AgentX) | `c=1` Tput / p90 | `c=8` Tput / p90 | `c=16` Tput / p90 | Cache Hit | GSM8K (1,319 Q) | Errors |
|---|---:|---:|---:|---:|---:|---:|
| **Arc · Neon (`g-specdec-r1-1-28`)** | `9,663 / 197.8` | `35,729 / 137.8` | **`48,303.6 / 106.8`** | **`90.0–92.2%`** | `96.66%` | **`0`** |
| **Arc · Neon (`g-specdec-r1-3-15`)** | `9,613 / 200.1` | `36,720 / 112.9` | **`49,055.3 / 86.0`** | `87.5–91.3%` | **`97.04%`** | **`0`** |
| *Ref · vLLM* | *10,808 / 272.3* | *38,154 / 251.9* | *timed out >25m* | *91.7–95.4%* | *96.97%* | *0* |

---

## Quickstart: Build & Launch Locally

### Prerequisites
- **Python 3.11+** with FastAPI / Uvicorn / Pydantic (`pip install fastapi uvicorn pydantic`)
- **Node.js 20+** and `npm`
- Optional (to run live H200 GPU climbs): Modal / GPU runner credentials configured for `infra/launcher/` and an agent backend (`ARC_AGENT_BACKEND=agy`).

### 1. Clone & Launch Everything in One Command

```bash
git clone https://github.com/gauravjain14/hello-inference-autoresearch.git
cd hello-inference-autoresearch

# Installs UI deps (first time), builds the production console, and starts:
#   - Launcher API   → http://127.0.0.1:8465
#   - Live App API   → http://127.0.0.1:8461
#   - Arc Console UI → http://127.0.0.1:8460/#/
./scripts/launch.sh
```

For Vite hot-reload development while editing UI code:
```bash
./scripts/launch.sh --dev
```

Custom ports or Python interpreter:
```bash
ARC_PYTHON=/path/to/python ARC_UI_PORT=8460 ARC_APP_API_PORT=8461 ARC_LAUNCHER_PORT=8465 ./scripts/launch.sh
```

### 2. Manual Build & Service Commands

```bash
# Build & typecheck the React/TypeScript console
npm --prefix app install
npm --prefix app run typecheck
npm --prefix app run build

# Start each service individually (three terminals)
ARC_HOME=$PWD PYTHONPATH=$PWD ARC_LAUNCHER_PORT=8465 python -m arc.launcher
ARC_HOME=$PWD PYTHONPATH=$PWD ARC_APP_API_PORT=8461 python -m arc.app_api
ARC_UI_PORT=8460 ARC_APP_API=http://127.0.0.1:8461 ARC_LAUNCHER=http://127.0.0.1:8465 npm --prefix app run preview
```

---

## Deploying a Static Build & Launching a New Climb

### Check Out Any Independent Static Build

Each traffic regime has its own self-contained git branch and target manifest:

```bash
# DeepSeek-V4.1-Flash · 4x H200 · 1M AgentX
git checkout builds/deepseek-v4.1-flash-h200x4-1m-agentx

# Qwen4-35B-A3B · 1x H200 · 2K Short-Context (autonomous valley-crossing build)
git checkout builds/qwen4-35b-a3b-h200x1-2k-autonomous

# Qwen4-35B-A3B · 1x H200 · 131K AgentX
git checkout builds/qwen4-35b-a3b-h200x1-131k-agentx
```

### Launch a New Model & Hardware Climb

Use **Deploy & Launch → Launch a new speed-of-light climb** in the Console UI (`http://127.0.0.1:8460/#/deploy`), or POST directly to the Launcher API:

```bash
# 1. Free hardware fit check (weights + KV capacity)
curl -s -X POST http://127.0.0.1:8465/feasibility \
  -H 'content-type: application/json' \
  -d '{"model":"Qwen/Qwen4-35B-A3B-FP8","hardware":{"gpu":"H200","count":1},"budget_usd":100}'

# 2. Launch an autonomous climb toward hardware speed of light
curl -s -X POST http://127.0.0.1:8465/runs \
  -H 'content-type: application/json' \
  -d '{
    "model": "Qwen/Qwen4-35B-A3B-FP8",
    "hardware": {"gpu": "H200", "count": 1},
    "budget_usd": 100,
    "workload": {"kind": "agentx", "mode": "fast", "conc": [1, 8, 16], "duration_s": 300, "max_context": 131072},
    "goal": {"kind": "pareto", "factor": 2.0, "stop_at_target": false}
  }'

# Pause or resume any climb anytime
curl -s -X POST http://127.0.0.1:8465/runs/<run_id>/stop
curl -s -X POST http://127.0.0.1:8465/runs/<run_id>/resume
```

---

## What's Inside the Console (`app/`)

- **Models Fleet (`#/`)** — Release-ready builds first, actively improving preview builds clearly separated, Speed-of-Light gauges, forward-pass op summary strips, and throughput climb sparklines.
- **How Arc Made It Faster (`#climb`)** — Clean default view showing the **Merged engine** step curve over time, with one-click toggle pills for `Ready to merge`, `Review fix`, `Valley step`, `Rejected`, `No change`, and `Ref · vLLM`, plus a 4-stage quality-gate explainer.
- **Forward-Pass Profiler & Speed of Light (`#time`)** — High-level **Nsight-style side-by-side operator block timelines** for **Decode (`b=1`, `b=16`)** and **Prefill** built directly from real H200 CUPTI traces (`GET /app/targets/{id}/forward-pass`), Start-vs-Current normalized comparison, interactive CUDA/Triton kernel breakdown, **"Why performance is here today"** diagnostics, hardware Speed-of-Light floor bars, and collapsible deep subsystem curves.
- **Deploy & Launch (`#/deploy`)** — Interactive **Traffic-Window `X` Governor** (`GET/POST /app/traffic-policy`), independent static build map across context lengths, one-click deploy command copy, and **Bring Any Model & Hardware** climb launcher.

---

## Repository Layout

```
├── app/                     # Production React + TypeScript + Vite console (port 8460)
├── arc/
│   ├── orchestrator.py      # Autonomous climb loop, valley-crossing, 429 quota backoff, reviews
│   ├── architect.py         # Speed-of-Light Chief Architect + ResearchAgent integration
│   ├── step_profiles.py     # Real CUPTI kernel classifier -> Nsight-style forward-pass timelines
│   ├── targets_api.py       # Live compiled targets feed (/app/targets)
│   ├── app_api.py           # FastAPI live telemetry + traffic policy API (port 8461)
│   └── launcher.py          # Run lifecycle, feasibility, hardware cap & launch API (port 8465)
├── targets/                 # Self-contained per-(model, GPU, regime) static manifests & policies
├── engine/resin/            # Clean base inference engine template
├── infra/launcher/          # GPU harness, CUPTI profiler, GSM8K & top-K KL fidelity gates
└── scripts/launch.sh        # One-command build & launch script
```
