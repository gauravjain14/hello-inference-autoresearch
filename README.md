# Arc

**Bring any model, any hardware, any traffic shape. Climb to the speed of light.**

Arc is an autonomous GPU inference compiler and optimization console. Instead of forcing every model and traffic shape through one compromised server binary, Arc builds on top of the [**Resin**](engine/resin/) runtime substrate and compiles **independent inference engines** per `(model, GPU topology, traffic regime)` under [`targets/`](targets/).

Autonomous coding agents — guided by a **Chief Architect**, **Web ResearchAgent**, **Valley-Crossing**, and **Meta-Learner** — profile real GPU forward passes with CUPTI, fuse CUDA/Triton/PTX kernels, capture CUDA graphs, tune prefix caching and speculative decoding, and iterate until every phase approaches the **physical hardware speed of light** (measured HBM bandwidth and tensor compute floor).

> **Note on reference benchmarks:** Where vLLM numbers are shown in the console or tables below, they appear strictly as a familiar sanity-check reference on identical hardware and prompts — **not the finish line**. The goal is the hardware speed of light.

---

## Credits & Base Runtime

The underlying inference substrate in [`engine/resin/`](engine/resin/) is forked from [**Resin**](engine/resin/README.md) by **Eric Zhang** (Apache-2.0 — *"a small Rust substrate for model-specific inference engines"*), which provides the headless Rust scheduler (`crates/resin-core`), paged KV allocator, HTTP/Prometheus serving scaffold, and initial CUDA runner framework. Original licensing and attribution are preserved intact in [`engine/resin/LICENSE`](engine/resin/LICENSE) and [`engine/resin/NOTICE`](engine/resin/NOTICE).

On top of Resin, Arc adds:
- **Rust KV & scheduler extensions (`crates/resin-core`):** Window-only SWA KV publish (`6.2×` HBM KV capacity), aligned prompt-end snapshot retention, continuation tail overlap + 4-page lease, prompt-boundary write-through, turn eviction, and short-first scheduling.
- **DeepSeek-V4.1-Flash `4× H200` TP4/EP4 stack:** Fused single NVLink all-reduce, 16-head K1 pipelined decode, ordered Humming MoE, sharded TP4 indexer, and fast TP CUDA-graph control.
- **Full Qwen4-35B-A3B `1× H200` CUDA engine (`models/cuda/resin_models_cuda/qwen4/`):** Coupled GDN/Conv1d/PLE/MTP prefix-state checkpointing, shifted `MTP_GROUP=2` draft persistence, fused SM90 QSA prefill, split-KV QSA decode, merged GDN/QSA GEMMs, varlen `causal_conv1d+SiLU`, PDL overlap, and breakable prefill CUDA graphs — compiled separately for 40K short-prompt and 131K multi-turn coding regimes.

---

## Verified H200 Scoreboard (`v1.6.0`)

Every number below is directly measured on NVIDIA H200 (`141 GB HBM3e`, `4.8 TB/s`) with full `1,319`-question GSM8K verification.

### Release-Ready Inference Engines

#### 1. DeepSeek-V4.1-Flash · `4× H200` (TP4/EP4) · `1M` Context · AgentX (`Release Ready`)
- **Target directory:** [`targets/deepseek-v4.1-flash/h200x4/fp8_tp4-ep4_1m/`](targets/deepseek-v4.1-flash/h200x4/fp8_tp4-ep4_1m/) (plus DeepSeek-V4.1-Flash-1214 Round 8 in [`targets/deepseek-v4.1-flash-1214/h200x4/fp8_tp4-ep4_1m/`](targets/deepseek-v4.1-flash-1214/h200x4/fp8_tp4-ep4_1m/))
- **Inference engine ref:** `main` (`v15` + DeepSeek-1214 Round 8; archived `v15` tag: `archive/deepseek-v4.1-flash-h200x4-1m-agentx`)

| Engine (`c=16`, official 3,600s AgentX soak) | Throughput / GPU | p50 / p90 Interactivity | p50 / p90 TTFT | Decode `b=16` Step | HBM KV Capacity | Cache Hit | GSM8K (1,319 Q) | Errors |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Arc `v15`** | **`26,788.5 tok/s`** | **`199.7 / 104.6 tok/s/u`** | **`205 / 901 ms`** | **`18.31 ms`** (`-12.6%`) | **`35.23M tok` (`1.76×`)** | **`96.72%`** | **`97.27%`** | **`0`** |
| *Ref · vLLM v0.3.3* | *26,463.2 tok/s* | *188.7 / 114.3 tok/s/u* | *275 / 726 ms* | *20.96 ms* | *20.0M tok* | — | *96.66%* | *0* |

#### 2. Qwen4-35B-A3B-FP8 · `1× H200` · `40K` Fixed Short-Prompts (`Release Ready`)
- **Target directory:** [`targets/qwen4-35b-a3b/h200x1/fp8_tp1_32k/`](targets/qwen4-35b-a3b/h200x1/fp8_tp1_32k/)
- **Release tags (100% autonomous climb — `5.6×` over `v0` baseline `3,071 tok/s`):**
  - **Stable (Merged):** `archive/qwen4-35b-a3b-h200x1-2k-integration` (`integration-r801`)
  - **Nightly (Pending review fix):** `archive/qwen4-35b-a3b-h200x1-2k-autonomous` (`g-step-r802-1-8`)

| Channel (`1× H200`, `ISL=2048/OSL=256`, 89% decode-bound) | `c=1` Tput / p90i | `c=8` Tput / p90i | `c=16` Tput / p90i | p50 TTFT (`c=16`) | GSM8K (1,319 Q) | Errors |
|---|---:|---:|---:|---:|---:|---:|
| **Stable · Merged (`integration-r801`)** | `2,199 / 260.2` | `8,242 / 127.2` | **`13,505 / 104.1`** | `204 ms` | **`96.82%`** | **`0`** |
| **Nightly (`g-step-r802-1-8`)** | **`3,091 / 359.0`** | **`13,168 / 152.4`** | **`17,243 / 96.3`** (`+21.9% vs vLLM`) | **`41 ms`** | **`97.27%`** | **`0`** |
| *Ref · vLLM* | *2,813 / 331.6* | *10,328 / 140.0* | *14,146 / 94.4* | *116 ms* | *96.97%* | *0* |

#### 3. Qwen4-35B-A3B-FP8 · `1× H200` · `131K` Multi-Turn Coding AgentX *(Ongoing · Official `3,600 s` Verified)*
- **Target directory:** [`targets/qwen4-35b-a3b/h200x1/fp8_tp1_131k_agentx/`](targets/qwen4-35b-a3b/h200x1/fp8_tp1_131k_agentx/)
- **Inference engine ref:** `main` (includes Round 30 `587f215` with UVA PLE offload, v8 SM90 prefill MoE, interior checkpoints, Triton verification, and async HTTP output; archived `r4` tag: `archive/qwen4-35b-a3b-h200x1-131k-agentx-r4`)
- **Measurement basis:** Every cell below is a full **official `3,600 s` (1-hour)** cold-container AgentX soak (`max_context=131,072`, `semianalysis_cc_traces_weka_062126`, `0` errors across all 9 runs). In Round 24 (`r4`), Arc's autonomous `runtime` lane solved the 1-hour HBM KV cliff by offloading the `20.5 GB` FP8 PLE N-gram table to pinned host RAM via a CUDA-graph-capturable UVA zero-copy Triton gather and right-sizing the activation reserve (`12 → 6 GiB`), doubling HBM KV capacity from **`43.4 GB → 90.63 GB` (`1,352` slabs, exceeding vLLM's `85.34 GiB`)**.

| Build (`1× H200`, official `3,600 s` AgentX, `max_context=131,072`) | HBM KV Pool | `c=1` Tput / p90i / p90 TTFT | `c=8` Tput / p90i / p90 TTFT | `c=16` Tput / p50i / p90i / p90 TTFT / Hit | GSM8K (1,319 Q) | Errors |
|---|---:|---:|---:|---:|---:|---:|
| **Arc `r3` (`030141a`)** | `43.4 GB` (`638` slabs) | `12,061 / 204.4 / 0.64 s` | `20,109 / 47.3 / 0.89 s` | `28,218 / 99.1 / 24.0 / 2.27 s / 77.2%` | `96.89%` | `0` |
| **Arc `r4` (`c4c4c4c` · UVA PLE offload)** | **`90.63 GB` (`1,352` slabs)** | **`12,162 / 203.1 / 0.56 s`** | **`20,451 / 46.3 / 0.70 s`** | **`30,302 (+7.4%) / 149.9 (+51%) / 38.1 (+59%) / 1.02 s (−55%) / 86.7% (+9.5 pp)`** | **`96.89%`** | **`0`** |
| *Ref · vLLM (`0.1.dev26393`, MTP-3)* | *85.34 GiB* | *14,107 / 302.1 / 0.29 s* | *24,390 / 243.3 / 0.29 s* | *34,821 / 300.8 / 198.4 / 0.32 s / 93.4%* | *96.97%* | *0* |

> **Honest status:** `r4` eliminated the 1-hour KV eviction cliff (`−55%` p90 TTFT, `+59%` p90i, `+7.4%` throughput over `r3` at `c=16`, `979.8 ms` 36K prefill, `0` errors), while still trailing vLLM's MTP-3 by ~13% on 1-hour throughput due to `chunk=36,864` prefill stalls during decode and MTP-2 (`~2.01` tok/step) vs MTP-3 (`~2.29` tok/step). Marked `improving` as active next-wave optimization.

---

## Quickstart (3 Steps)

Clone, walk through the guided setup wizard, and launch:

```bash
git clone https://github.com/gauravjain14/hello-inference-autoresearch.git
cd hello-inference-autoresearch

# Step 1: Interactive setup wizard (installs deps, configures agent auth & GPU compute)
./scripts/setup.sh

# Step 2: Launch the Arc Console & APIs (http://127.0.0.1:8460/#/)
./scripts/launch.sh
```

### What `./scripts/setup.sh` Walks You Through

1. **Runtime & Dependencies** — Checks Python 3.11+ (offers an isolated `.venv/` or your active Python) and installs Console UI packages (`app/node_modules`).
2. **Autonomous Agent Stack & Authentication** — Choose how Arc plans and writes code, then authenticate interactively (credentials are saved outside git in `~/.config/arc/env` with `chmod 600`):
   - **Neon as orchestrator & coding agents** (`ARC_ORCHESTRATOR_BACKEND=agy`, `ARC_AGENT_BACKEND=agy`) — Google AI Studio `GEMINI_API_KEY` ([get key](https://aistudio.google.com/apikey)) or `agy login`.
   - **Neon as orchestrator + Claude Code as coding agents** (`ARC_ORCHESTRATOR_BACKEND=agy`, `ARC_AGENT_BACKEND=claude`) — Neon for Chief Architect / planning + Claude Code (`claude login` or `ANTHROPIC_API_KEY`, [get key](https://console.anthropic.com/settings/keys)) for sandboxed coding lanes.
   - **Claude Code as orchestrator & coding agents** (`claude` for both).
   - **Console / Read-Only mode** — Skip credentials and immediately explore compiled engines, CUPTI timelines, and benchmarks.
3. **GPU Compute Setup** — Choose where GPU profiling, engine compilation, and benchmarks run:
   - **Local NVIDIA GPUs** — Detects `nvidia-smi` and skips cloud setup.
   - **Modal Serverless GPUs (H200 / B200 — Recommended)** — Installs the Modal SDK and runs `modal token new` ([tokens](https://modal.com/settings/tokens) · [GPU guide](https://modal.com/docs/guide/gpu)).
   - **Dedicated Cloud GPU Box (SSH)** — Guided setup links & optional live `nvidia-smi` SSH check for [Lambda Labs](https://cloud.lambdalabs.com/instances), [RunPod](https://www.runpod.io/console/gpu-cloud), or [Prime Intellect](https://app.primeintellect.ai/).
   - **Skip for now** — Re-run `./scripts/setup.sh` anytime (or check status non-interactively via `./scripts/setup.sh --check`).

### Launch Options

```bash
./scripts/launch.sh              # Production build → Console :8460, App API :8461, Launcher API :8465
./scripts/launch.sh --dev        # Vite hot-reload dev server on :8460
./scripts/setup.sh --check       # Non-interactive environment & credentials check
```

Custom ports or Python interpreter:
```bash
ARC_PYTHON=/path/to/python ARC_UI_PORT=8460 ARC_APP_API_PORT=8461 ARC_LAUNCHER_PORT=8465 ./scripts/launch.sh
```

---

## Deploying an Inference Engine & Launching a New Climb

### Check Out Any Compiled Inference Engine

Latest verified climbs for **DeepSeek-V4.1-Flash (1017 & 1214)** and **Qwen4-35B-A3B 131K AgentX** are unified directly on **`main`** (per-target runtime env configs live in `targets/<model>/<hw>/<regime>/arc_engine.json`). Earlier per-regime snapshots are preserved as read-only git tags:

```bash
# Latest unified DeepSeek-V4.1-Flash (v15 + 1214 R8) & Qwen4-35B-A3B 131K AgentX (R30)
git checkout main

# Archived 40K Short-Prompt Qwen4 snapshots (Stable & Nightly)
git checkout archive/qwen4-35b-a3b-h200x1-2k-integration
git checkout archive/qwen4-35b-a3b-h200x1-2k-autonomous
```

### Launch a New Model & Hardware Climb

Use **Optimize (`#/optimize`)** in the Console UI (`http://127.0.0.1:8460/#/optimize`) for live VRAM & preflight checks, or POST directly to the Launcher API:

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

# Hold, resume, or steer any climb live
curl -s -X POST http://127.0.0.1:8465/runs/<run_id>/hold
curl -s -X POST http://127.0.0.1:8465/runs/<run_id>/resume
```

---

## What's Inside the Console (`app/`)

- **Models Fleet (`#/`)** — Clean typographic overview, measured H200 economics, side-by-side 40K vs 131K regime comparison, Speed-of-Light gauges, and throughput climb sparklines.
- **Model Profiler & Discovery Trace (`#/m/:target`)** — Live KPI tiles, Nsight-style CUPTI forward-pass timelines (`Decode b=1`, `Decode b=16`, `Prefill`) with roofline physics equations, interactive climb chart (`Over time` & `By experiment` with layer toggles), discovery chapters, traffic & KV diagnostics, vLLM reference comparison, and accuracy/fidelity audit trail.
- **Mission Control (`#/r/:run_id`)** — 12-stage compiler pipeline, live GPU spend/budget meter, graceful Hold / Stop / Extend controls, signed live steering nudges with delivery proof, and clickable H200 gate verdict drawers.
- **Optimize Studio (`#/optimize`)** — Interactive model/GPU/regime configurator with live VRAM breakdown and preflight gatekeeper before launching an autonomous climb.
- **Deploy & Traffic Governor (`#/deploy`)** — Verified Release CLI, Modal, Git branch, and OpenAI API snippets per compiled engine, plus Traffic-Regime Governor drift policies.

---

## Repository Layout

```
├── app/                     # Production React + TypeScript + Vite console (port 8460)
├── arc/
│   ├── orchestrator.py      # Autonomous climb loop, valley-crossing, quota backoff, code reviews
│   ├── architect.py         # Speed-of-Light Chief Architect + ResearchAgent integration
│   ├── step_profiles.py     # Real CUPTI kernel classifier -> Nsight-style forward-pass timelines
│   ├── targets_api.py       # Live compiled targets feed (/app/targets)
│   ├── app_api.py           # FastAPI live telemetry + traffic policy API (port 8461)
│   └── launcher.py          # Run lifecycle, feasibility, hardware cap & launch API (port 8465)
├── targets/                 # Self-contained per-(model, GPU, regime) manifests & policies
├── engine/resin/            # Forked & extended Resin substrate (Apache-2.0, orig. Eric Zhang)
├── infra/launcher/          # GPU harness, CUPTI profiler, GSM8K & top-K KL fidelity gates
├── scripts/setup.sh         # Interactive 4-step installer (deps, Neon/Claude auth, GPU compute)
└── scripts/launch.sh        # One-command build & launch script
```

---

## License

Licensed under the **Apache License, Version 2.0** — see [LICENSE](LICENSE) and [NOTICE](NOTICE). Third-party runtime attributions for the forked Resin substrate are preserved in [`engine/resin/LICENSE`](engine/resin/LICENSE) and [`engine/resin/NOTICE`](engine/resin/NOTICE).
