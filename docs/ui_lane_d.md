# Lane D: inference-observe as the product UI

Lane D, 2026-12-01. The live inference board `~/Work/inference/inference-observe` (branch `arc`, local commits
only) now shows a Resin engine running on Modal and this run's autoresearch progress. Nothing goes through the
public relay, `push.py` or any public hosting.

## What was built

| Piece | Where | What it does |
| --- | --- | --- |
| Resin tap | `inference-observe/taps/io_taps/resin_tap.py` | Wraps the runner's `forward`, `enqueue` and `release` before `Engine(runner, ...)` binds them. No Resin file is edited. Emits one `engine.step` per BatchPlan and `resin.metrics` from Resin's `/metrics` twice a second. For gpt-oss it also emits `moe.tick` expert routing, counted on the GPU inside the router call, so CUDA graphs capture the counting too. |
| Bridge | `inference-observe/harness/bridge.py` | Runs in the Modal container. It gathers the tap's UDP datagrams, the proxy's request lifecycle and NVML into one token-gated WebSocket (`/feed`). Clients can resume it: `after=N` replays what a reconnecting client missed. |
| Collector remote input | `inference-observe/harness/collector.py --remote` | Reads the feed from a URL, or from `modal-dict:arc-io-bridge/current`, the record the container publishes. Also adds `POST /arc` for a run's state and `--engine resin`. |
| Modal app `arc-io-resin` | `infra/io/io_app.py`, `serve_resin.py`, `launch.py` | 1x H200 under a 1-GPU lease. Runs gpt-oss-20b through Resin with the tap attached, plus inference-observe's proxy, the bridge and a workload loop. `modal.forward(18250)` opens the tunnel; its URL and token go into the Modal Dict `arc-io-bridge`. |
| Weights | `infra/io/fetch_dev_model.py` | CPU-only download of `openai/gpt-oss-20b` @ `6cee5e81` (Resin's pin) into `arc-hf-cache` (13.8 GB, 30 s). |
| Run feed | `web/io_feed.py` | Reads the ledger (and verifies its hash chain), `levers.json`, GPU leases, the published bar and `modal billing report`. Posts `arc.state` to the collector. Posts experiments to the board's specimen log, and levers to its field notes (proposed → testing → verdict). |
| Plate II | `inference-observe/board/src/ui/arc.ts` | Press **A**, or open `?plate=2`. Its four figures are described below. The notes column opens with the run in four figures. |

Plate II has four figures:
- **Fig. 6:** AgentX Pareto. Our points against the published vLLM/SGLang TP4 bar on 4x H200, with T1 (2x vLLM), T2 (≥700 tok/s/user at c1) and the rough c1 bound.
- **Fig. 7:** kar tasks: target op, floor, best, speedup, gate.
- **Fig. 8:** levers by stage.
- **Fig. 9:** GPU leases against the 5-GPU cap, spend against $800, and ledger events over time.

Dev target: **gpt-oss-20b on 1x H200.** It is the smallest Hopper model in Resin's registry, and an MoE, so expert routing shows. The engine is ready 70 s after start (load 15-20 s, CUDA graph capture 45 s). At 4x replay speed it ran 64 requests with up to 16 waiting and about 4k tok/s.

## How to run

```bash
# 1. collector on this machine, reading the Modal feed (ports 18210 ws, 18211 tap)
cd ~/Work/inference/inference-observe
/home/gaurav/anaconda3/bin/python -m harness.collector --engine resin --remote modal-dict:arc-io-bridge/current \
  --port 18210 --tap-port 18211 --out runs/arc/live --notes runs/arc/notes.jsonl --label "Resin · gpt-oss-20b · Modal"
# 2. this run's ledger, levers, leases and spend into the board
cd ~/Work/Compilers/autoresearch-claude
/home/gaurav/anaconda3/bin/python -m web.io_feed --collector http://127.0.0.1:18210
# 3. the engine on Modal (1x H200, lease held for the whole run)
/home/gaurav/anaconda3/bin/python -m infra.io.launch observe --minutes 30 --speed 4
# 4. the board
cd ~/Work/inference/inference-observe/board && npx vite --port 18310
#    Plate I:  http://127.0.0.1:18310/?ws=ws://127.0.0.1:18210/ws     Plate II: add &plate=2 (or press A)
# visual regression, Plate II cases (mock sample + live views)
BOARD_URL=http://127.0.0.1:18310/ ARC_WS=ws://127.0.0.1:18210/ws node scripts/evaluate.mjs arc
```

Without a run, step 2 still fills Plate II. `?mock=arc` is a synthetic sample: everything in it is labelled sample, except the public bar.

## What the board reads from the ledger

Plate II draws only recorded data. A lane appears on it by writing these records with `arc.ledger.append`:

- **Our AgentX points:** `kind: "agentx_point"` in any stream, with `conc`, `p90_intvty` (tok/s/user), `tput_per_gpu`, `p90_ttft` (s), `tag`, `engine` and `gpus`. Fig. 6 plots them, and the header reports the best ratio against vLLM at the same interactivity (log-log interpolation, tagged as derived).
- **Kernel rewrites:** stream `kar`, one record per update, with `task` (K1...), `op`, `status`, `floor_us`, `ref_us`, `best_us`, `speedup`, `gate: {parity, perf}`, `shapes` and `evidence`. Until a task has records, it is drawn from its `levers.json` entry with dashes. Today K1-K4 show as "queued for kar", with nothing measured.
- **Experiments:** `*_start`/`*_done` pairs that share a `tag`, plus single-record runs (`op_tests`, `smoke_*`, `image_build_check`, `full_model_*`). A later `*_failed` record overrides the outcome. A start with no done and no live lease is shown as failed ("no completion record"), not left as testing forever.
- **Spend:** `modal billing report`, which lags by about an hour, is drawn as the billed line (measured). The leased GPU-hours after the last billed hour × $4.54/H200-hour list price is drawn dashed and tagged as an estimate.

## What the Resin tap reports, and what it cannot

These are declared in `tap.hello` and shown in the board's reading key ("?").

- **Steps:** every BatchPlan: phase, rows, scheduled tokens, committed tokens, enqueue→result time, and KV blocks held.
  - Batch members are Resin sequence ids (`s<id>`). The HTTP layer assigns its own ids from a separate counter, so a step cannot be joined exactly to a proxy request. Request lifecycles come from the proxy.
  - A request's engine queue time is not visible: the runner only sees scheduled work.
- **KV:** cache slab counts from Resin's `/metrics`, published about once a second.
  - Resin's `token_usage` counts evictable prefix-cache slabs as occupied. During the first run, 6,790 of 6,953 slabs were evictable, so the board would have read 100%. The tap reports live = (occupied − evictable) / capacity and cached = evictable.
  - Resin exposes counts but not which slab is free or cached, so the per-slab memory map (**M**) stays unstained.
- **Prefix hits:** exact per request, from `context_lengths` at each sequence's first prefill chunk.
- **Spec decoding:** Resin's draft/accepted/verify counters, as deltas. gpt-oss has no draft model, so this signal stays unstained; it turns on by itself when the counters move (DSpark).
- **Expert routing:** gpt-oss only (`IO_RESIN_MOE=1`). The tap monkeypatches `resin_models_cuda.gpt_oss.cuda._route` in memory, before graph capture. This costs one tiny `index_add_` per layer per step.

For lane A's DeepSeek engine (DP4/EP4), call `tap.attach(worker)` on each attention-DP driver's `DistributedWorker` before `DistributedEngine(worker, ...)`, with `instance=f"engine.dp{rank}"` and `moe=False`. `DistributedEngine` builds `Engine(worker, ...)` from it, so the same three methods are wrapped. A DeepSeek routing probe needs its own small adapter. These are not tested yet: the DeepSeek engine is not serving yet.

## What the tap costs (measured)

A tap must not change what it observes, so its cost is measured in the same container on gpt-oss-20b, 1x H200, at 4x replay speed.
- The replay goes straight to the engine (no proxy), alternating a fresh engine without any tap and one with the tap.
- Run `20261201-211654` measured the tap plus GPU expert counting, before the hot-path trim. 2 rounds each:

| workload | metric | no tap | tap + expert counting | change |
| --- | --- | --- | --- | --- |
| burst (saturated, 200 requests) | e2e p50 / p90 | 9,104 / 13,378 ms | 9,394 / 13,821 ms | +3.2% / +3.3% |
| burst | TTFT p50 | 4,012 ms | 4,342 ms | +8% |
| chat (light, 129 requests) | e2e p50 / p90 | 2,550 / 3,946 ms | 2,684 / 4,109 ms | +5.2% / +4.1% |
| chat | TTFT p50 | 41.4 ms | 44.1 ms | +6.5% |

Between the two rounds of the same configuration, results moved by up to 3%, so these are rough. Even so, the tap is not free.
- The trim: the scheduler-thread hook copies only what each phase needs, and the expert counter uses one kernel per layer instead of two.
- A three-way A/B (none / tap / tap + expert counting) follows below.

After the trim, run `20261201-213805` measured three configurations. Each got 2 fresh engines × 2 replays per workload, so 4 samples per cell (means; ranges in the run's artifact):

| workload | config | e2e p50 | e2e p90 | TTFT p50 |
| --- | --- | --- | --- | --- |
| burst | no tap | 9,130 ms | 13,371 ms | 4,132 ms |
| burst | tap | −0.1% | −0.3% | −0.4% |
| burst | tap + expert counting | +0.0% | −0.4% | −0.6% |
| chat | no tap | 2,494 ms | 3,810 ms | 39.3 ms |
| chat | tap | +0.6% | +0.4% | +1.4% |
| chat | tap + expert counting | +5.1% | +4.7% | +4.3% |

- The step tap now costs nothing measurable at this resolution: under 1.5% everywhere, inside the spread between rounds.
- The GPU expert counter, 24 `index_add_` kernels per step, costs about 5% when decode-bound at light load, and nothing measurable when saturated.
- It is therefore off by default: `ResinTap.attach(moe=None)` reads `IO_RESIN_MOE`, default 0. The dev launcher turns it on (`--moe 1`) for the board.
- Scored measurements should run with `--moe 0`, or with the tap off.

## Screenshots

All of these were captured with headless Chrome by `board/scripts/arcshot.mjs`.

- `img/lane_d_plate1_live_1600.png` and `img/lane_d_plate1_live_1920.png`: **Plate I, live.** Resin gpt-oss-20b on 1x H200 on Modal, through the `modal.forward` feed. The plate shows:
  - scheduler steps (Fig. 3) and expert routing over 24 layers × 32 experts (Fig. 4);
  - KV as live 2.0% / cached 65% / free 33%, all measured;
  - the run's summary and specimen log in the notes column.
- `img/lane_d_plate2_live_1600.png` and `img/lane_d_plate2_live_1920.png`: **Plate II, live** from this run's ledger.
  - Fig. 6: no point of ours yet, so the bar and targets are drawn and our curve is unstained.
  - Fig. 7: K1-K4 queued for kar.
  - Fig. 8: 11 levers, with 1 testing.
  - Fig. 9: GPU leases from 19:30, stacked against the cap of 5, plus billed and estimated spend.
- `img/lane_d_key_coverage.png`: the reading key, with the Resin tap's own account of what it reports.
- `img/lane_d_plate2_sample_synthetic_1600.png`: the `?mock=arc` **synthetic sample** (labelled as such on the plate). It shows how Figs. 6-7 read once our points and kernel results exist: dashed sample points against the bar, and K2/K3 with floor, best, speedup and gate.

Visual regression: `node scripts/evaluate.mjs` ran all 26 cases: 14 existing, 7 Plate II on the sample, and 5 Plate II/Plate I live with `ARC_WS`. There are no console errors except the `nodata` case, which aims at port 1 on purpose. The one text overlap it found (a long experiment id running into its verdict at 1366 px) is fixed.

## Runs and spend

The `lane_d` ledger stream has a start and an end record for each run; the artifacts are in `runs/dsv41-h200/artifacts/lane_d/`.

| Run | GPU lease | What happened |
| --- | --- | --- |
| `20261201-205525` | 1.6 min | Failed: the load loop's log directory was missing. The engine was ready in 70 s. |
| `20261201-205719` | 19.4 min | Tap, bridge and board verified live. All 5 workloads ok. Stopped early on purpose to measure the tap's cost. |
| `20261201-211654` | 21.0 min | A/B before the trim (above), then 15 min of serving: 49 replays, 4,466/4,466 requests ok, and the bridge carried 280k events with 0 dropped. |
| `20261201-213805` | 11.8 min | Three-way A/B after the trim (above). |

**Lane D spend: about $5 of $40.**
- GPU: 53.8 leased GPU-minutes on 1x H200, about $4.07 at the $4.54/h list price.
- CPU, memory, two image builds and the weight fetch: about $1.
- Billing confirms $0.38 through 21:00; the rest has not been billed yet.
- The engine and A/B runs never held more than 1 GPU. They waited for a lease when lane A and the vLLM reference held the other 4.

## Left running on this machine

All are lane D's own processes, and all are safe to stop:
- collector on :18210/:18211, reading `modal-dict:arc-io-bridge/current`, and waiting while no engine run is serving;
- `web.io_feed`, which posts to :18210 and runs `modal billing report` every 10 min;
- the Vite board on :18310.

Something else, not lane D, now listens on :18200; it was left alone.

## For the lead to decide

1. **The tap in scored runs.** The step tap costs nothing measurable, but the expert counter costs about 5% at light load. I propose:
   - scored AgentX measurements run with the tap off, or with `--moe 0`;
   - the board runs with the tap on.
2. **Exact request ↔ step joins.** These need Resin's HTTP layer to carry the request id (for example `X-Request-Id`) into the sequence. It is a small change to shared Resin code (`resin-http`/`resin-py`), so I did not make it.
3. **Lanes write the records Plate II reads:** `agentx_point` for our measured points, and the `kar` stream for kernel rewrites (schemas above). Until they do, Figs. 6-7 stay unstained.
4. **The $4.54/H200-hour estimate rate** for spend not yet billed is the list price I assumed. Correct it in `web/io_feed.py` if the account's rate differs.
