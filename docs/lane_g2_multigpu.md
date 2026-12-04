# Lane G2: the engine job deploys the plan's layout

Branch `lane-g2-multigpu`, from main 5cd8584 (2026-12-02). CPU-tested only; no GPU run yet.

## Before this branch
- `resin_worker.py` built one runner on `cuda:0` with no process groups, and reported `"tp": 1`.
- `resin_app.DEFAULT_ENGINE` fixed max batch 64, chunk 8192 and memory fraction 0.90 for every model.
- `Orchestrator.engine_job` never passed the plan's layout, and `LAYOUT_FROM_PLAN` was never set.
- So gpt-oss-120b (Resin preset: 2 GPUs, attention TP2) got 2 GPUs leased but loaded on one.

## What the branch does
1. **The orchestrator passes the saved layout.** `Orchestrator.engine_job` passes `layout =
   steering.deployed_plan(rid)`: the layout saved at the engine phase's first `phase_start`, never the latest plan.
   `registry.LAYOUT_FROM_PLAN = True`. Nothing in `infra/launcher` reads run records (lane S's source check).
2. **Layout to topology: `infra/launcher/layout.py`.**
   - One co-located pool maps to Resin's `Parallelism`, one per engine copy.
   - DP attention: `attn_dp = pool.dp_attention`, `attn_tp = 1`. Otherwise `attn_tp = pool.tp`.
   - `ep = pool.ep`, `world_size = gpus_per_engine`, `copies = engines`.
   - With no planned layout, the registry preset's own topology runs, and the record says so.
   - Refused on the workstation, before any Modal app starts, with the reason:
     - PD or AFD pools;
     - pp > 1;
     - a host KV tier;
     - a GPU count other than the lease;
     - no registry runner for one copy's GPUs.

     The job never runs a different layout.
3. **The plan picks only what the engine can deploy (decision B).**
   - Every candidate carries `deployable` and `not_deployable`; pools carry `host_kv`.
   - The picks come from the deployable layouts.
   - The best layout overall stays on the list as `best_overall`, with its predicted gain and "not deployable yet:
     <reason>". The plan's summary names it.
   - Example, gpt-oss-120b on 2x H200: the pick is TP2. TP1 x2 is shown at +7.1% tok/s/GPU predicted, not deployable
     because Resin's 120b preset is 2 GPUs.
4. **Several GPUs: one process per GPU.**
   - Started with `resin.process.spawn`, then NCCL, `ParallelGroups` and `DistributedWorker`/`DistributedEngine`. This
     is the protocol of Resin's `deploy/modal_serve.py` and infra/h200's `rank_main`. That function itself is
     DeepSeek-only.
   - Only rank 0 submits work and writes results.
   - With DP attention, every driver runs the same passes, and the decode warm-up ends on a driver vote. A two-driver
     test shows that the old local exit puts the drivers out of step.
   - A failing rank ends the job with its traceback.
5. **Engine copies (decision A).**
   - N workers run, each on its own GPUs and port, behind lane G5's router (`infra/launcher/router.py`, flags
     `--policy least --require-all --exit-on-down`) on the job's port.
   - Copy 0 is measured; the other copies only serve. The load runs through the router.
   - The diagnostic pass is skipped for copies, and the result says so.
6. **Recorded.**
   - The result's `deployment` holds the topology built from `groups.topology`, plus:
     - each rank's device;
     - the layout id;
     - the copies;
     - the settings and where each one came from.
   - The result also has `tp` and the router's per-copy counts.
   - `job_resin` fails the job if the engine ran another topology or fewer copies.
7. **Settings come from the model's Resin preset (`max_batch_size`, `prefill_chunk_size`, `gpu_memory_utilization`).**
   - `arc_engine.json` still overrides them.
   - For gpt-oss, 64/8192/0.90 becomes 128/8192/0.95; the lead approved this.

## Not yet (worst first)
1. **The registry requires `count == preset.world_size` for one engine.**
   - This blocks 120b TP1 x2 (+7.1% predicted) and 20b TP2/TP4, though gpt_oss's runner supports TP, DP and EP.
   - Next step: accept any world size that `parallelism_capabilities` allow. The fidelity gate still judges every run.
2. **Host KV tier: refused.**
   - Resin's `MemoryCacheStorage` is proven only on DeepSeek ADP (infra/h200). Its behaviour under TP with non-driver
     ranks is unknown.
   - The planned size (409 GB for 120b TP2) fills the container's 384 GiB limit.
   - Lane S now saves `kv` in `steering.LAYOUT`. It isn't on main yet.
3. **PD and AFD layouts: refused.** They need separate prefill and decode engines and a KV transfer.
4. **Copies.** The `router.py` that copies need is on lane-g5-deploy (52b3ee3), not on main yet. The image check
   imports it.

## GPU verification run (needs the lead's word)
- **Launch.** `POST /v1/runs` with:
  `{"model":"openai/gpt-oss-120b","hardware":{"gpu":"H200","count":2},"workload":{"conc":[1,8,32]},"budget_usd":40,
  "lanes":{"kernels":false,"step":false,"sched":false,"runtime":false,"arith":false}}`.
  - Nothing is pinned. The plan's own pick should be `2x-h200-tp2-vllm`.
  - Cost: about 2 h of 2x H200 at $4.99/GPU/h across the reference, the AgentX baseline and the engine job, about
    $25.
  - Stop the run once the engine phase is done.
- **Pass rule:** all of the following must hold.
  - (a) The plan phase's `chosen` is `2x-h200-tp2-vllm`, `chosen_by` is `planner`, and `best_overall.id` is
    `2x-h200-tp1-x2-vllm`.
  - (b) The engine phase's first `phase_start.deployment.chosen` equals (a)'s `chosen`, and equals `layout.chosen` in
    the engine job's `params.json`.
  - (c) `artifacts/resin/resin.json` has:
    - `deployment.world_size == 2`, `attn_tp == 2`, `attn_dp == 1`, `ep == 1`, `source == "plan"`;
    - `deployment.chosen` equal to (a);
    - `tp == 2`;
    - two `devices`, both "NVIDIA H200";
    - `engine_config.max_batch == 128` and `gmu == 0.95`, with `settings_source` "preset".
  - (d) The job has no `error`. The fidelity gate passes, and GSM8K is within the reference's band.
  - (e) Every concurrency point has `valid` true, `requests > 0` and `harness_rc == 0`, recomputed with `gpus=2`.
  - (f) `worker.log` shows both ranks loaded and captured, and has no traceback.
- **Second run, for copies, after G5's router is on main.** gpt-oss-20b on 2x H200, nothing pinned.
  - The pick is `2x-h200-tp1-x2-vllm`.
  - The pass rule is (b) to (f), with these changes:
    - `deployment.copies == 2`;
    - `world_size == 1`;
    - `tp == 1`;
    - `router.upstreams.c0.requests > 0` and `router.upstreams.c1.requests > 0`;
    - `diag.skipped` is present.
