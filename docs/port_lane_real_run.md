# Port lane, real run: plan and pass criteria (lane G1)

The dry run (`arc/tests/test_bringup.py`) runs this spec with mocks and passes every criterion below. This is the
same run on a GPU. It starts only when the lead says so.

## The run

Spec: `docs/port_lane_real_run.json`. TinyLlama-1.1B-Chat (ungated, Llama architecture, model type `llama`; Resin has
no Llama runner) on 1x H100. Fixed ISL 1024 / OSL 256 at concurrency 1 and 8, 300 s per point. Budget $40, timeline
10 h. The lever lanes are off, so the run ends by itself after the engine phase ("no open levers"). The port agent
may gate up to 4 times and spend up to $25.

1. Merge `lane-g1-bringup` into main. The launcher's root is the main checkout, and the integration branch starts
   from its HEAD.
2. Launch from the main checkout:
   ```bash
   cd /home/gaurav/Work/Compilers/autoresearch-claude && /home/gaurav/anaconda3/bin/python -c "import json; from arc import runs; from arc.spec import RunSpec; rid = runs.create(RunSpec.model_validate(json.load(open('docs/port_lane_real_run.json')))); print(rid, runs.start(rid))"
   ```
3. When it ends: `/home/gaurav/anaconda3/bin/python -m arc.bringup <rid>`. Exit 0 means every criterion passed.

What runs (job caps from `JOB_MIN`; these are caps, not measurements): weights (CPU, about 2.2 GB), reference on vLLM
0.33.0 (up to 25 min), calibration (2 points, up to 35 min), the port agent's gates (each up to 50 min), and the
engine phase (up to 50 min). Worst case with 4 gates is about 5 h of H100, about $22 at $4.29/h. The $40 budget caps
it either way.

## Pass criteria (`python -m arc.bringup <rid>`)

| check | passes when |
|---|---|
| port_gate | a signed port-lane `gate_verdict`, confirmed or neutral, and the review clear to merge |
| engine | the engine phase measured the merged port, with no error |
| fidelity_band | KL k3 and top-1 in every position class inside the reference's own A/B band (the gate's `band_check`) |
| gsm8k_ci | the engine's GSM8K accuracy inside the reference's 95% CI (n = 200) |
| no_human_commit | every commit on `run/<rid>/integration` is by `arc` or `arc lane <name>`, and every merge is the orchestrator's `integrate run/<rid>/...` |
| no_operator | the report says "None: no operator action after launch." |

## Risks, worst first

- The real port writes model code under `engine/resin/models/cuda/`, which is KV and CUDA-graph code, so its merge
  needs a passing negative control. The common brief tells the agent how to register one. If the agent skips it,
  the run halts `review_blocked` and waits for a human, which fails `no_operator`.
- TinyLlama scores low on GSM8K, so `gsm8k_ci` has little power here. The KL band is the strong check. A second run
  on a stronger ungated Llama-architecture checkpoint would test accuracy properly.
- The Resin runner itself has not run on Modal yet; the real port agent writes it on this run. CPU smoke checks of
  the inputs, Dec 2 22:01-22:21 PST (run label `g1-smoke-1202`, no GPU):
  - `fetch` of TinyLlama into arc-hf-cache, anonymous: passed (2.2 GB, 8 files, revision `fe8a4ea1`, model type
    `llama`, max positions 2048).
  - `servable` on vLLM 0.33.0 (the pinned reference image): passed at the flags stage, `LlamaForCausalLM`.
  - `servable` with `engine: transformers`: passed at the registry stage (Transformers 5.20.2, `LlamaForCausalLM`).
    It ran on the pinned vLLM image, not the nightly image, so the nightly image is still unchecked.
  - `inspect` and `fetch` of a gated repo with `weights.hf_token_secret` set: not run. It needs a Modal secret
    holding `HF_TOKEN`, and only the owner can create one.
