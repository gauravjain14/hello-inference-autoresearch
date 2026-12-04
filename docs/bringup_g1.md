# Model bring-up for any checkpoint (lane G1)

Design note, 2026-12-02 (lead's audit, 21:26 PST). Gap: a model outside Resin's seven families goes to a port lane
that the product has never carried end to end; the reference must load in vLLM; weights come from Hugging Face
anonymously only.

## Worst problem found: the port gate reads the wrong registry

`infra/launcher/job.py: job_resin` picks the runner with `resin_runner(spec.model, ...)`, which reads
`engine/resin/deploy/models.py` from the launcher's own checkout, not from the candidate (`resin_src`). A port lane
registers its runner on its own branch, so its gate fails with "no Resin registry runner" every time, and so does
the engine phase after the merge (`p_engine` reuses the stale feasibility answer). The dry run never showed this
because the mock engine job ignores the registry. Fix: the registry is read from the checkout being measured, in
the real job and in the mock alike.

## 1. Weights input (`RunSpec.weights`)

- `hf_token_secret`: the name of a Modal secret holding `HF_TOKEN`. The fetch function mounts it; the token never
  reaches the launcher, the spec, the ledger or a log. The field refuses a value that looks like a token.
- `path`: a checkpoint directory on this machine (uploaded once into `arc-hf-cache` under `arc/weights/<model>/<manifest
  sha>`) or `arc-hf-cache:<dir>` already on the volume. The revision is the manifest's sha.
- Feasibility needs the config before the weights phase: local path, read here; gated, private or volume path, a
  config-only fetch (the same fetch job, `*.json` patterns, on CPU). Every later job gets the checkpoint's volume path
  (`ckpt`) instead of an HF snapshot lookup.

## 2. Hugging Face Transformers reference fallback

- The reference ladder (`arc/reference_engine.py`) gains a last runnable rung, engine `transformers`, after vLLM
  nightly and before SGLang. Its CPU check: Transformers' own config loader and an `AutoModelForCausalLM` class for
  the architecture (no `trust_remote_code`).
- It runs in the reference app's image (same volume, same output files: `oracle/row*.npz`, `gsm8k.json`), so the
  fidelity gate and `fidelity.ab_band` take it unchanged. Its noise band is its own: the A pass scores each sequence
  alone, the B pass re-scores them padded in one batch (other kernels and shapes), and the gate's band is the spread
  between the two.
- It is not a serving engine, so it gives no performance bar: calibration records that, and the report says the goal
  is measured against the first engine measurement, not against a reference server.

## 3. The port lane, provable

- Dry run: `TinyLlama/TinyLlama-1.1B-Chat-v1.0` on 1x H100. No Resin runner, so `p_engine` staffs a port lane from
  `arc/briefs/port.md`. The mock port agent does the brief's steps through the lane tools: `docs/ports/port_<rid>.md` with the
  missing-op list, a `ModelSpec` for the model in `engine/resin/deploy/models.py`, commit, gate. The mock engine job
  reads the registry of the checkout it measures, so a port without a runner fails its gate. Test: port
  gate_verdict confirmed or neutral with a clean review, merged, engine phase done, every commit by arc or a lane.
- Real run (when the lead gives a GPU): the same spec (`docs/port_lane_real_run.json`) with `dry_run` false, on 1x
  H100. `python -m arc.bringup <rid>` checks the pass criteria: a port-lane `gate_verdict` confirmed or neutral with
  a clear review; KL k3 and top-1 inside the reference's A/B band (`band_check`); GSM8K inside the reference's 95%
  CI; no human commit on the integration branch; no operator action. Plan and command: `docs/port_lane_real_run.md`.

## Not in scope tonight

The Llama runner itself (the real port agent writes it on the GPU run); SGLang as a reference; `trust_remote_code`
models.
