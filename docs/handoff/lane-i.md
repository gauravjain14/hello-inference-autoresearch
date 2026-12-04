# Lane I handoff: Inkling 2 on Hopper (2026-12-02)

## What landed on main (merge abe9cad)

- **Attention off SM100** (`engine/resin/models/cuda/resin_models_cuda/inkling2/attention_sm90.py`): a port of the
  Triton kernel vLLM nightly runs on Hopper (FP32 output into the sink/gate, split KV for decode and verification).
  `attention.native_attention(device)` keeps the FA4 SM100 launches on SM100-family GPUs. NOTICE carries the vLLM
  attribution and image digest.
- **Experts on Hopper** (lane I-b, `humming_moe.py`, `inkling2/expert_humming.py`, `inkling2/expert_arithmetic.py`):
  Humming W4A16/W8A16 with BF16 activations, as vLLM runs them on H200. `resolve_backend` moves a preset's backend to
  the device's own.
- **Runner** (`inkling2/cuda.py`): one capability check (9.x, 10.x, 11.x), backend resolution, the attention path and
  expert activation format in benchmark metadata.
- **Presets** (`deploy/models.py`): `ModelSpec.alternate_gpus`; `inkling2-mini` listed H100/H200 in abe9cad and NO LONGER DOES
  (failed requalification on H200; never run on H100);
  `image_environment(model, gpu)` compiles for the selected GPU; `modal_bench` passes the detected GPU; Resin's own
  image installs humming-kernels 0.1.19.
- **Launcher**: the resin job defaults `draft_tokens` to the preset's published drafter (`published_drafter`); the
  fetch uses the preset's checkpoint patterns and required files (DSpark's `mtp.safetensors`); the product image
  installs humming-kernels and sets `HUMMING_CACHE_DIR`; `infra/launcher/resin_gpu_tests.py` runs Resin GPU tests on
  the product image under the lease.
- **AgentX accounting** (`infra/launcher/points.py`): errors count in the measured phase only; warmup errors are kept as
  `warmup_errors` for every engine.
- **KB**: `resin-inkling2-attention-hopper` (supersedes the SM100-only fact), capabilities
  `attention.relative_bias.vllm_sm90` and `moe.humming_w4a16` (fidelity PENDING on this branch; main's seed still says passed, wrongly, until the freeze lifts; origin ported:vllm), and
  `vllm-nightly-inkling2-h200-copy-tail-tokens`.

## Correction (read first)

The long-row fidelity of the Hopper engine is NOT established. Lane I told the lead that two vLLM tokens explained it; that
was an overgeneralization. Without them the pooled long-prompt KL k3 mean is 969 (band 0.0039), k3 > 100 at 46 positions of
row 13, and Resin is confidently wrong at some (16509: vLLM -0.00, Resin -12.32). The "accepted gpt-oss engine" baseline was
the lanep-fid probe, acceptance unchecked; the message of merge abe9cad repeats both errors. The erratum is in the
qualification ledger. Chunk 512 also differs from vLLM, for an unknown reason beyond the controller GEMM.

Scope of the qualification: 14 prompts up to about 33k tokens, all at reasoning effort 0.9. Inkling's template ignores a
`thinking` switch and reads only `reasoning_effort` (0.9 when none is sent), so the 6 dropped "thinking-on" prompts were exact
copies (lane P rendered the template) and GSM8K, and probably AgentX, ran at 0.9 too. The real gap is length: nothing over
about 33k tokens was checked (`long120k` is 135,391 tokens, over the 40,000 limit). GSM8K 0.945 was judged against run 165005's 0.95; the showcase reference scored
0.965 (n=200), which puts 0.945 at the edge of the spec's 0.02 tolerance.

**Verdict: FAIL** on the lead's requalification criterion; Inkling is out of the 2026-12-02 launch. vLLM nightly against itself
(chunk 8192 vs 1024, `runs/lane-i-vllm-self-1`): top-1 0.9196, mean |d| 0.232, k3 > 100 at 35, |d| > 5 at 31 / 34. Resin at
8192: 0.9197, 0.241, 55, 51 / 28. The bulk is the size of vLLM's own chunk sensitivity (the same-chunking re-score band, 0.998 /
0.0046, understates it); the tail is outside it. 17 positions are stable in vLLM and more than 5 off in both our chunkings (cut
chosen after the data; confirm on other rows). The q_len-shear guess is not supported: vLLM at chunk 1024 gives 2651 -20.39 and
2784 -17.25. Further vLLM chunk sizes are exploratory only.

One-token window boundary: not proven on GPU. Mutation checks: `kar/review/lane_i/` (CPU, dense model, not the kernel).

## Evidence

- Qualification `runs/lane-i-qual-r1-1202-172208/` (result, artifacts, `ledger/gate.jsonl` gate_verdict,
  `ledger/levers.jsonl`): GSM8K 0.945 vs 0.95; long rows parity top-1 0.920, |dlogprob| 0.24; AgentX c2 100.5
  tok/s/user, 14,397 tok/s/GPU; c4 57.7 tok/s/user, 15,755 tok/s/GPU (H200, context 1,048,576, DSpark-7).
- Chunk-1024 pass `runs/lane-i-qual-chunk1024-1202-182126/`: fidelity vs vLLM unchanged; GSM8K 0.955; our own long-row
  logprobs move by mean 0.10 nats between chunk 1024 and 8192 (flat from position 1, no step at the boundary).
- GPU tests: `state/resin_gpu_tests/lane-i-*.json` (attention 41 passed, 7 SM100/SM103-only skipped; decode
  benchmark: Mini global layer at 32k, batch 1, 54 us vs FA4 SM90's 811 us).

## Open (post-launch), in the qualification ledger's levers stream

1. A batch-invariant BF16 GEMM mode for SM90 (lane I-b). The per-layer diff named the first divergent op: the loop's
   `MessageController` down projection (`linear(normalized, down_weight)`, cuBLAS BF16, M-dependent from M = 4096). A replacement
   tried on lane-i-b-controller-bmm 4f66c1c (a batch-1 bmm) is NOT row-count invariant (its H200 test fails), so it neither fixes
   the controller nor shows that another op remains; the engine's gap to vLLM with it is unchanged (0.2411 vs 0.241). Lane I-b
   is replacing it with a fixed-K-order kernel (vLLM's `_k_group` form). Not for adoption.
2. Humming MoE launch cost (lane I-b): 48 us per expert layer at 1 token vs a 7.5 us weight-read floor.
3. A B300 regression run of the inkling2 runner (lane I).
4. Review LOWs: a batch-16 single-split decode test, the unsplit path at batch >= 100, Humming batch invariance above
   128 rows (lane I-b measured to 8,192), a per-architecture kernel-cache namespace.
5. Inkling 2 Small on Hopper (TP2): not qualified, so its preset stays B300-only.
