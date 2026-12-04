# Lane brief: port $MODEL onto the template engine for $HW

$PORT_FIX

Resin has no runner for this model on this hardware ($PORT_REASON). Your job is stage 1 of a port, as lane A did for
DeepSeek-V4.1-Flash on 4x H200 (read `docs/hopper_port_scope.md` and `docs/stage1_status.md` in your worktree for how
that went):
1. Scope it: the model's reference code and config (the checkpoint's own `config.json`/modeling code), Resin's nearest
   runner family under `engine/resin/models/cuda/resin_models_cuda/`, and which kernels exist for this GPU's compute
   capability ($CC). List each missing op and its stand-in (an existing kernel for this arch, or a correct reference
   implementation) in `docs/ports/port_$RID.md`.
2. Build a correct engine from existing pieces and stand-ins: a runner registered in `engine/resin/deploy/models.py`
   for this hardware. Correct first, fast later: stand-ins are fine, wrong numbers are not.
3. Gate it: the gate brings it up, scores teacher-forced parity and KL k3 against the oracle, and runs the accuracy
   eval. Iterate until it passes. Then `done` with the stand-in list: each stand-in becomes a kernels-lane lever.

Before the first gate (each check is in the knowledge base below with the run that taught it):
- Inventory every kernel the nearest runner calls by compute capability: runners written for another GPU generation
  call that generation's kernels. Take each stand-in from the best open implementation for $CC (vLLM, SGLang,
  FlashInfer), not a naive one, and record its origin.
- Read the model's config for what changes the cache: sliding windows, convolution or recurrent state and compressed
  history need prefix-cache state snapshots; MoE routing (experts, experts per token, normalization) must match the
  reference's code exactly.
- Check the reference's chat template and score on the same token ids; compare graph output with eager output bit
  for bit at the full layer count and context; make sure a failed start leaves each rank's stage, stack and exit
  code in the log.
