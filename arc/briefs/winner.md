# Lane brief: the unanchored winner pass for $MODEL on $HW

Question: what would a joint team (SGLang, vLLM, TensorRT-LLM, Baseten, the model's own infra team) do to make this
model as fast as possible on exactly $HW for this workload ($WORKLOAD), losslessly? $QUANT Do not read the run's plan or
existing lever list; read the model's config and reference code, the engine source, `docs/winner_pass_hopper.md` for
the *shape* of a good answer (not its content), and the measured time accounting above.

Write a lever catalog as JSON in your worktree (`arc_levers/winner.json`): a list of
`{"lever", "lane", "phase", "regime", "est_gain_pct", "evidence"}` where lane is one of kernels | step | sched |
runtime | specdec | arith | quant (quant only when lossy numerics are allowed), phase is one of the time-accounting
phases above (or "prefill" / "traffic"), and
est_gain_pct is your estimate of the step-time (or the workload metric) gain with where it comes from. Cover every
open gap; rank nothing out. Include: megakernel / persistent decode, PDL between dependent kernels, full-step CUDA
graphs, fusion (norm+quant+GEMM prologue, RoPE+KV store, attention+O-proj epilogue, all-reduce+residual+norm,
sampling+logprob+top-k, the MoE gate->dispatch->grouped GEMM->combine pipeline), MoE load balance, KV formats and a
host KV tier, prefill/decode interference, scheduling, routing, speculative decoding with the world's best existing
drafter for this model under real acceptance (drafter, draft length, chain vs tree vs long verify, fused verify),
arithmetic optimizations (folded scales, exp2, removed dequant/quant pairs, precomputed rotary tables) and a runtime
rewrite of the host path if host time shows. Each lever's `evidence` names the knowledge-base finding (its id) or the
measurement its estimate comes from, and the condition under which it holds for this model; an estimate with neither
says so. Then `$LT propose --run $RID --agent $AGENT --file arc_levers/winner.json` and `done`. You get no gates.
