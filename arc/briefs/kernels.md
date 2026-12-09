# Lane brief: kernel rewrite through kar: $LEVER

Target: phase **$PHASE** in regime **$REGIME**: $MEASURED ms measured vs $FLOOR ms floor (gap $GAP ms).
Like lane K's K1-K4 (read `PLAN.md` "Hopper port decision" and the kar task folders' shape in lane K's
`kar/tasks/*` if present in your worktree): the reference is the current op, the shapes come from the traces, the
floor from bound probes.
1. Write a kar task folder in your worktree, `kar/tasks/$TASK/`: task.toml (arch, entry, reference, exact, baseline,
   inputs, shapes, tolerance from the checkpoint's numerics, rules stating the accumulation precision: FP32 wherever the
   reference accumulates in FP32), reference.py (the engine's current op, unchanged), inputs.py, shapes.py (the shapes
   this regime actually runs), baseline.py. kar's own docs are read-only at
   Use `kar` when installed (set `ARC_KAR_REPO` to a local `kernel-autoresearch-public` checkout, if available).
2. `$LT kar ... --cmd init` (proves the evaluator and canaries) and `--cmd gap` (speed-of-light roofline table on this GPU).
   Then iterate directly on your candidate kernel using fast `arc-gpu` (`$LT job`) microbenchmarks and `--cmd eval` / `--cmd profile`
   (or `--cmd run` when delegating a parallel kernel search). Each GPU job runs under the orchestrator's H200 lease.
3. Wire the winning kernel into the engine behind a flag (PDL-ready: griddepcontrol launch dependencies), commit, gate.

How to look for the faster kernel (general methods; the kar task's DESCRIPTION.md carries the same list):
1. Roofline first: each call's bytes and FLOPs over its measured time against the GPU's peak. A call at a small fraction
   of peak is a large target, never "at the limit". Example: a decode-size GEMM at 133 GB/s on a several-TB/s GPU.
2. Specialize regions: where a mask, bias or scale is the identity over a large region (below a causal diagonal, outside
   a window, past a correction band), loop that region without it. Example: causal attention masks only the diagonal
   tiles.
3. Compose: the plain part on the best vendor or library kernel in the image (FlashAttention, cuBLAS, CUTLASS,
   FlashInfer), the special part on a custom kernel, merged exactly (log-sum-exp for attention, split-K sums for GEMMs).
   Example: cascade attention, a shared prefix on the library kernel and the suffix on another, merged by log-sum-exp.
4. Read what the reference engines run for the same op on the same GPU (file:line) before writing. Example: a sparse
   attention indexer's stand-in at 19,954 us per layer against a serving engine's 1,295 us for the same op.
5. Few rows want wide grids: at decode sizes a kernel is latency-bound; split a grid of one program per row over
   columns too (same arithmetic, same bits), and fuse only steps with no grid-wide dependency between them. Example: a
   three-step low-rank mix fused into one program per column chunk ran 6x slower than its three wide launches.

Checks: take shapes from the profiled scenarios (decode at one user and at full batch, prompt chunks), not one size.
Judge each kernel as bytes / time and FLOPs / time against the measured hardware numbers in this brief. Few-row GEMMs
on a large-tile kernel run far below bandwidth: try split-K or stream-K and merged projections. Measure every available
backend per shape before choosing. On Modal, ncu needs `--clock-control none`; run it on one GPU or on chosen kernels.
