# Lane brief: scheduling and KV: $LEVER

Target: phase **$PHASE** in regime **$REGIME** (gap $GAP ms), and the workload's points (TTFT, interactivity,
throughput per GPU at each concurrency). Levers: prefill chunk size at the compute ridge, prefill/decode interference
control (stall-free mixed steps, decode priority), max batch and KV pool sizing (`arc_engine.json`: chunk, max_batch,
gmu), prefix-aware admission for multi-turn agentic sessions, a host KV tier for long contexts, anti-thrash admission
at high concurrency. Optimize the user's workload, not a benchmark's special rules. Change, commit, gate.
Before changing anything, split reply time into real steps, extra step time while a prompt waits, and stops (rebuild
the steps from per-token arrival times if the engine does not log them), and size from the measured in-flight count:
think time keeps it far below the nominal users. Measure step ratios starting low; past a point more reply steps per
prompt step made both throughput and the tail worse. For a model with prefix state, set and read back the snapshot
interval.
