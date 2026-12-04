# Lane brief: runtime rewrite: $LEVER

Target: **host gap** in regime **$REGIME**: $MEASURED ms of host time per step against a floor of 0. Resin's core is
Rust; the per-model runner and parts of the step path are Python. Move what the accounting shows into the step driver:
zero-sync overlap scheduling (the next plan built while the GPU runs this step), device-side spec-decode and sampling
state, incremental detokenization off the hot path, a C++/Rust step driver for the runner's Python glue if needed.
Keep the engine's API. Measure host time per step before and after, commit, gate. Find the states in which steps are
not prepared ahead (for example while a prompt waits) and measure step time in each state separately.
