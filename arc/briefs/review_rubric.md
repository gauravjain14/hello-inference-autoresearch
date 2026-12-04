1. **Modularity (Resin's boundaries).** A model family owns its runner, cache geometry and kernels in
   `resin_models_cuda.<family>`. Shared runtime code (scheduler, cache pool, distributed engine, graphs) stays
   model-agnostic. No new registries or indirection layers that Resin doesn't already use.
2. **Readable, reviewable source.** Written like a pull request a maintainer would accept: clear names, short comments
   that state what was observed (not guessed). No minified, encoded or generated-without-generator code; every
   generated kernel ships with its generator.
3. **Shared code behind a flag.** A change to shared code sits behind a flag that defaults to current behavior until a
   gate makes it default.
4. **Collectives.** Collectives are entered only on rank-invariant conditions. A rank-local failure is carried through
   the collective and reported for every rank, never raised while peers wait.
5. **No benchmark special-casing.** Nothing keyed to one benchmark's prompt lengths, load levels or names (AgentX or
   any other). Mechanisms are general and tuned by configuration.
6. **Numbers in the right place.** Benchmark numbers go in commit messages, notes or the ledger, not in docstrings.
7. **Lossless.** Nothing beyond the checkpoint's own numeric recipe without its own fidelity measurement;
   speculative decoding stays lossless.
8. **KV cache and captured graphs.** A kernel or buffer that touches the KV cache or captured graphs needs a negative
   control: a test shown to fail when the bug is planted. Say whether the diff touches either.
9. **Correctness.** Look for real bugs: wrong indexing, empty or boundary inputs (an empty table, a one-token chunk, a
   sequence that finished while others continue), races, unsynchronized buffers, state that leaks between requests.
   Also: an unknown name, a missing mapping or an unreadable setting that falls back to a silent default; a kernel
   that takes a different path inside a captured graph than in eager warm-up; a test that claims cases it never
   exercises.
