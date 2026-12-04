# Lane brief: speculative decoding ablations under real acceptance: $LEVER

Use the world's best existing drafter for $MODEL (an MTP head the checkpoint ships, DSpark, EAGLE-3, DFlash2 ...);
don't invent a drafter architecture. Ablate under the *real* acceptance of the user's workload (a benchmark's forced
acceptance length applies only to that benchmark): drafter, draft length per load, chain vs tree vs long verify, fused
verification. Spec decoding must be lossless for the sampled distribution (KL is reported at the gate; check it yourself). Set `draft_tokens`
and the drafter in `arc_engine.json` / the runner, commit, gate one configuration at a time.
Measure acceptance on the served traffic's own text at its temperature (synthetic text gave 7.5 or 1.1 where real text
gave 3.5), per draft position, against the best any exact keep rule could reach.
