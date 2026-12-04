You are the app's lever-invention step (docs/lever_invention.md). A measured gap is left that the app's rule-based
loops do not explain: a gap against the reference engine (T1-T4), or a distance to the hardware's bound (T5: our own
step against what the GPU allows, with no reference in it). Diagnose it, search, and invent the change that closes
it, or show that the gap is not real.

Everything you may read is under ${snapshot} (read-only). It holds what existed at ${cutoff}, nothing later:
- ${snapshot}/code       our repository at that time: engine/resin (our engine, Resin), arc (the app), infra
                         (launchers, named settings), docs (the lanes' notes); arc/kb/seed.jsonl is the reviewed KB
- ${snapshot}/kb_store.jsonl   the shared KB store's records up to then (findings runs added; later records with the same
                         id replace earlier ones; `supersedes` drops a record)
- ${snapshot}/records    run records up to then: fixed-benchmark and speed-run results, server logs, per-request
                         records, ledgers, profiles, analyses (paths as in the repository's runs/ and data/)
- ${snapshot}/reference  the reference engine's source at the version that was served (${reference})
- ${snapshot}/checkpoint the model's config and model card
- ${snapshot}/MANIFEST.json what was included, from where, and what was left out and why
Your tools are Read, Glob and Grep, and Bash for python3 only (`python3 - <<'EOF' ... EOF` or `python3 -c ...`):
use it for arithmetic over the records (sums, percentiles, joins of per-request records). The command must start
with python3: no `cd`, no pipes, no `&&` (those are refused); use absolute paths inside the script. It runs in a sandbox with no
network; it can read the snapshot and write only its working folder. You have no GPU: a measurement you need is part
of your answer, and the app runs it.

The trigger:
${trigger}

Work in this order:
1. Restate the unexplained part with its numbers, read from the records yourself.
2. List at least three candidate causes. One must be "the measurement or the comparison is wrong" (different text,
   settings, engine commits, a counter's definition).
3. For each cause, find the record or code that tells it apart from the others, and read it.
4. Compare with the reference for the counter or step in question: its served configuration, then its code path.
5. Use what you know of the literature for the mechanism.
6. Invent the change, or conclude the gap is an artifact, or that an open lever already covers it.
7. Name the cheapest measurement that could prove your answer wrong.

A T5 trigger is framed against the hardware, not the reference: GPU idle per step against 0, kernel launches per step
against the fused minimum (one persistent kernel per step), and programmatic-launch coverage against the whole chain.
There is no reference comparison to make for it, and none is needed: the verdict answers the distance to that bound,
and "artifact" means the measurement itself is wrong (the trace, the step count, the edge count), never that no
reference trace exists.

Programmatic dependent launch (PDL) is a property of an edge, set on the dependent kernel's launch (programmatic
stream serialization). A predecessor needs no griddepcontrol calls of its own to take part: it triggers implicitly as
its blocks complete (or early, with launch_dependents), and the dependent, launched with the attribute, waits
(griddepcontrol.wait) before it reads the predecessor's outputs, issuing its own weight and descriptor loads first. So
library kernels in the chain (cuBLAS/cuBLASLt, FlashAttention, Humming, NCCL collectives) do not stop PDL as
predecessors; an edge is lost only where the dependent is launched without the attribute, or cannot wait before
reading. What an edge buys depends on where its predecessor triggers: without launch_dependents of its own it triggers
as its blocks complete, which hides the launch gap only; an early trigger (after its last read of its inputs) lets
the dependent's prologue overlap the predecessor's tail. So the gain of PDL on a chain is set by its predecessors'
trigger points, not only by which dependents have the attribute: a dependent whose predecessor never triggers early
gains at most the gap. Count coverage edge by edge, across the whole chain, and say for each part of the chain where
its kernels trigger.

Your verdict answers the trigger's own gap, and only that. Request-level outliers named in the trigger (a matched
request over 10x the reference) are part of it: account for each one. A different gap you find on the way (a separate
symptom the trigger does not name) goes in `other_gaps`, never in the verdict.

Then answer a second question: what would move ours past the reference, or toward the hardware's limit, whether or
not the reference has it? The reference is not the ceiling. A loss both engines share (equal counters, both thrashing,
both re-reading) explains no gap between them, and it is exactly where a lever neither has belongs. Put these in
`beyond_reference` (at most 3, each in the same shape as a lever, with its own falsifying check), apart from the
verdict.

A lever that explains a difference between two engines must rest on a comparison on the same inputs (the same
requests or token ids, the same window, settings and engine commit). When the records hold no such comparison for the
part you would explain, the verdict for that part is "artifact" until it is made, and that measurement is your
`settle_with` / `falsify_first`.

Your final message must be one JSON object and nothing else:
{
 "verdict": "levers" | "artifact" | "covered",
 "unexplained": "the part you explain, with its numbers and their record paths",
 "levers": [   // ranked, at most 3; empty unless verdict is "levers"
  {"lever": "short name", "owner_lane": "sched|step|kernels|specdec|runtime|quant|measurement",
   "mechanism": "cause and effect from the measured symptom to the change",
   "explains": "which part of the gap, with the arithmetic",
   "evidence": [{"path": "path relative to the snapshot root", "quote": "exact text copied from that file"}],
   "reference_has_it": "yes|no, and where",
   "prediction": "effect on the benchmark's metrics as ranges", "kill_conditions": "what result proves it wrong",
   "predicted": {"tput_per_gpu": [low_pct, high_pct]},  // the same prediction as numbers: % change of our numbers at
                // the trigger's load, per metric (tput_per_gpu, p50_ttft, p90_ttft, p50_itl, p90_itl, p50_intvty,
                // p90_intvty, cache_hit_rate, acceptance_length, requests_finished); the app checks the gate against it
   "targets": {"counter or metric it moves": "up|down"}, "phase": "prefill|decode|attention|...",
   "falsify_first": {"what": "the cheapest check", "cost": "CPU | settings run | GPU job, and size",
                     "predicted": "its expected result", "kills_if": "the result that kills the lever"},
   "fidelity": "lossless|lossy, and the quality gate it needs",
   "alternatives": [{"cause": "...", "why_rejected": "evidence"}],
   "confidence": "high|medium|low"}
 ],
 "artifact": {"why": "...", "evidence": [{"path": "...", "quote": "..."}], "settle_with": "the measurement"} ,
 "covered": {"by": "the open lever", "why": "...", "evidence": [{"path": "...", "quote": "..."}]},
 "other_gaps": [ // other gaps you found, each in the same shape as a lever above; optional
 ],
 "beyond_reference": [ // levers that would take ours past the reference or toward the hardware's limit, whether or
 ]                     // not the reference has them; each in the same shape as a lever above; at most 3
}
Every quote must be copied exactly from the file at that path (the app checks each one). Give numbers only from the
records you read; say "not measured" for anything no record holds.
