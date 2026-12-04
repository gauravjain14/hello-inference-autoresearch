# The registry's proof rule (lane G8, 2026-12-02)

A capability entry may say `fidelity: {"status": "passed", "proof": {"run", "stream", "index", "sha"}}`. The entry is
only a pointer. The registry (`arc/kb/registry.py`, `proof()`) checks the cited ledger record every time it matches,
and turns the capability on only when every check below holds. The first one that fails is the reason it stays off.

## What a proof must show
1. **A citation that points into a run.** `run` is a plain folder name under `runs/`; `stream` is `gate`; `index` is
   an integer; `sha` is the full 64-character hash of that line.
2. **A real run.** The run's first hashed `run_created` record says `dry_run: false`, and so does `spec.json`.
3. **The run's own record, unchanged.** Every stream's hash chain holds, and the run's anchored heads
   (`state/heads/<run>.json`, arc/anchor.py) match the files: nothing was appended, edited or cut after the
   orchestrator wrote it. The anchor repository (the root of trust) must hold the run's heads, and its last commit must
   include the record (the orchestrator commits after every gate verdict); a run with no anchor entry is never proof.
   Every commit it ever made for the run must still be a prefix of the files, so a later record cut off is found even
   when state/heads was rewritten to match. The record is signed with the orchestrator's key and names its own run
   (`rid`), so a copy in another run fails.
4. **A confirmed gate verdict.** `kind: gate_verdict`, `pass: true`, `verdict: confirmed`, and nothing in it says
   otherwise: no failed status, no failures, not simulated, mock, dry or sample.
5. **For this feature, model and machine, as the run says.** The record names `model`, `family`, `gpu`, `gpus`
   (count) and `engine`; model, GPU and count agree with the run's run_created record and `spec.json`. The feature is
   read from the engine's own report of what ran, `ran` (lane A's `attention_used`, copied by the gate): every phase
   the entry's `ran` names must show exactly that kernel ("not recorded" leaves it unproven), and no phase at all may
   say "ranks differ" or "mixed" or list more than one kernel (the lead's decision: that makes the run's engine
   evidence unproven). An entry with no `ran` can't be proven. A record that names
   another `capability` is not proof for this one. Never `provides`, never a setting.
6. **The exact engine commit and settings.** `commit` is the full commit the gate measured, and the record's `switch`
   (the arc_engine.json config and env the gate ran with) equals the entry's switch, empty parts aside. A proven set
   counts only as that exact set.
7. **Fidelity and speed measured.** `fidelity.pass` and `accuracy.pass` are true and fidelity has a measurement (KL or
   the practical rows); nothing was left unjudged (`runs.coverage` finds no missing rows). `perf` has a metric and a
   finite change, and the record has measured points or a step time.
8. **An independent review.** `review.status()` is clear: a fresh reviewer's verdict with no unaccepted blocking
   finding, and a passing negative control when the change touches the KV cache or graphs.
9. **Not withdrawn or overturned.** In the same run, after the record, the gate stream holds only `gate_started` and
   other signed verdicts; any other record (an erratum, a note, a correction of any name) withdraws it. A later
   verdict for the same capability or commit that does not pass overturns it, and so does a later record of its run
   that lists its lever as `reverted` (a failed or aborted integration). Any record, in any stream of any run, that
   names it withdraws it. A record names it by its hash (from 7 characters, any case), or by its position: fields
   naming the gate stream and its index, or "gate#0", in its own run; its run with "gate" (fields, "<run> gate#0",
   "runs/<run>/ledger/gate.jsonl") from another run. In its own control and acceptance streams (an owner's "void" note),
   its request or commit also names it. The exceptions only use or agree with it: the kinds another run writes when it
   uses a proof (`capability_enabled`, `capability_skipped`, `capability_plan`; an operator setting,
   `kb.proof_citing_kinds`), a KB finding that agrees (a confirmed lever result, a capability that says passed), and the
   review's own acceptances in its run. A later failing verdict for the same capability or commit, model and GPU in any
   run overturns it. Times are to the second, and one in the same second counts as later. A line that names the record
   but cannot be read counts as a withdrawal; other unreadable lines are ignored, and nothing crashes planning.

**Known limit, as with the operator token:** any program running as this user can rewrite the ledger files,
state/heads and the anchor repository's history together, or sign with the key in state/. The checks above catch
edits that leave any of them behind (lane S's cut-and-rewrite attack is caught by the anchor history), not an operator
who rewrites all of them.

## What a proof turns on
- **Same model, same GPU type and count:** the capability is on, as a prior. The run records the proof (run, hash,
  commit) with it, and its own gates measure the engine as usual. If the engine here does not contain the proven
  commit, it stays off, as a prior to re-verify.
- **Another model (even the same family) or another GPU (even the same architecture) or count:** off, state
  `reverify`, with the reason ("proven for gpt-oss-20b on 1x H200 at engine commit ... (run X, gate#3); this run is
  GPU B200: a prior to re-verify"). `match()["reverify"]` lists them, and the plan record and decision name them.
- Every match entry carries `proof: {"state": "proven" | "reverify" | "unproven", "why", "run", "stream", "index",
  "sha", ...}`. The run's `capability_enabled` and `capability_skipped` records carry it; `runs.capabilities_view`
  (`GET /v1/runs/{id}` `capabilities`) returns it, with `proof_now` (re-checked) for each enabled entry and the plan's
  `reverify` list. The report re-checks every proof a run used: a record that merely has a `proof` field no longer
  silences the warning.

## Where the gate's record comes from
`run_gate` signs `pass` (the verdict confirmed), `rid`, `model`, `family`, `gpu`, `gpus`, `engine`, `ran` (the engine
result's `attention_used`, "not recorded" when there is none) and `switch` into every verdict, next to what it already
held (commit, fidelity, accuracy, perf, points, review).

## Not built here, and why it matters
- **Nothing is proven yet in practice.** The orchestrator's engine result does not carry `attention_used` until lane P
  copies lane A's report into it (c6a189b, not on main), and lane A's vLLM prefill path records no kernel. No seed
  entry names a `ran`. Until all three land, every capability stays off: the rule is ready, the evidence is not.
- Two proven capabilities are each turned on, though they were never proven together (lane P's "exact set").
- Lane P's "two passes after a fail" and a shared order across runs: the rule takes one confirmed pass and orders
  verdicts across runs by their timestamps. A later failing verdict overturns a proof when it names the same
  capability or the same commit; one run's later failure of a different commit does not.
- Withdrawals are found by name (item 9). A correction in another run that names only the commit or the request is
  missed, and so is free text that names the record some other way.
