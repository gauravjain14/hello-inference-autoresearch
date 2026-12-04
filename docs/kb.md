# Knowledge base (`arc/kb`)

Findings tied to their evidence, per model family, hardware and workload (lessons table, `docs/lessons.md`, #20 and
"What gets built next" item 1). A finding is a **prior**: the planner and the orchestrator read it, and a newer
measurement that disagrees supersedes it. Nothing is edited or removed.

## A finding
| Field | Meaning |
|---|---|
| `id` | stable slug; a later record with the same id replaces the earlier one |
| `claim` | what was observed, in one or two sentences, with its numbers |
| `kind` | `fact` (a property of code, model or hardware), `measurement` (a measured regime), `lever_result` (a lever's measured effect) |
| `scope` | `family`, `hardware`, `arch`, `engine`, `workload`, `regime` (the served workload's bound: `prefill` or `decode`), `conc` (the concurrency points measured), `features` (below); absent or `"*"` means any; `arch` and `conc` may be lists, and match when they share a member |
| `evidence` | links: `ledger` (run, stream, a sha of at least 12 characters matching exactly one record, optional index), `artifact`, `doc` or `code` (path, optional verbatim `quote`, optional `commit`: the file as it is in that commit, so a note on a lane's branch is cited without a copy), `commit`, `public` (https URL on an allowed host) |
| `date`, `confidence`, `measured_by`, `source` | when; `high` (repeated, or read from code), `medium` (one measurement), `low` (inferred); which lane, agent or run; `ours` or `public` |
| `levers`, `effect`, `condition` | for lever results: the exact lever ids (`kb.lever_id`: the lever's name, case and spacing normalized); verdict and delta. `condition`: when the finding holds, `{"text": "when ...", "until": "<capability>"}`; `until` is optional and ends the finding once that capability exists |
| `structured` | machine-readable facts: `dequant` maturity (family-wide), `capability` (a fact that a capability exists, which ends conditions waiting for it) |
| `supersedes` | ids this finding overturns |

**Features.** `scope.features` lists what a run's model or deployment must have for the finding to apply, from
`kb.FEATURE_TAGS`: `moe`, `dense`, an attention kind (`mha`, `gqa`, `mla`, `sparse_mla`), `sparse_attention`,
`sliding_window`, `recurrent_state`, `prefix_state` (resuming a cached prefix needs a saved snapshot of per-sequence
state), `drafter`, `looped`, `quantized`, `single_gpu`, `multi_gpu`. Every entry must hold; `"a|b"` holds when either
does, `"!a"` when a is absent; a misspelt tag is refused. A run's tags come from its checkpoint's config
(`registry.model_features`, `registry.feature_tags`) and GPU count; when they are unknown, nothing is filtered on them.

**General findings.** `general/<failure|pattern|benchmark>/<slug>` in the seed: failure modes with their fixes,
performance patterns with their numbers, and benchmark and measurement facts, harvested from the DeepSeek-V4.1,
Inkling-2 and gpt-oss side runs of 2026-12-01 to 03. None names a model family; each says where it was measured and
holds where its scope and features fit ("Holds when ..."). They reach a model nobody here has run.

**Provenance.** Only our own measurements and public sources. Every evidence path is resolved: it must lie inside
the repository, and none of its components may be on the deny list (default `autoresearch-studio`, `arstudio`,
`Compilers/Neon`). A URL must be https on an allowed public host. Both lists are an operator setting
(`state/operator.json`, key `kb`: `deny`, `public_hosts`; `arc/kb/settings.py`). `add()` also verifies every link: a
missing file, a quote that isn't there, or a ledger sha that is short or ambiguous is refused.

## Where findings live
- `arc/kb/seed.jsonl`: reviewed findings, in git. Seeded on 2026-12-02 from lessons #20, `docs/time_accounting.md`,
  `runs/dsv41-h200/levers.json` and that run's ledger, the vLLM ports, the planner's calibration and the gpt-oss
  fidelity investigation. 23 findings.
- 2026-12-03: 17 public findings from Baseten's deepseek-ultrafast (github.com/basetenlabs/deepseek-ultrafast at
  49153cc, its README and commits, and Baseten's write-up on baseten.co, now an allowed public host): the c1 margin
  over vLLM (`dsv41-ultrafast-vs-vllm-c1`) and one `general/` finding per lever, each with its source lines.
- More reviewed findings are added with `kb.seed_add(finding)`: the same validation and link checks as `add()`, and
  an id already in the seed is refused (a correction supersedes it under a new id). The seed is in git, so every
  checkout of the app has it.
- `<canonical home>/state/kb.jsonl`: findings that runs add, hash-chained like the ledger. There is one store for every
  checkout, whatever `ARC_HOME` it runs with (`arc/canonical.py`).
  - The canonical home is `$ARC_CANONICAL` if set, else the main worktree (the first entry of `git worktree list`).
  - A home under the temp folder keeps its own store, so tests never touch the shared one.
  - The GPU lease log, the operator's settings (`operator.json`) and the billing cache are shared the same way.
  - The signing keys and each run's anchors stay with their home.
  - Until 2026-12-03 each checkout had its own store, so a finding written in one never reached runs in another.
    `python -m arc.kb stranded` lists the records old per-checkout stores still hold, and
    `python -m arc.kb adopt --by <name>` appends them here. Each keeps its original fields and gains
    `imported: {from, home, sha, ...}`; its evidence is verified in the home it was written in.
    Adopt refuses a record older than one of the same id already here.
  Reads take a shared lock and re-walk the chain; only the valid prefix is trusted (a torn line or a tampered record
  ends it), and ranking records a break once. Nothing is appended after a break: an operator runs
  `python -m arc.kb recover --by <name> --reason "..."`, which appends one recovery record chained to the last
  trusted record and naming every skipped line with its hash (nothing rewritten or removed); `python -m arc.kb chain`
  shows the chain's state. `add()` refuses evidence it can't verify here (a ledger of a run not in this checkout, a
  missing artifact); only a public URL may stay unchecked.
- Dry runs and runs with mock agents never add to either: their findings go to the run's own ledger stream `kb`,
  marked `sample`.

## Who reads it, who writes it
- **Planner.** Dequant maturity per architecture comes from `dequant` findings. Example: gpt-oss MXFP4 on Hopper is
  `mature` (measured), DeepSeek-V4.1 FP4 on Hopper and CDNA3 is `fallback` (fitted). `POST /v1/plan` returns the
  findings for the model family and hardware as `knowledge`.
- **Orchestrator ranking.** `rank()` multiplies each lever's expected gain by its KB prior: the **most recent
  applicable** result for that exact lever in the run's scope (family, hardware, engine, workload, regime,
  concurrency), never a product of several. x0.3 for a rejection, x0.6 neutral, x1.5 confirmed. A result whose
  condition has ended (its capability exists: a KB fact, or a lever this run merged that declared it in `provides`)
  does not apply. Each ranked lever shows `kb_prior`, the finding behind it, the older ones it outranked and the ones
  set aside. A prior never parks a lever; it only orders the work.
- **Agents.** Every lane brief has a knowledge-base section (`arc/kb/brief.py`): this model family's findings, the
  GPU's measured numbers on one line, then failure modes, performance patterns and benchmark facts whose scope and
  features fit the run, the lane's own topics first (`LANE_TOPICS`), each with when it holds and its evidence, within
  a cap per section. `agent_start` records the ids shown (`kb`).
- **Planner.** `/v1/plan`'s `knowledge` is filtered the same way: the model's features and the GPU count.
- **Hardware bring-up** (`docs/hardware_bringup.md`). The bring-up probe stores one `measurement` per hardware number:
  HBM bandwidth, GEMM throughput per dtype, and all-reduce and all-to-all bus bandwidth. Each has a stable id
  (`hw/<gpu>/<quantity>`; `hw/<gpu>x<count>/...` for the collectives), so the newest measurement replaces the older
  one. Its number is in `structured.hw`, and its evidence is the probe artifact and its ledger record. A later run on
  the same GPU type and count reuses these while they are fresh, and the floors cite them by id
  (`arc/hwprofile.py`).
- **Writes.** After the engine's time accounting, the run adds its largest gaps (`measurement`). After every measured
  gate verdict (confirmed, rejected, neutral), it adds a `lever_result` for the exact lever, whose evidence is the
  gate record's sha and the candidate commit, and which supersedes earlier results for that lever in the same scope.

## Capabilities: the template engine's registry
A finding of kind `capability` says what the template engine (Resin main) can already do, for which model family,
architecture and engine (its scope), and how to turn it on (`arc/kb/registry.py`). Its `structured` part holds:
- `capability`, a dotted id such as `scheduler.overlap` or `attention.prefill.vllm_sparse_mla`;
- `requires`, the model features it needs, for example `{"attention": "sparse_mla"}` or `{"moe": true}`;
- `switch`: `{"env": {...}, "config": {arc_engine.json keys}}`;
- `implementation`;
- `measured`: metric, value and baseline, with the finding's evidence links;
- `fidelity.status`: passed, pending or failed; "passed" cites `proof: {run, stream, index, sha}`, the gate record that
  passed it, and is only a claim until the proof rule checks it (`arc/kb/proof.py`, docs/registry_proof.md);
- `ran`: the kernels the engine must report it ran, `{phase: kernel}` (the engine's own `attention_used` report);
- `origin`: `resin`, `ours` or `ported:<engine>`;
- `status`: default, available, experimental or rejected;
- `covers`: narrow patterns for the levers it already does.

At plan time the orchestrator reads the model's features from its config: attention type, sparse indexer, sliding
window, MoE, quantization. It matches them, and turns on every capability in scope whose model features fit, whose
status is default or available, and whose proof holds for this exact model, GPU type and count. One proven for another
model or GPU stays off as a prior to re-verify (`reverify`). It writes their switches into the run's `arc_engine.json`
(committed, so every lane starts from them), and records each decision, on or off, with its reason and evidence:
`capability_enabled`, `capability_skipped` and `capability_plan` in the `capabilities` stream, plus a decision.
Lanes then start only for the gaps time accounting finds. A lever an enabled capability covers is parked, and
agents' briefs list what is on and what is off. The seed holds the generic Resin capabilities (overlap scheduling,
the prefix cache, decode CUDA graphs, chunked prefill) and the DeepSeek-V4.1 ones from `runs/dsv41-h200/levers.json`
and their merge commits. For gpt-oss-20b on H200, the generic ones match and the DeepSeek-V4.1 kernels don't.

## API
```python
from arc import kb
kb.query(family="deepseek_v41", hardware="H200")            # active findings in a scope
kb.relevant(limit=12, family=..., hardware=..., arch=...)    # most specific first, then newest
kb.lever_prior(lever_name, have={"mixed_prefill_decode_step"}, family="deepseek_v41", hardware="H200", conc=[16])
kb.add(kb.Finding(...))                                      # validated, hash-chained append; returns the sha
kb.verify(kb.load())                                         # every evidence link: True / False / None (can't check here)
kb.chain()                                                   # the store's chain: valid prefix, where it broke
```
Tests: `arc/tests/test_kb.py`.
