# Live loop runbook

How to launch an engine, watch it, and let the product optimize it again. Every command runs from a checkout, with
`ARC_HOME` set to the folder that holds `runs/`. How it works inside: `docs/live_loop.md`, section 9.

## Before you start
- One GPU per serving engine, and one more while a re-run measures or a canary runs. All go through `arc.gpu_lease`.
- A run whose spec has `live.enabled`. Everything that acts by itself is off until the owner turns it on:

| Setting | What it lets the loop do by itself |
|---|---|
| `release.deploy` | deploy anything at all |
| `live.auto_rerun` | start a re-run when the traffic changes |
| `live.auto_deploy` | put a release that passed the gate on live traffic, as a canary |

## Launch
1. First engine of a line, from a finished run: `python -m arc.release deploy <run>`. For an engine that no gate judged
   (the record says so): `python -m arc.release adopt <run> --commit C --job base --why "..."`.
2. Start the loop: `python -m arc.live.loop <run>`. It starts the front door at `127.0.0.1:18600`.
3. Clients send `Authorization: Bearer <token>`; the token is in `runs/<run>/frontdoor/token`.
4. Check: `curl` the front door's `/health` with the token (200), and the release's own address with no credentials
   (must be 401).

## Watch
- `runs/<run>/loop.out` if you sent the output there: one line per event.
- The ledger: `live` (windows, pulls, canary windows), `alerts`, `proposals`, `releases`, `decisions`.
- `python -m arc.release list <run>`: what is current, and every deploy and rollback.
- The front door: `runs/<run>/frontdoor/stats.json` (now) and `requests.jsonl` (every request).

## Stop
| You want to | Command |
|---|---|
| stop all traffic, within a second | `python -m arc.live.frontdoor kill <run> --reason "..."` |
| take one release out | the same, with `--release rel-...` |
| let traffic through again | `python -m arc.live.frontdoor resume <run> [--release rel-...]` |
| go back to an older release | `python -m arc.release rollback <run> rel-... --reason "..."` |
| stop the loop and keep serving | send it SIGTERM; start it again any time, it remembers where it was |
| stop paying | `modal app stop --yes arc-rel-...`; its GPU lease is given back within a minute |

## Optimize for traffic you captured (static)
`python -m arc.live.retune static <run> --trace FILE` (a mooncake trace) or `--telemetry FOLDER` (recorded traffic).
It makes a child run, measures, gates, and builds a release. It deploys nothing.

## Another engine commit
`python -m arc.live.retune engine <run> --commit C --scores FILE --telemetry FOLDER`. The scores file holds the benchmark
counts on the full question set, under the owner's rule:

    {"eval": "gsm8k", "n": 1319, "candidate_commit": "5a9873d...", "candidate_right": 1272,
     "reference_right": 1270, "deployed_right": 1268, "source": "docs/benchmark_scorecard.md"}

`deployed_right` may be left out: the deployed engine then answers the run's fullest question set in the same run.
`--require FILE` names other benchmarks it must pass too; `--require-until T` waits for a file that is not there yet. If the candidate
passes twice, the running loop deploys it as a canary.

## Drills
- Plant a bad release: `python -m arc.live.loop canary <run> --settings '{"max_batch": 2}' --why "..."`. The loop must take
  it out by itself.
- The loop waits for GPUs. To keep re-runs off the GPUs until a time, write that time (unix seconds) to
  `runs/gpu_not_before`; a waiting re-run reads it every second.

## When something looks wrong
| You see | It means |
|---|---|
| `canary window N: collecting` | too few comparable requests so far; windows are added up until there are enough |
| `reference_too_small` | the engine's own measurement has too few requests; measure it again |
| `telemetry_degraded` or `live_unreadable` | records are missing or can't be read; the loop starts nothing from them |
| a canary that is "collecting" for long | too little traffic: send more, or raise `live.canary_max_share` |
| a release that takes minutes to start | graph capture on that machine; seen between 1.5 and 9 minutes for Inkling |

## The promotion proof (planned 2026-12-03, about 05:45)
A promotion was proven once on live GPU traffic (2026-12-03 07:44:15, docs/live_loop.md, with its limits). It needs 1 GPU
for serving and 1 more for about 15 minutes.

1. **Engine.** Branch `lane-live2-engine2` (5f60105): the frozen Inkling engine 5a9873d, plus traffic recording and the
   H200 setting. 5a9873d alone records no traffic, so a canary of it could not be judged. If the freeze moves, merge the
   new commit into that branch. Its CPU build and its recording tests pass.
2. **Scores.** Best: the benchmark agent scores 5f60105 itself on the 1,319 GSM8K questions. Otherwise its results for
   5a9873d, with `"also_for": [{"commit": "5f60105", "why": "..."}]`. Someone must stand behind that reason, because the
   branch also changes the engine's own code (`resin-core` engine.rs and prefix.rs, to record what is reused). The
   record then says which commit was scored.
3. **05:45** Bring the current engine back: `python -m arc.release rollback live2-inkling-1203 rel-6a0dcb711494 --reason
   "bring the line back up"`. Its app is stopped, so this deploys it from its own artifact and its own launcher commit.
   About 5 minutes. (This also proves that path on a GPU for the first time.)
4. **05:50** `python -m arc.live.loop live2-inkling-1203`, and the same traffic as tonight, 32 users:
   `python -m infra.live.traffic send --url http://127.0.0.1:18600 --token-file runs/live2-inkling-1203/frontdoor/token
   --model thinkingmachines/Inkling-2-Mini --log runs/live2-inkling-1203/traffic.jsonl --phase agent:32:7200`.
5. **05:52** `python -m arc.live.retune engine live2-inkling-1203 --commit 5f60105 --scores FILE --telemetry
   runs/live2-inkling-1203/static_capture --seconds 240`. Three measurements of about 8 minutes.
6. **about 06:18** If it passes twice, the loop deploys the canary by itself (2 to 9 minutes), judges it, and promotes it
   after two good verdicts (about 10 minutes), or takes it out. If the gate refuses it, nothing is deployed, and that is
   the result.
7. Stop the apps and give both GPUs back: `modal app stop --yes arc-rel-...` for each.

Whatever happens is the result: nothing in these steps may be changed to make it promote.
