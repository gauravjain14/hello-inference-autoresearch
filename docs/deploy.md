# Release: a versioned engine, deployed behind auth, rolled back by id

Until now a run ended with a report and an integration branch. Nothing was deployed. The only serving endpoint
(`engine/resin/deploy/modal_serve.py`) was public with no auth. The `release` phase runs between `loop` and `report`.
Lanes L1 (capture) and L2 (the live loop, `docs/live_loop.md` on `lane-l2-loop`) build on it.

## 1. The artifact (`arc/release.py`, `build`)
A release is a record, never a branch name. It holds:
- **engine commit**: the commit that a signed `gate_verdict` passed (`confirmed` or `neutral`, integration lane), or
  the engine phase's own commit when no lever merged and the template engine passed its fidelity check. Anything
  else is built with `deployable: false` and a reason, and is never deployed.
- **engine settings**: `arc_engine.json` at that commit. Also `measured_config`, the config the gate's job ran with
  everything resolved. That config is what gets served. A release with no measured config on record is not
  deployable.
- **checkpoint**: the model id and the revision the weights phase fetched (the hub sha).
- **gates**: each verdict it passed (request, lane, rule, verdict, commit, reason). Only validly signed ones count.
- **image spec**: the git hashes of the files that build and run the image (`resin_app.py`, `resin_worker.py` and
  `serve_app.py` in `infra/launcher`, at the launcher's commit), the engine source path, the git hashes of the
  engine's lockfiles, and the GPU.

Its id is `rel-` plus the first 12 hex digits of the sha256 of everything above except the gates and
`measured_config`, so the same engine always gets the same id. It is stored in
`runs/<rid>/releases/<id>/release.json` and as `release_built` in the run's `releases` stream.

## 2. Deploy, behind auth, with readiness separate from liveness
- Each release is its own Modal app, `arc-<id>` (the id starts with `rel-`), and its own URL. That URL names the
  version. The live version is a pointer in the ledger (`current`), not a redeploy. This lets a router (L1/L2) send
  a canary share to one URL and the rest to another, and a rollback is a pointer move to an app that is still
  deployed.
- **Auth:** the serving app is a Modal Server (`app.server`, `unauthenticated=False`); every other web endpoint in the
  repo has `requires_proxy_auth=True`. Requests need Modal's proxy token (`Modal-Key` and `Modal-Secret` headers; OpenAI
  clients pass them as `default_headers`), kept in `state/serve_auth.json` (mode 0600), or a short-lived token made
  from the operator's Modal login (`arc/serving_auth.py`), which needs no token in the account. The ledger holds only
  the way, and a proxy token's fingerprint.
- **Its own launcher:** every deploy of a release, a rollback's included, runs from a checkout of the release's own
  launcher commit (`release.launcher_tree`). It is refused when that commit is gone, when the builder files there are
  not the ones the release's id was made from, or when the checkout was edited.
- **Checks** after `modal deploy` (`release.check`, repeated by `release.wait_ready`): *liveness* means `GET
  /health` returns 200. *Auth* means `GET /v1/models` with no token is refused (401/403). If it answers, the deploy
  fails and the app is stopped. *Readiness* means `/v1/models` lists the release's model and a one-token greedy
  completion returns 200. A deploy counts as ready only when all three pass within `release.ready_timeout_s`.
- **Serve mode:** `infra/launcher/serve_app.py`. It is the gate's image and worker (`resin_worker.py`), run with
  `serve_only`. It uses the model's own recipe, so it stops at EOS. The measured server ignored EOS for the harness.
  The kernels, the scheduler and the engine config are identical.
- **Settings (`spec.release`):** `deploy` (on; dry runs simulate it), `ready_timeout_s`, `probe_interval_s`,
  `canary_max_share` (0.5), `windows_k` (2). The release phase skips the pre-phase budget check, so its record is
  always written. A budget, timeline or stop halt during the deploy leaves the release recorded but not deployed, and
  the loop's verdict stands.
- **Router** (`infra/launcher/router.py`, lead's decision). A front door with bearer tokens; with no token file it
  binds only to loopback. Each new session goes to an upstream by recorded share (`share`) or by the fewest
  requests in flight (`least`, used by lane G2 for N engine copies). A session stays on its upstream, and an
  upstream that fails `/health` or refuses a connection is skipped. Every request is tagged `X-Arc-Upstream: <id>`.
- **Traffic recording** (lane L1's `docs/telemetry_schema.md`) is on. The serving app mounts the Modal volume
  `arc-resin-telemetry` and sets `RESIN_TELEMETRY_DIR=/telemetry/<line>`, one folder per engine line, because lane
  L2 reads one folder and tells releases apart by settings id. `RESIN_SETTINGS_ID` is the release id and
  `RESIN_ENGINE_COMMIT` the engine commit. An engine without lane L1's change ignores these settings and records
  nothing. Two settings in the deployer's environment:
  - `RESIN_TELEMETRY=0` turns recording off (no volume is mounted).
  - `ARC_TELEMETRY_SALT_SECRET=<name>` names a Modal secret that holds `RESIN_TELEMETRY_SALT`. Hashes then compare
    across restarts. The salt is never put in the image.

  `RESIN_TELEMETRY_CONTENT` (prompt and output content) is not passed through. `arc/live/pull.py` copies the volume's
  records to a folder on this computer, which is what L2 reads.

## 3. Canary and rollback: the rules of `docs/live_loop.md` §5
- **First deploy on a line:** there is no current engine to compare against, so it is a full deploy behind the
  readiness check. Every later deploy on the line is a canary.
- **Canary share** (`release.canary_share`) is derived, not fixed: `min(canary_max_share, n_min / (rate ×
  window_s))`. If even the cap cannot collect `n_min` per window, the canary shows "collecting". It is promoted
  after `k` trusted windows in a row that are no worse by the gate's rule. A regression, a higher error rate or a
  crash rolls it back at once. The statistics are L2's (`arc/live/drift.py`). `release.canary_step` applies the
  rule to L2's per-window verdicts.
- **One deploy at a time per engine line.** A line is the run that first deployed, plus child re-runs that name
  it. The lock is `runs/<line>/release.lock` plus the ledger: a `deploy_started` with no end means a deploy is in
  progress.
- **A rollback always wins.** A rollback request ends a pending deploy or canary (`deploy_superseded`). A deploy
  approved during a rollback needs a fresh canary.
- **Rollback by id:** `python -m arc.release rollback <rid> <id> --reason ...`. If no orchestrator holds the run,
  the CLI takes the run's lock and anchor and acts itself. Otherwise it files `rollback_requested` in `control`,
  and the orchestrator acts on it at its next check. The target is probed again (it is redeployed from its
  artifact if its app was stopped), then the pointer moves.

## 4. Records and alerts
In the `releases` stream (orchestrator-only): `release_built`, `deploy_started`, `deploy_ready`, `deploy_failed`,
`deploy_superseded`, `current`, `canary_started`, `rollback_done`, `rollback_failed`. In the `alerts` stream: kind
`deploy` (level `info` when ready, `critical` on failure) and kind `rollback` (`critical`). Each carries `alert_id`
(`deploy-<n>`, `rollback-<n>`). After a successful rollback comes `rollback_serving {alert, version, checks}`, the
restored engine seen serving. Only that record resolves a rollback alert (agreed with lane P). Each has `title`,
`summary`, `level`, `scope` (`release:<id>`) and `app` as text, plus `version`, `from_version`, `to_version`,
`reason`, `url` and `checks`. `rollback` is the kind L2's doc already names. Lane P adds `deploy` and `rollback` to
`ALERT_STREAMS` from `alerts` (agreed with lane P, 21:35).

## 5. Not in this change
Built since, in `docs/live_loop.md` section 9: the router for a line, the canary's share, its promotion and rollback.
Not built: a steering `deploy` proposal type (lane S).

## 6. GPU verification plan (when the lead gives a GPU)
On one H200, with a real finished run `$R` whose engine phase recorded `engine_commit` (any run from after this
change), and the proxy token saved: `state/serve_auth.json` = `{"key": "wk-...", "secret": "ws-..."}`, mode 0600.
Set `K` and `S` from it, and `H="-H Modal-Key:$K -H Modal-Secret:$S"`.
1. `python -m arc.release deploy $R`. Expect exit 0 and `deploy_ready` with all three checks `ok`, plus a `deploy`
   alert (`deploy-1`, level info). `python -m arc.release list $R` gives `current` and the `URL`.
2. No token: `curl -s -o /dev/null -w '%{http_code}\n' $URL/health` and the same for `$URL/v1/models` must both be
   401. With `$H` they must be 200 `{"status":"ok"}` and a list naming the model.
3. `curl $H $URL/v1/chat/completions -d '{"model":"<id>","messages":[{"role":"user","content":"Hi"}],"max_tokens":64}'`
   returns 200 with `finish_reason` `stop` (EOS honoured), not `length` at every length.
4. Rollback by id, the hard path: `modal app stop arc-<id>`, then
   `python -m arc.release rollback $R <id> --reason drill`. The probe fails, the release is redeployed from its
   artifact and checked again. Expect `rollback_done`, a `rollback` alert (`rollback-1`), `rollback_serving` naming
   it, and steps 2 and 3 passing again.
5. Router: `echo T > /tmp/tok; python -m infra.launcher.router --port 18100 --upstream <id>=$URL
   --upstream-header-file state/serve_auth_headers.json --token-file /tmp/tok`. The headers file is
   `{"Modal-Key": K, "Modal-Secret": S}`, mode 0600. `curl localhost:18100/v1/models` returns 401, and with
   `-H "Authorization: Bearer T"` it returns 200 with `X-Arc-Upstream: <id>`.
6. `modal app stop arc-<id>` at the end. Delete nothing.
The cost is two cold starts plus a few minutes of serving, about $5 to $10 on one H200. If this session's permission
check refuses `modal deploy`, the lead runs step 1 as written.
