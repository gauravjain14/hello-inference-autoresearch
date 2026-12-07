"""The live loop: watch what a deployed engine serves, optimize it again when the traffic changes, and put the result
on live traffic safely, without a person (docs/live_loop.md, "The live loop, running").

    python -m arc.live.loop <run> [--for SECONDS]
    python -m arc.live.loop canary <run> --settings JSON --why "..."      (a drill: the running loop deploys and judges it)

One process per run, holding the run's lock (no orchestrator may run at the same time). Each turn it:

  pull      copies new traffic records from the serving volume (arc/live/pull.py)
  watch     closes every window whose requests can all have finished, profiles it, tests it for drift (arc/live/watch.py)
  re-run    on a drift proposal, starts a settings re-run on the captured traffic in its own process and its own child
            run (arc/live/retune.py). spec.live.auto_rerun off: the proposal waits for the owner
  canary    deploys a re-run's gated release beside the current one (spec.live.auto_deploy off: it waits), gives it the
            share the statistics need, and reads each window's verdict (arc/live/drift.py canary_window)
  end       promotes it after k good windows in a row, or takes it out at the first bad one; a crash takes it out at
            once. Then the traffic it was optimized for becomes the reference

The owner's controls always win: spec.release.deploy off (nothing is deployed), the kill switch (arc/live/frontdoor.py:
a canary under it is taken out), a rollback by id, and a stop. Everything it does is in the run's ledger: `live`,
`alerts`, `proposals`, `releases`, `decisions`.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from arc import ledger, release, remote_end, runs
from arc.live import drift, frontdoor, proposal, pull, records, retune
from arc.live import profile as P
from arc.live.watch import Watch
from arc.telemetry_trace import to_trace

SLACK_S = 20.0  # for the volume to show what a container wrote, and for a pull


class Live:
    def __init__(self, o, puller, *, folder: Path, reference: dict, envelope: dict | None, clock=time.time,
                 sleep=time.sleep, rotate_s: float = 60.0, rerun=None, rerun_result=None, deploy=None, look=None,
                 routes=None, killed=None, door=None):
        """o: the run's Orchestrator (its ledger, its releases). The last seven are the parts a test replaces."""
        self.o, self.rid, self.spec = o, o.rid, o.spec
        self.live = self.spec.live
        self.s = drift.Settings.from_spec(self.live)
        self.pull, self.folder, self.clock, self.sleep, self.rotate_s = puller, Path(folder), clock, sleep, rotate_s
        self.rerun = rerun or self._rerun
        self.rerun_result = rerun_result or self._rerun_result
        self.deploy = deploy or self.o.deploy
        self.look = look or self.o._look
        self.routes = routes or (lambda ups: frontdoor.routes(self.rid, ups))
        self.killed = killed or (lambda: frontdoor.killed(self.rid))
        self.door = door or (lambda: frontdoor.stats(self.rid))
        self.down = 0  # looks in a row at which the current release did not answer its health check
        self.file = ledger.ROOT / "runs" / self.rid / "live" / "state.json"
        self.file.parent.mkdir(parents=True, exist_ok=True)
        st = json.loads(self.file.read_text()) if self.file.exists() else {}
        self.next_t0: float | None = st.get("next_t0")
        self.max_e2e = float(st.get("max_e2e") or 5.0)
        self.child: dict | None = st.get("child")  # the re-run in progress: {"run", "proposal", "profile"}
        self.canary: dict | None = st.get("canary")  # {"version", "t0", "verdicts", "share", "bad_looks", "child"}
        self.told: dict = st.get("told") or {}
        self.routed: str | None = st.get("routed")  # the current release as the front door was last told
        rel = release.state(o.read)
        cur = rel["built"].get(rel["current"] or "") or {}
        self.watch = Watch(reference, self.s, convert=to_trace, out_dir=self.file.parent / "traces",
                           parent_run=self.rid, parent=self.spec, live_run=self.rid,
                           parent_commit=cur.get("engine_commit"), envelope=envelope, state=st.get("watch"),
                           rerun_budget_usd=self.live.rerun_budget_usd, min_replay_s=self.live.min_replay_s)

    # ---- records ------------------------------------------------------------------------------------------------
    def save(self) -> None:
        tmp = self.file.with_suffix(".tmp")
        tmp.write_text(json.dumps({"next_t0": self.next_t0, "max_e2e": self.max_e2e, "child": self.child,
                                   "canary": self.canary, "told": self.told, "routed": self.routed, "watch": self.watch.snapshot()},
                                  default=str))
        tmp.replace(self.file)

    def write(self, recs: list[dict]) -> None:
        for r in recs:
            if r["kind"] == "proposal":
                self.o.rec("proposals", "proposal", status="proposed", **{k: v for k, v in r["item"].items()},
                           summary=r["item"]["rationale"])
                self.on_proposal(r["item"])
                continue
            body = {k: v for k, v in r.items() if k != "kind"}
            stream = drift.STREAM.get(r["kind"], "alerts" if r["kind"] == "sol_alert" else "live")
            self.o.rec(stream, r["kind"], **body)
            if r["kind"] in drift.TITLES or r["kind"] in ("alert_closed", "sol_alert"):
                self.o.log(f"{r['kind']}: {r.get('summary') or r.get('why')}")

    def say(self, key: str, text: str) -> None:
        """A state that lasts is said once, when it changes."""
        if self.told.get(key) != text:
            self.told[key] = text
            self.o.rec("live", "state", about=key, summary=text[:600])
            self.o.log(f"{key}: {text}")

    # ---- one turn -----------------------------------------------------------------------------------------------
    def tick(self) -> None:
        st = release.state(self.o.read)
        if st["current"] is None:
            return self.say("serving", "nothing is deployed for this run: there is no traffic to watch")
        self.o.serve_rollbacks()
        if self.canary and release.state(self.o.read)["canary"] is None:  # an operator's rollback ended it
            self.say("canary", f"{self.canary['version']} is no longer the canary (an operator's rollback)")
            self._stop_app(self.canary["version"])
            self.canary = None
            self.set_routes()
        self.follow_rollback()
        try:
            got = self.pull.sync()
            readable = True
            if got.new or got.bad or got.changed:
                self.o.rec("live", "pulled", files=len(got.new), bad=got.bad, changed=got.changed, bytes=got.bytes,
                           seconds=got.seconds, summary=f"{len(got.new)} record files copied and checked"
                           + (f"; {len(got.bad)} refused" if got.bad else ""))
        except pull.Unreadable as e:
            readable = False
            self.say("pull", str(e))
        if readable:
            self.say("pull", "the serving volume can be read")
        self.windows(readable)
        self.follow_child()
        self.serve_requests()
        self.follow_canary()
        self.follow_current(release.state(self.o.read)["current"])
        self.save()

    def follow_rollback(self) -> None:
        """An operator's rollback moved the line's pointer: the traffic follows it, and the release it left is stopped."""
        cur = release.state(self.o.read)["current"]
        if self.routed is None or cur == self.routed or self.canary:
            return
        left = self.routed
        self.set_routes()
        self.o.rec("live", "state", about="rollback", summary=f"traffic moved from {left} to {cur} (an operator's rollback)")
        self.o.log(f"traffic moved from {left} to {cur} (an operator's rollback)")
        self._stop_app(left)
        self.next_t0 = self.clock()

    def follow_current(self, version: str) -> None:
        """The current release failing its health checks is an alert. Modal restarts its container by itself; going back
        to an older release is the owner's call (`python -m arc.release rollback`)."""
        up = ((self.door() or {}).get("upstreams") or {}).get(version)
        self.down = 0 if up and up.get("ready") else self.down + 1
        if self.down == 3 and self.told.get("current") != "down":
            self.told["current"] = "down"
            self.o.rec("alerts", "deploy", **release.alert(
                "deploy", "critical", version, f"{version} does not answer", "the current release failed three health "
                "checks in a row: live traffic is not served", outcome="down", mode="current",
                alert_id=self.o._alert_id("deploy")))
        elif self.down == 0 and self.told.get("current") == "down":
            self.told["current"] = "up"
            self.o.rec("live", "state", about="current", summary=f"{version} answers again")

    def serve_requests(self) -> None:
        """An operator's canary request (control stream, `python -m arc.live.loop canary`): the current engine with
        other settings, for a drill. It has no gate verdict, its record says so, and it is judged like any canary."""
        if self.canary or self.child:
            return
        done = {r.get("request") for r in self.o.read("live") if r.get("kind") == "canary_request_done"}
        for i, r in enumerate(self.o.read("control")):  # a child run that passed its gate (arc.live.retune engine)
            if r.get("kind") == "candidate_offered" and i not in done:
                self.o.rec("live", "canary_request_done", request=i, version=r.get("version"), child_run=r.get("child"),
                           summary=f"{r.get('version')} from {r.get('child')} is offered by {r.get('by')}"[:400])
                self.child = {"run": str(r.get("child")), "proposal": None, "t": self.clock(), "pid": None}
                return self.follow_child()
        done |= {r.get("request") for r in self.o.read("control") if r.get("kind") == "canary_withdrawn"}
        for i, r in enumerate(self.o.read("control")):
            if r.get("kind") != "canary_requested" or i in done:
                continue
            if not isinstance(r.get("settings"), dict) or not r["settings"]:
                self.o.rec("live", "canary_request_done", request=i, version=None, summary="a canary request without "
                           "settings was refused")
                continue
            st = release.state(self.o.read)
            cur = st["built"][st["current"]]
            rel = release.with_settings(cur, {**cur["measured_config"], **r["settings"]},
                                        {**(cur.get("engine_settings") or {}), **r["settings"]}, run=self.rid, gates=[],
                                        source=f"drill, not gated: {r.get('why')}")
            d = self.o.dir / "releases" / rel["version"]
            d.mkdir(parents=True, exist_ok=True)
            (d / "release.json").write_text(json.dumps(rel, indent=1, sort_keys=True, default=str) + "\n")
            if rel["version"] not in st["built"]:
                self.o.rec(release.STREAM, "release_built", **rel, summary=f"release {rel['version']}: {rel['source']}"[:600])
            self.o.rec("live", "canary_request_done", request=i, version=rel["version"], settings=r["settings"],
                       summary=f"canary of {r['settings']} asked for by {r.get('by')}: {r.get('why')}"[:600])
            if not self.spec.release.deploy:
                return self.say("deploy", f"{rel['version']} is not deployed (release.deploy is off)")
            return self.start_canary(rel["version"])

    def due(self) -> dict | None:
        """The next window whose longest request can have finished and been recorded, or None."""
        if self.next_t0 is None:
            self.next_t0 = self.clock()
        t1 = self.next_t0 + self.s.window_s
        if self.clock() - t1 > 10 * self.s.window_s + 2 * self.max_e2e + self.rotate_s + SLACK_S:
            self.say("gap", f"nothing was watched from {time.strftime('%H:%M:%S', time.localtime(self.next_t0))} to "
                            f"{time.strftime('%H:%M:%S', time.localtime(self.clock()))}: the watcher was not running")
            self.next_t0, self.watch.windows = self.clock(), []
            return None
        if self.clock() < t1 + self.max_e2e + self.rotate_s + SLACK_S:
            return None
        return {"t0": self.next_t0, "t1": t1}

    def windows(self, readable: bool) -> None:
        while (w := self.due()) is not None:
            lines = records.read_window(self.folder, w["t0"], w["t1"]) if readable else None
            if lines is None and self.clock() < w["t1"] + self.max_e2e + self.rotate_s + SLACK_S + 2 * self.s.window_s:
                return  # unreadable now: wait two windows before calling the traffic unreadable
            good = [r for r in records.clean(lines or []).records]
            if good:
                self.max_e2e = min(600.0, max([self.max_e2e, *(r["e2e_s"] for r in good)]))
            self.next_t0 = w["t1"]
            if not self.canary:
                self.write(self.watch.ingest(lines, w))
            else:  # two engines serve: its traffic is judged as a canary's, and drift waits for one engine again
                self.canary_window(lines or [], w)
            self.save()

    # ---- the re-run ---------------------------------------------------------------------------------------------
    def on_proposal(self, item: dict) -> None:
        if not self.live.auto_rerun:
            return self.say("re-run", f"{item['id']} is proposed and waits for the owner (live.auto_rerun is off)")
        if self.child is not None:
            return self.say("re-run", f"{item['id']} waits: {self.child['run']} is still running")
        child = self.rerun(item)
        self.child = {"run": child, "proposal": item["id"], "t": self.clock(), "pid": getattr(self, "child_pid", None)}
        self.o.rec("proposals", "accepted", id=item["id"], by="live.auto_rerun", child_run=child,
                   summary=f"{item['id']} started by itself as {child} (live.auto_rerun is on)")
        self.o.log(f"{item['id']}: child run {child} started")

    def _rerun(self, item: dict) -> str:
        from arc.agents import worktree
        st = release.state(self.o.read)
        rel = st["built"][st["current"]]
        is_code_evolution = item.get("kind") == "code_evolution" or item.get("action") == "launch_code_evolution"
        if is_code_evolution or self.live.rerun_kind == "engine":  # full code-evolution loop off deployed commit
            if is_code_evolution and "launch_spec" not in item.get("content", {}):
                from arc.spec import Origin
                spec = self.spec.model_copy(deep=True)
                spec.origin = Origin(
                    parent=self.rid,
                    parent_commit=rel["engine_commit"],
                    live_run=self.rid,
                    proposal=item.get("id"),
                    alert=(item.get("content") or {}).get("alert_id"),
                )
                if (item.get("content") or {}).get("budget_usd"):
                    spec.budget_usd = float(item["content"]["budget_usd"])
            else:
                spec = proposal.launch_spec(item["content"])
            spec.release.deploy = False  # the live loop deploys, as a canary; the child only optimizes
            spec.workload.duration_s = self.spec.workload.duration
            child = runs.create(spec)
            self.child_pid = runs.start(child)
            return child
        spec = proposal.launch_spec(item["content"])
        spec.release.deploy = False
        spec.workload.duration_s = self.spec.workload.duration
        src, _ = worktree(self.rid, f"release-{rel['version']}", rel["engine_commit"])
        moved = sorted({m["name"] for m in (next((r for r in reversed(self.o.read("alerts")) if r.get("kind") == "drift"),
                                                 {}).get("measures") or [])})
        child = retune.prepare(spec, rel=rel, src=src, oracle_file=retune.oracle(self.rid), moved=moved,
                               what=f"{item['content']['requests']:,} live requests ({item['id']})",
                               max_jobs=self.live.rerun_jobs, gate=self.live.gate)
        self.child_pid = retune.start(child).pid
        return child

    def _rerun_result(self, child: str) -> dict | None:
        """The re-run's result, or None while it runs. A process that ended without one is a re-run that failed."""
        f = ledger.ROOT / "runs" / child / "retune.json"
        if f.exists():
            return json.loads(f.read_text())
        if remote_end.born((self.child or {}).get("pid") or 0):
            return None
        built = [r for r in ledger.read(child, release.STREAM) if r.get("kind") == "release_built" and r.get("deployable")]
        if self.live.rerun_kind == "engine" and built:
            rel = {k: v for k, v in built[-1].items() if k not in ("kind", "t", "summary")}
            return {"winner": {"engine_commit": rel["engine_commit"]}, "why": f"the run's gate: {rel.get('source')}",
                    "release": {**rel, "line": self.rid}}
        return {"winner": None, "why": "its process ended without a release"}

    def follow_child(self) -> None:
        if self.child is None:
            return
        res = self.rerun_result(self.child["run"])
        if res is None:
            return
        child, self.child = self.child, None
        rel = res.get("release")
        self.o.rec("live", "rerun_done", child_run=child["run"], proposal=child["proposal"], winner=res.get("winner"),
                   why=res.get("why"), version=(rel or {}).get("version"), tried=res.get("tried"),
                   summary=f"{child['run']}: " + (f"{res['winner']}: {res['why']}" if rel else
                                                  f"the re-run did not beat the current engine; keeping it ({res.get('why')})")[:560])
        if not rel and not child["proposal"]:
            return self.say("re-run", f"{child['run']} gave no release: {res.get('why')}")
        if not rel:
            # Tier 1 -> Tier 2 auto-escalation: if config retuning failed while an open SoL structural trigger exists,
            # escalate automatically to a full code-evolution campaign instead of accepting a low-SoL plateau!
            if (
                self.watch.sol_state.last_escalation == "tier2_code_evolution"
                and not str(child.get("proposal") or "").startswith("evolve-")
                and self.live.auto_rerun
            ):
                esc_item = {
                    "id": f"evolve-from-{child['proposal']}",
                    "kind": "code_evolution",
                    "action": "launch_code_evolution",
                    "rationale": f"Tier-1 config retune ({child['run']}) failed to close structural SoL triggers {self.watch.sol_state.last_trigger_codes}; escalating to full code evolution.",
                    "content": {
                        "parent_run": self.rid,
                        "trigger_codes": list(self.watch.sol_state.last_trigger_codes),
                        "budget_usd": self.live.rerun_budget_usd,
                    },
                }
                self.o.rec("proposals", "proposal", status="proposed", **esc_item, summary=esc_item["rationale"])
                return self.on_proposal(esc_item)
            return self.keep_current(f"the re-run did not beat the current engine; keeping it ({res.get('why')})")
        if rel["version"] not in release.state(self.o.read)["built"]:
            d = self.o.dir / "releases" / rel["version"]
            d.mkdir(parents=True, exist_ok=True)
            (d / "release.json").write_text(json.dumps(rel, indent=1, sort_keys=True, default=str) + "\n")
            self.o.rec(release.STREAM, "release_built", **rel, summary=f"release {rel['version']} from {child['run']}: "
                       f"{res['winner']}"[:600])
        if not self.spec.release.deploy:
            return self.say("deploy", f"{rel['version']} passed its gate and is not deployed (release.deploy is off)")
        if not self.live.auto_deploy:
            return self.say("deploy", f"{rel['version']} passed its gate and waits for the owner (live.auto_deploy is off)")
        self.start_canary(rel["version"], child["run"] if child["proposal"] else None)

    def keep_current(self, why: str) -> None:
        """The deployed engine stays, and this traffic is known: it raises no second alarm."""
        item = next((r for r in reversed(self.o.read("proposals")) if r.get("kind") == "proposal"), None)
        if item:
            self.write(self.watch.veto(item))
        self.say("re-run", why)

    # ---- the canary ---------------------------------------------------------------------------------------------
    def set_routes(self, canary: str | None = None, share: float = 0.0, only: str | None = None) -> None:
        st = release.state(self.o.read)
        url = lambda v: (st["ready"].get(v) or {}).get("url")  # noqa: E731
        cur = only or st["current"]
        ups = [{"id": cur, "url": url(cur), "share": round(1 - share, 4)}]
        if canary:
            ups.append({"id": canary, "url": url(canary), "share": share})
        self.routed = cur
        self.routes(ups)

    def restore_routes(self) -> None:
        """After a restart: the current release, and the canary in progress with its share."""
        c = self.canary if release.state(self.o.read)["canary"] else None
        self.set_routes(c["version"], c["share"]) if c else self.set_routes()

    def start_canary(self, version: str, child: str | None = None) -> None:
        """Deploy a gated release beside the current one, and give it a first share of the live traffic."""
        if self.killed()["all"] or version in self.killed()["releases"]:
            return self.say("deploy", f"{version} is not deployed: the kill switch is on")
        from arc.orchestrator import Halt
        try:
            out = self.deploy(version)
        except Halt as h:
            if h.kind in ("ledger_tampered", "stopped"):
                raise
            out = {"deployed": False, "why": f"{h.kind}: {h}"}  # the budget or the time limit: nothing was started
        except Exception as e:  # noqa: BLE001 - whatever broke, its app must not stay up with nobody watching it
            out = {"deployed": False, "why": f"the deploy broke: {type(e).__name__}: {e}"[:400]}
            self._stop_app(version)
        if not out.get("deployed") or out.get("mode") != "canary":
            self.keep_current(f"{version} could not start as a canary: {out.get('why')}")
            return
        share = self.share()
        self.canary = {"version": version, "t0": self.clock(), "verdicts": [], "share": share, "bad_looks": 0,
                       "child": child, "since": None, "windows": 0}
        self.set_routes(version, share)
        self.next_t0 = self.clock()  # the canary's windows start with its traffic
        self.o.rec(release.STREAM, "canary_share", version=version, share=share, cap=self.live.canary_max_share,
                   summary=f"{version} gets {share:.0%} of new sessions")
        self.o.log(f"canary {version}: {share:.0%} of new sessions")

    def share(self) -> float:
        """The canary's share of new sessions: the owner's cap. Only an equal share (one half) can show that it is no
        worse at the same load; a smaller cap can still take a bad canary out, and promotes nothing."""
        return self.live.canary_max_share

    def follow_canary(self) -> None:
        """Between windows: the kill switch and a crash take the canary out at once."""
        if not self.canary:
            return
        v, stop = self.canary["version"], self.killed()
        if stop["all"] or v in stop["releases"]:
            return self.end(False, f"the kill switch is on: {(stop['all'] or stop['releases'][v]).get('reason')}")
        checks = self.look(v)
        self.canary["bad_looks"] = 0 if checks.get("ok") else self.canary["bad_looks"] + 1
        if self.canary["bad_looks"] >= 3:
            return self.end(False, "the canary crashed: it failed three checks in a row "
                                   f"({json.dumps({k: checks.get(k) for k in ('liveness', 'ready', 'error')}, default=str)[:200]})",
                            crashed=True)

    def canary_window(self, lines: list, w: dict) -> None:
        """One window of canary traffic. Windows are pooled until both sides have enough comparable requests for a
        verdict: at a low request rate one window alone never has (seen live on 2026-12-03)."""
        c, st = self.canary, release.state(self.o.read)
        cur, since = st["current"], c.get("since") or w["t0"]
        c["windows"] = c.get("windows", 0) + 1
        if since < w["t0"]:
            lines = records.read_window(self.folder, since, w["t1"]) or []
        side = lambda v: [r for r in lines if isinstance(r, dict) and r.get("settings_id") == v]  # noqa: E731
        lost = [r for r in lines if not isinstance(r, dict)]  # torn lines and dropped records: both sides carry them
        verdict = drift.canary_window(side(cur) + lost, side(c["version"]) + lost, self.s, share=c["share"],
                                      door=self.replies(since, w["t1"], cur, c["version"]))
        judged = verdict["judged"]
        word = ("no worse" if verdict["no_worse"] else "worse" if judged else "collecting")
        self.o.rec("live", "canary_window", version=c["version"], against=cur, window={"t0": since, "t1": w["t1"]},
                   n_current=len(side(cur)), n_canary=len(side(c["version"])), **verdict,
                   summary=f"canary {c['version']}: {word}: {verdict['why']}"[:600])
        self.o.log(f"canary window {c['windows']}: {word}: {verdict['why']}")
        if judged:
            c["verdicts"].append({k: v for k, v in verdict.items() if k not in ("split", "speed", "errors")})
            c["since"] = w["t1"]
        elif verdict["unfair"]:  # whatever made the split uneven, its requests are no evidence: start over
            c["since"] = w["t1"]
        else:
            c["since"] = since
        step = release.canary_step(c["verdicts"], self.spec.release.windows_k)
        if step["action"] == "promote":
            self.end(True, step["why"])
        elif step["action"] == "rollback":
            self.end(False, step["why"])
        elif c["windows"] >= self.live.canary_max_windows:
            self.end(False, f"{c['windows']} windows without {self.spec.release.windows_k} good verdicts in a row: "
                            "not shown to be as good as the current engine")

    def replies(self, t0: float, t1: float, cur: str, can: str) -> dict | None:
        """Failed and total replies of each release as the front door counted them: what its clients saw."""
        f = frontdoor.folder(self.rid) / "requests.jsonl"
        if not f.exists():
            return None
        n = {cur: [0, 0], can: [0, 0]}
        for ln in f.read_text().splitlines():
            try:
                r = json.loads(ln)
            except ValueError:
                continue
            if r.get("upstream") in n and isinstance(r.get("t"), (int, float)) and t0 <= r["t"] < t1:
                n[r["upstream"]][1] += 1
                n[r["upstream"]][0] += not isinstance(r.get("status"), int) or r["status"] >= 500
        return {"current": tuple(n[cur]), "canary": tuple(n[can])}

    def end(self, promote: bool, why: str, crashed: bool = False) -> None:
        c = self.canary
        out = self.o.end_canary(c["version"], promote, why, windows=c["verdicts"],
                                flip=lambda keep: self.set_routes(only=keep))
        self.canary = None  # only now: an error above leaves the canary, and the next turn ends it
        if not out["ok"]:
            self.say("canary", out["why"])
            self.set_routes()
            return
        self.next_t0 = self.clock()  # one engine serves from here on
        if out["result"] == "promoted":
            prof = self.profile_of(c.get("child"))
            if prof:  # the traffic it was optimized for is the reference now, and the alert closes
                self.write(self.watch.detector.rebase(prof))
                self.watch.windows, self.watch.proposed_for = [], None
            self.o.rec("decisions", "decision", summary=f"{c['version']} promoted by the live loop: {why}"[:600])
        else:
            self.o.rec("decisions", "decision", summary=f"{c['version']} taken out by the live loop: {why}"[:600])
            if c.get("child"):  # a re-run's engine: its traffic is known now, so it starts no second re-run
                self.keep_current(f"canary {c['version']} rolled back: {why}")
        self.o.log(f"canary {c['version']}: {out['result']}: {why}")

    def profile_of(self, child: str | None) -> dict | None:
        """The profile a child run was optimized for, with its samples."""
        if not child:
            return None
        prop = next((r.get("proposal") for r in reversed(self.o.read("live")) if r.get("kind") == "rerun_done"
                     and r.get("child_run") == child), None)
        p = self.watch.proposed_profile
        return p if p and prop and p.get("id") == f"{prop}-profile" else None

    def _stop_app(self, version: str) -> None:
        stopped = None if self.o.dry else release.modal_stop(release.app_for(version))
        self.o.rec(release.STREAM, "release_stopped", version=version, stopped=stopped,
                   summary=f"{version}'s app is stopped; its artifact stays, so a rollback to it redeploys it")


# ---- the process ----------------------------------------------------------------------------------------------------
def reference_from(res: dict, arrival: str = "concurrency") -> tuple[dict, dict]:
    """(reference profile, envelope) of an engine from the job that measured it: the traffic it was measured on.
    `arrival`: how that replay was driven (spec.workload.arrival). At a concurrency, the harness starts a session when
    one ends, so the gaps between its starts describe the engine's speed, not any traffic: they are never compared."""
    from arc.live import measure as M
    rows, timing, skipped = P.from_aiperf(M.export_lines(res))
    if not rows:
        raise SystemExit("the engine's measurement has no per-request export: nothing to compare live traffic with")
    env = {"max_prompt": max(r["input_length"] for r in rows), "conc": [p["conc"] for p in res.get("points") or []]}
    prof = P.build(rows, source="upload", records=timing, rejected={"skipped": skipped} if skipped else {}, envelope=env)
    prof["id"] = "reference"
    if arrival == "concurrency":
        prof["arrival"]["kind"] = "closed"
    return prof, env


def main(argv: list[str] | None = None) -> int:
    from arc.anchor import Tampered
    from arc.orchestrator import Halt
    from arc.release import _as_orchestrator
    ap = argparse.ArgumentParser(prog="python -m arc.live.loop", description=__doc__.split("\n\n")[0])
    if (sys.argv[1:] if argv is None else argv)[:1] == ["canary"]:
        ap.add_argument("cmd")
        ap.add_argument("run")
        ap.add_argument("--settings", required=True, help="JSON, over the current release's settings")
        ap.add_argument("--why", required=True)
        ap.add_argument("--by", default="operator")
        a = ap.parse_args(argv)
        ledger.append(a.run, "control", {"kind": "canary_requested", "settings": json.loads(a.settings), "why": a.why,
                                         "by": a.by, "summary": f"canary asked for by {a.by}: {a.why}"[:400]})
        return 0
    ap.add_argument("run")
    ap.add_argument("--for", dest="seconds", type=float, default=0.0, help="stop watching after this long (the engine stays)")
    ap.add_argument("--every", type=float, default=10.0)
    ap.add_argument("--rotate", type=float, default=60.0, help="the serving engine's record file age (ARC_TELEMETRY_ROTATE_S)")
    ap.add_argument("--reference", type=Path, help="the engine job's result.json (default: the run's jobs/base)")
    a = ap.parse_args(argv)
    remote_end.interrupt_on_sigterm()
    o, lock = _as_orchestrator(a.run)
    if o is None:
        print("another process holds this run", file=sys.stderr)
        return 2
    if not o.spec.live.enabled:
        print("live optimization is off for this run (spec.live.enabled)", file=sys.stderr)
        return 2
    d = ledger.ROOT / "runs" / a.run
    ref, env = reference_from(json.loads((a.reference or d / "jobs" / "base" / "result.json").read_text()),
                              o.spec.workload.arrival)
    folder = Path(o.spec.live.source or d / "live" / "telemetry")
    st = release.state(o.read)
    line = (st["built"].get(st["current"] or "") or {}).get("line") or a.run
    live = Live(o, pull.for_line(line, folder), folder=folder, reference=ref, envelope=env, rotate_s=a.rotate)
    if not any(r.get("profile", {}).get("id") == "reference" for r in o.read("live") if r.get("kind") == "profile"):
        o.rec("live", "profile", profile=ref)
    if st["current"]:
        live.restore_routes()
        frontdoor.ensure(a.run)
    live.say("loop", f"watching {line} in windows of {live.s.window_s:g} s (alpha {live.s.alpha_window:.4f} a window)")
    t_end, stumbles = (time.time() + a.seconds if a.seconds else None), 0
    try:
        while t_end is None or time.time() < t_end:
            if o.stop_requested():
                live.say("loop", "stopped by the owner; the engine keeps serving")
                break
            try:
                live.tick()
                o.anchor.commit()
                stumbles = 0
            except Halt as h:
                if h.kind == "stopped":
                    live.say("loop", "stopped by the owner; the engine keeps serving")
                    break
                raise  # a tampered ledger: nothing may be written after it
            except Tampered:
                raise
            except Exception as e:  # noqa: BLE001 - one bad turn (Modal, the network) must not end the watch; said each time
                stumbles += 1
                o.log(f"a turn failed ({stumbles} in a row): {type(e).__name__}: {e}"[:300])
                if stumbles >= 10:
                    raise
                o.rec("live", "state", about="turn", summary=f"a turn failed ({stumbles} in a row): "
                                                             f"{type(e).__name__}: {e}"[:600])
            time.sleep(a.every)
    except KeyboardInterrupt:
        live.say("loop", "the watching process was stopped; the engine keeps serving")
    finally:
        live.save()
        o.anchor.commit()
        lock.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
