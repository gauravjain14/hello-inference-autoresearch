"""What a live run's `watch` phase does with each window of live traffic (docs/live_loop.md).

    records -> arc.live.records.clean -> lane L1's to_trace -> arc.live.profile.build -> arc.live.drift.Detector
    -> on a drift alert: the window rule (section 3) -> the trace written -> arc.live.proposal.rerun_item

`Watch` holds no process, ledger or clock of its own: the phase feeds it windows and writes the records it returns
(stream `live` for windows and profiles, `alerts` for alerts, and the proposal through Steering.propose). The
converter is passed in, so the same code runs on L1's arc/telemetry_trace.py and on a test's stand-in.
"""
from __future__ import annotations

import statistics
from pathlib import Path
from typing import Callable

from arc.ledger import ROOT
from arc.live import drift, profile, proposal, records, sol_watch
from arc.spec import RunSpec

MIN_REPLAY_S = 900  # new traffic to collect before a re-run is proposed, unless the owner's live.min_replay_s says less


def timed(trace: list[dict], records: list[dict], t0: float) -> list[dict]:
    """The converter's rows with every session's first one timed by its arrival (ms from t0). A sub-agent's session can
    begin with a request that follows another session's, which a converter writes as a `delay`; in a session of its own
    that row has no earlier turn to wait for, and the trace check refuses it (arc/trace_schema.py)."""
    first: dict = {}
    for r in sorted(records, key=lambda r: r["arrived_at"]):
        first.setdefault(r["session_hash"], r["arrived_at"])
    out, seen = [], set()
    for row in trace:
        sid = row.get("session_id")
        if sid not in seen and row.get("timestamp") is None and sid in first:
            row = {**{k: v for k, v in row.items() if k != "delay"}, "timestamp": round((first[sid] - t0) * 1000, 3)}
        seen.add(sid)
        out.append(row)
    return out


class Watch:
    def __init__(self, reference: dict, settings: drift.Settings, *, convert: Callable[..., list[dict]],
                 out_dir: Path, parent_run: str, parent: RunSpec, live_run: str | None = None,
                 parent_commit: str | None = None, envelope: dict | None = None,
                 baseline: list[dict] | None = None, rerun_budget_usd: float | None = None,
                 state: dict | None = None, min_replay_s: float = MIN_REPLAY_S):
        """state: a previous Watch's snapshot() (the phase stores it), so a restart keeps its alerts, ids and the
        profiles it acknowledged. The windows held for the window rule are not kept: after a restart the stretch
        starts again from the next drifting window."""
        self.s = settings
        self.convert = lambda records, t0: timed(convert(records, t0), records, t0)
        self.out_dir = out_dir
        self.min_replay_s = min_replay_s
        self.parent_run, self.parent, self.live_run, self.parent_commit = parent_run, parent, live_run, parent_commit
        self.envelope = envelope
        self.baseline = baseline  # request records of the engine's first trusted windows after deploy
        self.rerun_budget_usd = rerun_budget_usd  # the live run's live.rerun_budget_usd
        st = state or {}
        self.detector = drift.Detector(reference, settings, envelope, state=st.get("detector"))
        self.windows: list[dict] = []  # {"profile", "records", "window"} since the current streak began
        self.n = st.get("n", 0)
        self.proposals = st.get("proposals", 0)
        self.proposed_for: str | None = st.get("proposed_for")  # the drift alert a proposal answers
        self.proposed_profile: dict | None = st.get("proposed_profile")
        self.sol_state = sol_watch.SoLWatchState.from_dict(st.get("sol_state"))

    def snapshot(self) -> dict:
        """What a restart needs (JSON)."""
        return {"detector": self.detector.state, "n": self.n, "proposals": self.proposals,
                "proposed_for": self.proposed_for, "proposed_profile": self.proposed_profile,
                "sol_state": self.sol_state.to_dict()}

    def ingest(self, lines: list | None, window: dict, *, engine_metrics: dict | None = None,
               step_profile: dict | None = None, ref_points: list[dict] | None = None,
               captured_graph_widths: list[int] | None = None) -> list[dict]:
        """One window of telemetry lines (None: the source could not be read). Returns the records to write."""
        if lines is None:
            self.windows = []  # a gap in the evidence: the stretch must be contiguous
            return self.detector.step(None)
        c = records.clean(lines)
        trace = self.convert(c.records, window["t0"]) if c.records else []
        self.n += 1
        prof = profile.build(trace, source="live", records=c.records, window=window, rejected=c.rejected,
                             excluded=c.excluded, envelope=self.envelope)
        prof["id"] = f"profile-{self.n}"
        lat = drift.latency(self.baseline, c.records, self.s) if self.baseline else None
        out = [{"kind": "profile", "profile": prof}]
        idle = c.other > 0 and not c.records and not c.rejected and not c.excluded  # files rotate, nothing served
        out += self.detector.step(prof, lat, idle=idle)
        st = self.detector.state
        v = next((e for e in out if e["kind"] == "window"), {})
        if ("drift" not in st["open"] and st["streak"] <= 1) or not (v.get("trusted") and v.get("enough")):
            self.windows = []  # a new streak, no streak, or a gap in the evidence: the stretch must be contiguous
        if v.get("trusted") and v.get("enough") and (st["streak"] >= 1 or "drift" in st["open"]):
            self.windows.append({"profile": prof, "records": c.records, "window": window})
            self.trim()
        alert = st["open"].get("drift")
        if alert and alert != self.proposed_for:
            out += self.propose(next((e for e in out if e.get("alert_id") == alert), {"alert_id": alert}))
        # Absolute hardware Speed-of-Light & structural monitoring (fires even on flat traffic!)
        if engine_metrics is not None or step_profile is not None:
            sig = sol_watch.extract_engine_signals(
                live_metrics=engine_metrics,
                step_profile=step_profile,
                ref_points=ref_points,
                workload_profile=prof,
                captured_graph_widths=captured_graph_widths,
            )
            ev = sol_watch.evaluate_sol_window(
                sig,
                model_id=self.parent.model,
                hw_name=self.parent.hardware.gpu,
                gpus=int(self.parent.hardware.count),
            )
            self.sol_state, sol_events = sol_watch.step_sol_watch(
                self.sol_state,
                ev,
                parent_run=self.parent_run,
                window_id=prof["id"],
                hysteresis_windows=max(1, int(self.s.hysteresis)),
                budget_usd=self.rerun_budget_usd,
            )
            out += sol_events
        return out

    def need(self, ws: list[dict]) -> tuple[float, int]:
        """What a replay of these windows needs: (seconds, requests). The requests are enough that the replay at the
        highest concurrency point never repeats a session: conc_max * replay_s / the mean request period (reply
        plus think time)."""
        replay_s = max(self.min_replay_s, self.parent.workload.duration)
        recs = [r for w in ws for r in w["records"]]
        n = sum(w["profile"]["requests"] for w in ws)
        think = sum(w["profile"]["shape"]["think_s"] * w["profile"]["requests"] for w in ws) / n if n else 0.0
        period = (statistics.fmean(r["e2e_s"] for r in recs) if recs else 0.0) + think
        conc_max = max([c for w in ws for c in (w["profile"].get("conc") or [])] or self.parent.workload.conc)
        return replay_s, (max(self.s.floor_n, round(conc_max * replay_s / period)) if period > 0 else self.s.floor_n)

    def trim(self) -> None:
        """Hold only what the window rule can use, however long an alert stays open: the newest windows that cover
        twice the replay (its stretch, and as much before it for the stability test to compare against)."""
        while len(self.windows) > 2:
            rest = self.windows[1:]
            replay_s, need = self.need(rest)
            span = rest[-1]["window"]["t1"] - rest[0]["window"]["t0"]
            if span < 2 * replay_s or sum(len(w["records"]) for w in rest) < 2 * need:
                return
            self.windows = rest

    def stable_stretch(self) -> list[dict]:
        """The latest stretch of drifting windows in which no window differs from the stretch pooled (the window
        rule's stability test): an unstable window restarts the stretch after it."""
        ws = list(self.windows)
        while len(ws) > 1:
            pooled = self.pooled(ws)
            bad = [i for i, w in enumerate(ws) if drift.compare(pooled, w["profile"], self.s)["drifted"]]
            if not bad:
                break
            ws = ws[bad[-1] + 1:] if bad[-1] + 1 < len(ws) else ws[-1:]
        return ws

    def pooled(self, ws: list[dict]) -> dict:
        recs = [r for w in ws for r in w["records"]]
        win = {"t0": ws[0]["window"]["t0"], "t1": ws[-1]["window"]["t1"]}
        return profile.build(self.convert(recs, win["t0"]) if recs else [], source="live", records=recs, window=win,
                             envelope=self.envelope)

    def select(self) -> dict:
        """The window rule (docs/live_loop.md, section 3): stable, trusted, and long enough to replay at the
        highest concurrency point without repeating a session."""
        ws = self.stable_stretch()
        if not ws:
            return {"ok": False, "why": "no drifting windows yet"}
        pooled = self.pooled(ws)
        recs = [r for w in ws for r in w["records"]]
        span = ws[-1]["window"]["t1"] - ws[0]["window"]["t0"]
        replay_s, need = self.need(ws)
        why = (f"collecting: {span:,.0f} of {replay_s:,} s" if span < replay_s else
               f"collecting: {len(recs):,} of {need:,} requests" if len(recs) < need else None)
        return {"ok": why is None, "why": why, "windows": [w["profile"]["id"] for w in ws], "requests": len(recs),
                "need": need, "span_s": span, "replay_s": replay_s, "profile": pooled, "records": recs,
                "t0": ws[0]["window"]["t0"]}

    def propose(self, alert: dict) -> list[dict]:
        sel = self.select()
        if not sel["ok"]:
            return [{"kind": "proposal_waiting", "alert": alert.get("alert_id"), "why": sel["why"],
                     "windows": sel.get("windows")}]
        trace = self.convert(sel["records"], sel["t0"])
        self.proposals += 1
        pid = f"rerun-{self.proposals}"
        path, sha = proposal.write_trace(self.out_dir, pid, trace)
        if ROOT.resolve() in path.resolve().parents:  # stored as the launcher stores traces: relative to ARC_HOME
            path = path.resolve().relative_to(ROOT.resolve())
        prof = {**sel["profile"], "id": f"{pid}-profile", "windows": sel["windows"]}
        item = proposal.rerun_item(self.proposals, parent_run=self.parent_run, parent=self.parent, profile=prof,
                                   reference=self.detector.reference, alert=alert, trace_file=str(path),
                                   live_run=self.live_run, parent_commit=self.parent_commit,
                                   budget_usd=self.rerun_budget_usd, budget_source="live_setting")
        item["content"]["trace_sha256"] = sha
        self.proposed_for, self.proposed_profile = alert.get("alert_id"), prof
        return [{"kind": "proposal", "item": item}]

    def veto(self, item: dict) -> list[dict]:
        """The owner vetoed a re-run: its traffic is acknowledged, so it never raises the alarm again."""
        seen = self.proposed_profile  # the content carries the profile without its samples
        if self.windows:  # the traffic as it is now, which may have grown since the proposal
            seen = {**self.pooled(self.stable_stretch()), "id": item["content"]["profile"].get("id")}
        if seen is None:  # nothing this Watch proposed: there is no traffic to acknowledge
            return []
        out = self.detector.acknowledge(seen)
        self.windows, self.proposed_for = [], None
        return out
