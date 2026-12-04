"""A closed-loop simulation of one engine replica serving an agentic trace, step by step (docs/inkling_sched.md).

    wl = sched_sim.workload(export_jsonl)                       # conversations and turns from an AgentX profile export
    out = sched_sim.run(table, wl, Policy("prefill_first"), Kv(pool_tokens=2_025_540), users=16, acceptance=2.0)

What it is for: before any GPU, the app predicts how a scheduling policy and a KV setting move TTFT, ITL and
interactivity at a load, from stage v1's step table (arc/sched_v1.py), and checks itself first against a measured load
of the engine as it is (it must reproduce that before its predictions count).

The model, all of it:
  users        `users` lanes, each replaying conversations in the trace's order; a turn is sent when the last one ended
               plus the trace's own gap (the harness replays them), so the load is closed-loop as AgentX's is
  prefix cache each conversation keeps its prompt's KV on the GPU (`resident`); a new turn reuses min(resident, its
               prompt); the rest is read again. A turn that cannot fit evicts the least recently used idle
               conversations' tails; evicted tokens go to the host tier when there is one (reloaded at `host_gbs`,
               a delay before the read, no GPU step time), else they are gone and are read again later
  steps        policy "prefill_first" (Resin's default: any prompt waiting runs before any reply), "turns" (k reply steps
               between prompt steps, prompt steps capped at `budget` tokens while replies wait), "mixed" (every step
               carries every reply plus up to `budget` prompt tokens; "fused" saves `fused_saving_ms` of weight streaming)
  costs        sched_v1.decode_ms / prefill_ms; a reply gains `acceptance` tokens per step it is in
  measured     like AgentX: the first `warmup_per_lane` requests of each lane are warm-up; then `duration_s` of requests
               (those sent inside the window and finished); ITL = (end - first token) / (output - 1) per request,
               interactivity = 1 / ITL, InferenceX's definitions (arc/agentx_metrics.py)
  stalls       every second a waiting reply spends behind prompt reading is charged to the prompt tokens that took it,
               by kind: "reread" (tokens this conversation had cached and lost), "first" (a conversation's first turn),
               "new" (the rest of a turn's prompt)
"""
from __future__ import annotations

import heapq
import json
from dataclasses import dataclass, field
from pathlib import Path

from arc import sched_v1

KINDS = ("reread", "first", "new")


@dataclass(frozen=True)
class Policy:
    kind: str = "prefill_first"  # prefill_first | turns | mixed
    chunk: int = 8192  # prompt tokens per step when no reply waits
    budget: int | None = None  # prompt tokens per step while replies wait (turns, mixed); None: chunk
    k: int = 1  # turns: reply steps between prompt steps
    mode: str = "split"  # mixed: "split" (decode and prompt parts one after the other) or "fused" (shared weight stream)
    fused_saving_ms: float = 0.0
    short_first: bool = False  # prompts with the fewest tokens left first (RESIN_STACK_SHORT_FIRST)

    def label(self) -> str:
        if self.kind == "prefill_first":
            return f"prefill_first chunk {self.chunk}"
        b = self.budget or self.chunk
        return f"turns k={self.k} budget {b}" if self.kind == "turns" else f"mixed {self.mode} budget {b}"


@dataclass(frozen=True)
class Kv:
    pool_tokens: float = float("inf")
    host_tokens: float = 0.0  # host tier size (0: none)
    host_gbs: float = 50.0  # host to GPU, GB/s
    bytes_per_token: float = 53_000.0
    shared_prefix: int = 0  # tokens every conversation's first turn shares with any resident conversation
    # which idle conversation loses its KV first: "lru" (least recently used: vLLM's free-block queue, Resin's
    # LruCache of snapshots), "mru" (most recently used: the best guess for a cyclic load), or "oracle" (the one whose
    # next turn is farthest away, or that has none: Belady's rule, the bound no real policy beats)
    order: str = "lru"
    # how much of it: "tail" (blocks from the end, the prefix's head stays usable: vLLM's prefix blocks) or "whole"
    # (the conversation's snapshot as one entry: Resin's prefix cache, resources/prefix.rs evict_lru)
    unit: str = "tail"
    # reply tokens a request reserves when admitted, as a share of its output (Resin and SGLang reserve a decaying share
    # of max_tokens, vLLM none); a reply that outgrows the pool evicts idle conversations as it goes
    reserve_output: float = 0.0
    # when the requests in flight alone outgrow the pool: retract the newest one still reading (its prompt is read
    # again), as engines preempt; False counts the excess as overflow instead (an optimistic bound)
    retract: bool = False
    # admission: "now" (every sent request starts at once: an optimistic bound), or "fit" (a request starts only when
    # its whole prompt fits the pool after evicting idle conversations, oldest first; the oldest one waiting starts
    # anyway when nothing else runs). Resin's release at 16 users ran 11.4 requests on average with 8.2 queued and the
    # pool 96% occupied (server gauges): "fit" is what it does
    admit: str = "now"


def workload(export: str | Path) -> list[list[dict]]:
    """Conversations (in the order they first appear) of turns {isl, osl, gap_s} from an aiperf profile export."""
    convs: dict[str, list[dict]] = {}
    for line in Path(export).read_text().splitlines():
        r = json.loads(line)
        m, x = r["metadata"], r.get("metrics") or {}
        if m.get("was_cancelled"):
            continue
        isl = (x.get("input_sequence_length") or {}).get("value")
        osl = (x.get("output_sequence_length") or {}).get("value")
        if not isl or osl is None:
            continue
        convs.setdefault(m["conversation_id"], []).append(
            {"isl": int(isl), "osl": max(1, int(osl)), "start": m["request_start_ns"], "end": m["request_end_ns"]})
    out = []
    for turns in sorted(convs.values(), key=lambda ts: min(t["start"] for t in ts)):
        turns.sort(key=lambda t: t["start"])
        prev_end = None
        conv = []
        for t in turns:
            gap = 0.0 if prev_end is None else max(0.0, (t["start"] - prev_end) / 1e9)
            conv.append({"isl": t["isl"], "osl": t["osl"], "gap_s": gap})
            prev_end = t["end"]
        out.append(conv)
    return out


@dataclass
class _Conv:
    cid: int
    resident: float = 0.0  # prompt tokens whose KV is on the GPU
    host: float = 0.0  # tokens after `resident` held by the host tier
    seen: float = 0.0  # tokens this conversation has had cached at some point (a read below this is a re-read)
    last_used: float = 0.0
    active: bool = False


@dataclass
class _Req:
    lane: int
    conv: _Conv
    isl: int
    osl: int
    sent: float
    warmup: bool
    todo: list = field(default_factory=list)  # [[tokens, depth, kind]] still to read
    ready: float = 0.0
    first_token: float | None = None
    left: float = 0.0  # reply tokens still to produce
    end: float | None = None
    cached: float = 0.0
    reloaded: float = 0.0
    stall: dict = field(default_factory=lambda: dict.fromkeys(KINDS, 0.0))


class Sim:
    def __init__(self, table: dict, wl: list[list[dict]], policy: Policy, kv: Kv, users: int, acceptance: float,
                 warmup_per_lane: int = 10, duration_s: float = 3600.0, warmup_cap_s: float = 1800.0):
        self.t, self.table, self.p, self.kv, self.users, self.acc = 0.0, table, policy, kv, users, acceptance
        self.wl, self.next_conv = wl, 0
        self.warmup_per_lane, self.duration, self.warmup_cap = warmup_per_lane, duration_s, warmup_cap_s
        self.window: tuple[float, float] | None = None
        self.lanes = [{"conv": None, "turn": 0, "sent": 0} for _ in range(users)]
        self.convs: list[_Conv] = []
        self.arrivals: list[tuple[float, int]] = []  # (time, lane)
        self.waiting: list[_Req] = []  # sent, not admitted (no room in the pool)
        self.reading: list[_Req] = []
        self.replying: list[_Req] = []
        self.done: list[_Req] = []
        self.used = 0.0  # pool tokens held
        self.host_used = 0.0
        self.counts = {"evicted_tokens": 0.0, "dropped_tokens": 0.0, "overflow_tokens": 0.0, "steps": 0}
        self.turn_since_prefill = 0
        for lane in range(users):
            self._schedule_next(lane, 0.0)

    # ---- the load ------------------------------------------------------------------------------------------------
    def _schedule_next(self, lane: int, at: float) -> None:
        L = self.lanes[lane]
        if L["conv"] is None or L["turn"] >= len(self.wl[L["conv"]]):
            if self.next_conv >= len(self.wl):
                self.next_conv = 0  # the trace wraps, as a long load replays it
            L["conv"], L["turn"] = self.next_conv, 0
            self.next_conv += 1
            self.convs.append(_Conv(cid=len(self.convs)))
            L["state"] = self.convs[-1]
        gap = self.wl[L["conv"]][L["turn"]]["gap_s"]
        heapq.heappush(self.arrivals, (at + gap, lane))

    def _send(self, lane: int) -> None:
        L = self.lanes[lane]
        turn = self.wl[L["conv"]][L["turn"]]
        L["turn"] += 1
        L["sent"] += 1
        conv = L["state"]
        r = _Req(lane, conv, turn["isl"], turn["osl"], self.t, warmup=L["sent"] <= self.warmup_per_lane)
        self.waiting.append(r)

    def _admit(self) -> None:
        """Sent requests start at once (the engine has more running slots than the load has users): the prefix still
        cached is matched and kept, a host-tier part is reloaded, and the rest is read chunk by chunk, taking pool
        tokens only as it is read (an engine allocates pages per chunk), evicting idle conversations then."""
        still = []
        for r in self.waiting:
            c, kv = r.conv, self.kv
            if kv.admit == "fit" and (still or not self._fits(r)):
                still.append(r)  # first come, first served: none passes the oldest waiting one
                continue
            cached = min(c.resident, r.isl)
            reload = max(0.0, min(c.resident + c.host, r.isl) - cached)
            if c.resident == 0 and kv.shared_prefix and any(o.resident >= kv.shared_prefix for o in self.convs if o is not c):
                cached = max(cached, min(kv.shared_prefix, r.isl))
                reload = max(0.0, reload - cached)
            start = cached + reload
            reread = max(0.0, min(c.seen, r.isl) - start)  # tokens this conversation had cached once and lost
            fresh = r.isl - start - reread
            kind = "first" if c.seen == 0 and c.resident == 0 else "new"
            self.used += cached - c.resident  # past a shorter prompt, the old tail is freed
            self.host_used -= c.host  # reloaded, or past the prompt and no longer a prefix of it
            c.resident, c.host, c.active = cached, 0.0, True
            self._grow(c, reload + kv.reserve_output * r.osl)
            r.cached, r.reloaded = cached, reload
            r.todo = [[x, d, k] for x, d, k in ((reread, start, "reread"), (fresh, start + reread, kind)) if x > 0]
            if not r.todo:  # a prompt found whole in the cache still runs one step for its last token
                r.todo = [[1.0, r.isl - 1, "new"]]
            r.ready = self.t + reload * kv.bytes_per_token / (kv.host_gbs * 1e9)
            self.reading.append(r)
        self.waiting = still

    def _fits(self, r: _Req) -> bool:
        """Whether request `r`'s prompt fits the pool now, evicting idle conversations for it (then it does)."""
        if not self.reading and not self.replying:
            return True  # nothing else runs: it starts, whatever it needs
        need = r.isl - min(r.conv.resident, r.isl)
        return self._make_room(need, keep=r.conv)

    def _grow(self, c: _Conv, tokens: float) -> None:
        """`tokens` more of conversation `c` in the pool, evicting idle conversations to fit; what can't fit is counted
        (an engine would retract a running request there)."""
        if tokens <= 0:
            return
        c.resident += tokens
        self.used += tokens
        if self.used <= self.kv.pool_tokens or self._make_room(0.0, keep=c) or not self.kv.retract:
            if self.used > self.kv.pool_tokens:
                self.counts["overflow_tokens"] += min(tokens, self.used - self.kv.pool_tokens)
            return
        # no idle conversation is left to evict: retract the newest request still reading (its KV is freed and its
        # prompt is read again from the start, as Resin's and vLLM's schedulers preempt), until the pool fits
        for v in sorted((q for q in self.reading if q.conv is not c and q.conv.resident > 0), key=lambda q: -q.sent):
            self.used -= v.conv.resident
            self.counts["retracted_tokens"] = self.counts.get("retracted_tokens", 0.0) + v.conv.resident
            v.conv.resident = 0.0
            v.todo = [[float(v.isl), 0.0, "reread"]]
            v.cached = 0.0
            if self.used <= self.kv.pool_tokens:
                return
        self.counts["overflow_tokens"] += min(tokens, self.used - self.kv.pool_tokens)

    def _make_room(self, need: float, keep: _Conv) -> bool:
        """Free `need` pool tokens by cutting the tails of the least recently used idle conversations; the cut tokens go
        to the host tier when it has room (its own oldest are dropped first), else they are gone."""
        free = self.kv.pool_tokens - self.used
        if free >= need:
            return True
        idle = [c for c in self.convs if not c.active and c.resident > 0 and c is not keep]
        if self.kv.order == "oracle":
            nxt = {id(L.get("state")): t for t, lane in self.arrivals for L in (self.lanes[lane],)}
            idle.sort(key=lambda c: -nxt.get(id(c), float("inf")))
        else:
            idle.sort(key=lambda c: c.last_used, reverse=self.kv.order == "mru")
        for c in idle:
            take = c.resident if self.kv.unit == "whole" else min(c.resident, need - free)
            c.resident -= take
            self.used -= take
            free += take
            self.counts["evicted_tokens"] += take
            kept = self._to_host(take, c)
            # the host keeps the cut tokens right after what stays resident; what it can't keep, and anything of this
            # conversation it held beyond them, is no longer a contiguous prefix
            self.host_used -= c.host if kept < take else 0.0
            c.host = kept if kept < take else kept + c.host
            self.counts["dropped_tokens"] += take - kept
            if free >= need:
                return True
        return free >= need

    def _to_host(self, take: float, owner: _Conv) -> float:
        """How many of `take` evicted tokens the host tier keeps (dropping its own least recently used first)."""
        if self.kv.host_tokens <= 0:
            return 0.0
        room = self.kv.host_tokens - self.host_used
        for o in sorted((o for o in self.convs if o.host > 0 and o is not owner), key=lambda o: o.last_used):
            if room >= take:
                break
            drop = min(o.host, take - room)
            o.host -= drop
            self.host_used -= drop
            room += drop
            self.counts["dropped_tokens"] += drop
        kept = min(take, max(0.0, room))
        self.host_used += kept
        return kept

    # ---- the engine ----------------------------------------------------------------------------------------------
    def _ready_reads(self) -> list[_Req]:
        rs = [r for r in self.reading if r.ready <= self.t]
        if self.p.short_first:
            rs.sort(key=lambda r: sum(x[0] for x in r.todo))
        return rs

    def _take(self, reads: list[_Req], budget: float) -> list[tuple[_Req, float, float, str]]:
        """Up to `budget` prompt tokens from the ready reads, in order: (request, tokens, depth, kind) per piece."""
        out = []
        for r in reads:
            while budget > 0 and r.todo:
                x, d, k = r.todo[0]
                n = min(x, budget)
                out.append((r, n, d, k))
                budget -= n
                if n >= x:
                    r.todo.pop(0)
                else:
                    r.todo[0] = [x - n, d + n, k]
            if budget <= 0:
                break
        return out

    def _prefill_cost(self, pieces) -> float:
        if not pieces:
            return 0.0
        p = self.table["prefill"]
        return p["f0_ms"] + sum(n * (p["k0_ms_per_token"] + p["k1_ms_per_token_depth"] * (d + n / 2)) for _, n, d, _ in pieces)

    def step(self) -> bool:
        """One engine step (or a wait for the next arrival). False when nothing is left to do or wait for."""
        self._admit()
        reads, replies = self._ready_reads(), list(self.replying)
        p = self.p
        do_prefill = bool(reads)
        if p.kind == "turns" and reads and replies and self.turn_since_prefill < p.k:
            do_prefill = False
        cap = (p.budget or p.chunk) if replies and p.kind in ("turns", "mixed") else p.chunk
        pieces = self._take(reads, cap) if do_prefill else []
        decode = bool(replies) and (not pieces or p.kind == "mixed")
        ctx = sum(r.isl + (r.osl - 1 - r.left) for r in replies)
        dec_ms = sched_v1.decode_ms(self.table, len(replies), ctx) if decode else 0.0
        pre_ms = self._prefill_cost(pieces)
        if pieces and decode and p.mode == "fused":
            pre_ms = max(0.0, pre_ms - p.fused_saving_ms)
        ms = dec_ms + pre_ms
        if ms == 0.0:  # idle until the next arrival or a reload ends
            nxt = [a for a, _ in self.arrivals[:1]] + [r.ready for r in self.reading if r.ready > self.t]
            if not nxt:  # requests that can't fit with nothing running: the pool is too small for them
                self.counts["stuck"] = len(self.waiting)
                return False
            self.t = max(self.t, min(nxt))
            self._arrive()
            return True
        self.counts["steps"] += 1
        self.t += ms / 1000.0
        # stalls: a reply waiting a whole prompt step, or the part of a mixed step beyond its own decode
        if pieces and replies:
            lost = pre_ms / 1000.0  # a whole prompt step, or a mixed step's prompt part
            total = sum(n for _, n, _, _ in pieces)
            for r in replies:
                for _, n, _, k in pieces:
                    r.stall[k] += lost * n / total
        self.turn_since_prefill = 0 if pieces else self.turn_since_prefill + (1 if decode else 0)
        for r, n, _, _ in pieces:
            self._grow(r.conv, n)
            r.conv.last_used = self.t
            if not r.todo and r in self.reading:
                self.reading.remove(r)
                r.first_token = self.t
                r.left = r.osl - 1
                if r.left <= 0:
                    self._finish(r)
                else:
                    self.replying.append(r)
        if decode:
            for r in replies:
                got = min(r.left, self.acc)
                r.left -= got
                self._grow(r.conv, got)
                r.conv.last_used = self.t
                if r.left <= 1e-9:
                    self.replying.remove(r)
                    self._finish(r)
        self._arrive()
        return True

    def _finish(self, r: _Req) -> None:
        r.end = self.t
        r.conv.active = False
        r.conv.seen = max(r.conv.seen, r.conv.resident)
        r.conv.last_used = self.t
        self.done.append(r)
        self._schedule_next(r.lane, self.t)
        # the window opens once every lane's warm-up requests are back (aiperf's warm-up phase ends on their returns),
        # or at the warm-up's cap
        warm_left = any(q.warmup for q in (*self.waiting, *self.reading, *self.replying))
        if self.window is None and ((all(L["sent"] >= self.warmup_per_lane for L in self.lanes) and not warm_left)
                                    or self.t >= self.warmup_cap):
            self.window = (self.t, self.t + self.duration)

    def _arrive(self) -> None:
        while self.arrivals and self.arrivals[0][0] <= self.t:
            _, lane = heapq.heappop(self.arrivals)
            if self.window and self.t > self.window[1]:
                continue  # the load is over: no new requests
            self._send(lane)

    def run(self, max_s: float = 4 * 3600) -> dict:
        while self.t < max_s and self.step():
            if self.window and self.t > self.window[1] and not self.reading and not self.replying and not self.waiting:
                break
        return self.metrics()

    # ---- what AgentX would report ----------------------------------------------------------------------------
    def metrics(self) -> dict:
        lo, hi = self.window or (0.0, self.t)
        m = [r for r in self.done if not r.warmup and lo <= r.sent <= hi]
        itl = sorted((r.end - r.first_token) / (r.osl - 1) for r in m if r.osl > 1 and r.end > r.first_token)
        ttft = sorted(r.first_token - r.sent for r in m)
        stall = {k: sum(r.stall[k] for r in m) for k in KINDS}
        total_stall = sum(stall.values())
        prompt = sum(r.isl for r in m)
        span = max(1e-9, min(hi, self.t) - lo)

        def pct(xs, q):
            if not xs:
                return None
            k = (len(xs) - 1) * q / 100
            i = int(k)
            return xs[i] + (xs[min(i + 1, len(xs) - 1)] - xs[i]) * (k - i)
        p50_itl, p90_itl = pct(itl, 50), pct(itl, 90)
        return {"requests": len(m), "p50_ttft_s": pct(ttft, 50), "p90_ttft_s": pct(ttft, 90),
                "p50_itl_ms": p50_itl and 1000 * p50_itl, "p90_itl_ms": p90_itl and 1000 * p90_itl,
                "p50_intvty": p50_itl and 1 / p50_itl, "p90_intvty": p90_itl and 1 / p90_itl,
                "tput_per_gpu": (prompt + sum(r.osl for r in m)) / span, "output_tput_per_gpu": sum(r.osl for r in m) / span,
                "cache_hit_rate": (sum(r.cached for r in m) / prompt) if prompt else None,
                "host_hit_rate": (sum(r.reloaded for r in m) / prompt) if prompt else None,
                "stall_s": {k: round(v, 1) for k, v in stall.items()},
                "stall_share": {k: round(v / total_stall, 3) for k, v in stall.items()} if total_stall else None,
                "window_s": [round(lo, 1), round(hi, 1)], **{k: round(v) for k, v in self.counts.items()}}


def run(table: dict, wl: list[list[dict]], policy: Policy, kv: Kv, users: int, acceptance: float, **kw) -> dict:
    return {"policy": policy.label(), "kv": kv.__dict__, "users": users, "acceptance": acceptance,
            **Sim(table, wl, policy, kv, users, acceptance, **kw).run()}
