"""Synthetic traffic for a live-loop drill: two patterns, as trace rows (for a replay) and as a live client.

    python -m infra.live.traffic rows --pattern chat --requests 400 > trace.jsonl
    python -m infra.live.traffic send --url http://127.0.0.1:18600 --token-file F --model M --log F \\
        --phase chat:8:900 --phase agent:16:5400        (pattern:users:seconds, in order)

chat    one question per session, a prompt nobody sent before (a few hundred tokens), a short answer.
agent   several turns per session. Every session starts with the same long system prompt, and each turn resends the
        whole conversation, so most of each prompt repeats an earlier one.

The text is random common words, so nothing private is ever sent. `send` is a closed loop: each user waits for the
answer, thinks, and sends the next request. Every request is one line in --log, with its phase, status and time.
"""
from __future__ import annotations

import argparse
import http.client
import json
import random
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlsplit

WORDS = ("the of and to in is you that it he was for on are as with his they at be this have from or one had by word "
         "but not what all were we when your can said there use an each which she do how their if will up other about "
         "out many then them these so some her would make like him into time has look two more write go see number no "
         "way could people my than first water been call who oil its now find long down day did get come made may part "
         "over new sound take only little work know place year live me back give most very after thing our just name "
         "good sentence man think say great where help through much before line right too mean old any same tell boy "
         "follow came want show also around form three small set put end does another well large must big even such "
         "because turn here why ask went men read need land different home us move try kind hand picture again change "
         "off play spell air away animal house point page letter mother answer found study still learn should").split()
BLOCK = 512  # tokens per hash id (arc/trace_schema.py)


@dataclass(frozen=True)
class Pattern:
    system_words: int  # shared by every session
    first_words: tuple[int, int]
    turn_words: tuple[int, int]
    turns: tuple[int, int]
    output: tuple[int, int]
    think_s: float


PATTERNS = {"chat": Pattern(0, (250, 800), (0, 0), (1, 1), (100, 200), 0.05),
            "agent": Pattern(2400, (300, 1200), (200, 700), (3, 7), (60, 140), 0.3)}


def words(rng: random.Random, n: int) -> str:
    return " ".join(rng.choice(WORDS) for _ in range(n))


def rows(pattern: str, n: int, seed: int = 1) -> list[dict]:
    """`n` mooncake trace rows of a pattern (one token per word is close enough: the drift test reads the engine's own
    counts, and this trace only stands for the traffic an engine was first measured on)."""
    p, rng, out, ids, sess = PATTERNS[pattern], random.Random(seed), [], 10_000, 0
    shared = list(range(p.system_words // BLOCK))
    while len(out) < n:
        sess += 1
        prev: list[int] = list(shared)
        length = p.system_words + rng.randint(*p.first_words)
        for t in range(rng.randint(*p.turns)):
            if t:
                length += rng.randint(*p.turn_words) + 100
            need = -(-length // BLOCK)
            while len(prev) < need:
                ids += 1
                prev = [*prev, ids]
            row = {"session_id": f"s{sess}", "input_length": length, "output_length": rng.randint(*p.output),
                   "hash_ids": list(prev)}
            row.update({"delay": round(1000 * p.think_s)} if t else {"timestamp": 50 * sess})
            out.append(row)
            prev = prev[:length // BLOCK]  # the last, partial block is not a whole block of the next turn
    return out[:n]


class Client:
    def __init__(self, url: str, token: str | None, model: str, log: Path, seed: int):
        u = urlsplit(url)
        self.host, self.port, self.https = u.hostname, u.port, u.scheme == "https"
        self.token, self.model, self.seed = token, model, seed
        self.lock = threading.Lock()
        log.parent.mkdir(parents=True, exist_ok=True)
        self.log = open(log, "a", buffering=1)
        self.system = words(random.Random(99), PATTERNS["agent"].system_words)
        self.sent = 0

    def one(self, sid: str, messages: list, max_tokens: int, phase: str) -> str | None:
        body = json.dumps({"model": self.model, "messages": messages, "max_tokens": max_tokens, "temperature": 0.7})
        headers = {"Content-Type": "application/json", "X-Session-Id": sid}
        if self.token:
            headers["Authorization"] = f"Bearer {self.token}"
        t0, status, text, up, tokens = time.time(), None, None, None, None
        try:
            cls = http.client.HTTPSConnection if self.https else http.client.HTTPConnection
            c = cls(self.host, self.port, timeout=300)
            c.request("POST", "/v1/chat/completions", body, headers)
            r = c.getresponse()
            status, up, raw = r.status, r.getheader("X-Arc-Upstream"), r.read()
            c.close()
            if status == 200:
                d = json.loads(raw)
                text = d["choices"][0]["message"].get("content") or ""
                tokens = (d.get("usage") or {}).get("completion_tokens")
        except (OSError, ValueError, KeyError, http.client.HTTPException) as e:
            status = f"{type(e).__name__}"
        with self.lock:
            self.sent += 1
            self.log.write(json.dumps({"t": round(t0, 3), "phase": phase, "status": status, "upstream": up,
                                       "s": round(time.time() - t0, 3), "tokens": tokens}) + "\n")
        return text

    def user(self, phase: str, i: int, end: float) -> None:
        p, rng, n = PATTERNS[phase], random.Random(f"{self.seed}-{phase}-{i}-{time.time()}"), 0
        while time.time() < end:
            n += 1
            sid = f"{phase}-{self.seed}-{i}-{n}-{rng.random()}"
            msgs = [{"role": "system", "content": self.system}] if p.system_words else []
            ask = words(rng, rng.randint(*p.first_words))
            for t in range(rng.randint(*p.turns)):
                msgs.append({"role": "user", "content": ask + " Tell a long story with these words."})
                text = self.one(sid, msgs, rng.randint(*p.output), phase)
                if text is None:
                    time.sleep(2)
                    break
                msgs.append({"role": "assistant", "content": text or words(rng, 20)})
                ask = words(rng, rng.randint(*(p.turn_words if p.turn_words[1] else (1, 2))))
                time.sleep(rng.expovariate(1 / p.think_s))
                if time.time() >= end:
                    break

    def phase(self, name: str, users: int, seconds: float) -> None:
        end = time.time() + seconds
        print(f"[traffic {time.strftime('%H:%M:%S')}] {name}: {users} users for {seconds:.0f} s", flush=True)
        ts = [threading.Thread(target=self.user, args=(name, i, end), daemon=True) for i in range(users)]
        for t in ts:
            t.start()
            time.sleep(0.05)
        for t in ts:
            t.join()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("rows")
    r.add_argument("--pattern", choices=sorted(PATTERNS), required=True)
    r.add_argument("--requests", type=int, default=400)
    r.add_argument("--seed", type=int, default=1)
    s = sub.add_parser("send")
    s.add_argument("--url", required=True)
    s.add_argument("--token-file")
    s.add_argument("--model", required=True)
    s.add_argument("--log", required=True, type=Path)
    s.add_argument("--phase", action="append", required=True, help="pattern:users:seconds")
    s.add_argument("--seed", type=int, default=1)
    a = ap.parse_args(argv)
    if a.cmd == "rows":
        for row in rows(a.pattern, a.requests, a.seed):
            print(json.dumps(row))
        return 0
    token = Path(a.token_file).read_text().split()[0] if a.token_file else None
    c = Client(a.url, token, a.model, a.log, a.seed)
    for ph in a.phase:
        name, users, secs = ph.split(":")
        c.phase(name, int(users), float(secs))
    print(f"[traffic {time.strftime('%H:%M:%S')}] done: {c.sent} requests", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
