"""Does the real load tool send a captured trace's prompts as they were recorded? CPU only, no engine.

    python -m infra.live.replay_check TRACE.jsonl [--tokenizer REPO] [--revision R] [--seconds 60]

Runs the engine image's own aiperf, through infra/launcher/loadgen.py, against a small fake server that answers with
random words, and compares every replayed prompt with the recorded one (infra/launcher/replay.py): once as the harness
now sends it, and once the old way, which must fail.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import modal

os.environ.setdefault("ARC_JOB_APP", "arc-live-replay-check")
from infra.launcher import resin_app as R  # noqa: E402

app = modal.App("arc-live-replay-check")
SERVER = r'''
import json, http.server, random
W = "the of and to in is you that it he was for on are as with his they at be this have from or one had by word".split()
class H(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    def log_message(self, *a): pass
    def do_GET(self):
        b = b'{"status":"ok"}' if self.path == "/health" else b'{"object":"list","data":[{"id":"thinkingmachines/Inkling-2-Mini"}]}'
        self.send_response(200); self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)
    def do_POST(self):
        d = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        n = int(d.get("max_tokens") or d.get("max_completion_tokens") or 20)
        self.send_response(200); self.send_header("Content-Type", "text/event-stream"); self.send_header("Transfer-Encoding", "chunked"); self.end_headers()
        def put(x):
            b = ("data: " + x + "\n\n").encode(); self.wfile.write(f"{len(b):x}\r\n".encode() + b + b"\r\n")
        for i in range(n):
            put(json.dumps({"id": "x", "object": "chat.completion.chunk", "choices": [{"index": 0, "delta": {"content": " " + random.choice(W)}, "finish_reason": None}]}))
        put(json.dumps({"id": "x", "object": "chat.completion.chunk", "choices": [{"index": 0, "delta": {}, "finish_reason": "length"}]}))
        put("[DONE]"); self.wfile.write(b"0\r\n\r\n"); self.wfile.flush()
class S(http.server.ThreadingHTTPServer): daemon_threads = True; request_queue_size = 256
S(("127.0.0.1", 18100), H).serve_forever()
'''
@app.function(image=R.image, cpu=8, memory=16384, timeout=900, volumes={R.HF_MOUNT: R.hf_volume.read_only()})
def go(trace_text: str, workload: dict, fix: bool, repo: str, rev: str, seconds: int) -> dict:
    import subprocess, time
    sys.path.insert(0, R.LIB)
    import loadgen
    open("/tmp/s.py", "w").write(SERVER)
    srv = subprocess.Popen([sys.executable, "/tmp/s.py"])
    time.sleep(2)
    open("/tmp/trace.jsonl", "w").write(trace_text)
    tok = R._snapshot(repo, rev)
    if not fix:
        loadgen.sent_trace = lambda f, w: f
    a = loadgen.argv(url="http://127.0.0.1:18100", model=repo, tokenizer=tok, conc=16, duration=seconds, mode="fast",
                     workload=workload, context=None, out_dir="/tmp/out/aiperf_artifacts", metrics_url=None, trace_file="/tmp/trace.jsonl")
    r = loadgen.run(a, "/tmp/out")
    out = {"rc": r["rc"], "replay": r["replay"], "tail": r["tail"][-600:] if r["rc"] else ""}
    if not fix:  # the old way, judged by the same check
        import replay, glob
        rows = [json.loads(x) for x in trace_text.splitlines()]
        sent, _ = replay.new_parts(rows, "whole")
        lines = [json.loads(x) for x in open(glob.glob("/tmp/out/aiperf_artifacts/**/profile_export.jsonl", recursive=True)[0])]
        out["replay"] = {"why": replay.check(lines, sent)[0], **replay.check(lines, sent)[1]}
    srv.kill()
    return out
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("trace")
    ap.add_argument("--tokenizer", default="thinkingmachines/Inkling-2-Mini")
    ap.add_argument("--revision", default="ed40e7da625f594fc9c4990f5f66be24873c22d7")
    ap.add_argument("--seconds", type=int, default=60)
    a = ap.parse_args()
    text = open(a.trace).read()
    w = {"kind": "trace", "conc": [16], "turns": "whole", "arrival": "concurrency"}
    with app.run():
        new = go.remote(text, w, True, a.tokenizer, a.revision, a.seconds)
        old = go.remote(text, w, False, a.tokenizer, a.revision, a.seconds)
    print("AS SENT NOW", json.dumps(new)[:1500])
    print("THE OLD WAY", json.dumps(old)[:1500])
    ok = new["rc"] == 0 and (new["replay"] or {}).get("why") is None and new["replay"]["requests"] > 0
    return 0 if ok and (old["replay"] or {}).get("why") else 1


if __name__ == "__main__":
    sys.exit(main())
