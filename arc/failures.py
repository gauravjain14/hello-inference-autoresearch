"""What a failed job or a measured point's trouble was, for the two reliability rules (docs/launcher.md, "Reliability"):

  classify(res)     a job's error: "infra" (Modal or the network, outside the engine: the job may run again, at most
                    spec.reliability.infra_retries times); "engine", "timeout" and "unknown" are never retried.
  reliability(res)  the gate's reliability line: any engine failure during a measured point (the server exited or
                    stopped answering; infra/launcher/loadgen.py records them) fails it, with its class, time and
                    point. A restart saves the point's data, never the verdict; the re-run point is marked after_restart.

A fidelity or accuracy result is not an error: it is never classified, never retried.
"""
from __future__ import annotations

import re

# Modal's own errors (modal.exception) and the network's: the client lost the server, or Modal lost the container
INFRA_TYPES = ("ConnectionError", "InternalFailure", "InternalError", "ServiceError", "RemoteError",
               "ResourceExhaustedError", "MountUploadTimeoutError", "VolumeUploadTimeoutError", "OutputExpiredError",
               "ClientClosed", "StreamTerminatedError", "GRPCError", "ConnectionResetError", "BrokenPipeError")
INFRA_TEXT = (r"\bpreempt", r"worker was (lost|terminated)", r"container (was )?(lost|terminated)",
              r"wrote no result", r"AgentX corpus not loadable", r"temporary failure in name resolution",
              r"connection (reset|refused|aborted)")
# the engine's own failures: checked first, so an infra-looking wrapper around one is still the engine's
ENGINE_TEXT = (r"vllm exited", r"worker ended in state", r"did not serve", r"engine exited", r"engine core",
               r"engine copy \d+ ended", r"session router", r"\brank \d+ exited", r"\bDist\w*Error\b", r"TCPStore",
               r"\bCUDA\b", r"out of memory", r"OutOfMemory", r"\bNCCL\b", r"illegal memory access")
ENGINE_FAILURES = ("engine_exited", "engine_unresponsive", "restart_failed")


def classify(res: dict) -> tuple[str | None, str]:
    """(kind, why) of a job result's error; (None, "") when the job did not fail."""
    err = res.get("error")
    if not err:
        return None, ""
    text = str(err)
    if re.search(r"FunctionTimeoutError|TimeoutError: Function", text):
        return "timeout", "the job ran out of time: another attempt would too"
    for pat in ENGINE_TEXT:
        if re.search(pat, text, re.I):
            return "engine", f"the engine's own failure (matches {pat!r})"
    kind = text.split(":", 1)[0].strip().rsplit(".", 1)[-1]
    if kind in INFRA_TYPES:
        return "infra", f"{kind}: outside the engine (Modal or the network)"
    for pat in INFRA_TEXT:
        if re.search(pat, text, re.I):
            return "infra", f"outside the engine (matches {pat!r})"
    return "unknown", "not recognised as outside the engine, so not retried"


def reliability(res: dict) -> dict:
    """The reliability line of one measurement: pass, the reason, the engine failures and the points re-run after a
    restart."""
    events = [f for f in res.get("server_failures") or [] if f.get("class") in ENGINE_FAILURES]
    seen = {(f.get("conc"), f.get("t")) for f in events}
    for p in res.get("points") or []:  # a point's own failure, should a container not list it
        f = p.get("failure") or {}
        if f.get("class") in ENGINE_FAILURES and (p.get("conc"), f.get("t")) not in seen:
            events.append({**f, "conc": p.get("conc")})
    after = [p.get("conc") for p in res.get("points") or [] if p.get("after_restart")]
    if not events:
        return {"pass": True, "reason": "no engine failure during the measured points", "events": [],
                "after_restart": after}
    said = "; ".join(f"{f['class']} at {f.get('at')} during c{f.get('conc')}"
                     + (" (the point re-ran after a restart)" if f.get("restarted") else "") for f in events)
    return {"pass": False, "reason": f"reliability FAIL: {said}", "events": events, "after_restart": after}
