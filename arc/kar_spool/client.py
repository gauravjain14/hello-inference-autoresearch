"""A kar lane's `./lanes/<lane>/kar` in the split queue (queue.py): the agent's side, standard library only.

    python -I <ARC_HOME>/arc/kar_spool/client.py WS LANE [kar lane command ...]
    python -I <ARC_HOME>/arc/kar_spool/client.py WS LANE wait

It writes the request as in/<lane>/.<rid>.tmp, renames it to <rid>.req.json, records <rid> in in/<lane>/last, and waits
for out/<rid>.res.json. There is no in-process fallback, unlike kar's own client: the agent's view has no GPU path and
no results, so when the driver's heartbeat is stale it stops at once and says so. `wait` waits again for the lane's
last request. Exit codes are kar's: the command's own, 2 while it is still running, 3 when no driver is serving.
"""
import json
import os
import sys
import time
import uuid

FRESH_S = 15


def _serving(qout):
    try:
        with open(os.path.join(qout, "server.json")) as f:
            return time.time() - float(json.load(f)["t"]) < FRESH_S
    except (OSError, ValueError, KeyError, TypeError):
        return False


def _await(qout, rid, wait_s, tool):
    res = os.path.join(qout, f"{rid}.res.json")
    t0 = time.time()
    while time.time() - t0 < wait_s:
        if os.path.exists(res):
            with open(res) as f:
                r = json.load(f)
            print(r["out"])
            return int(r["code"])
        if not _serving(qout):
            print(f"kar's driver stopped before answering request {rid}; run {tool} wait after it is back")
            return 3
        time.sleep(0.5)
    print(f"still running (request {rid}; GPU jobs from the whole team queue for the GPU). Run {tool} wait to get "
          "the result.")
    return 2


def main(argv):
    if len(argv) < 2:
        print(__doc__, file=sys.stderr)
        return 2
    ws, lane, args = argv[0], argv[1], argv[2:]
    tool = f"./lanes/{lane}/kar"
    inbox, qout = os.path.join(ws, "queue", "in", lane), os.path.join(ws, "queue", "out")
    wait_s = float(os.environ.get("KAR_WAIT_S", "540"))
    if not _serving(qout):
        print("kar's driver is not serving this run (its heartbeat is stale), so nothing was run. Commands run only "
              "through the driver; try again once it is back.")
        return 3
    last = os.path.join(inbox, "last")
    if args[:1] == ["wait"]:
        try:
            with open(last) as f:
                rid = f.read().strip()
        except OSError:
            print("nothing to wait for")
            return 1
        return _await(qout, rid, wait_s, tool)
    rid = f"{lane}-{time.strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:8]}"
    tmp = os.path.join(inbox, f".{rid}.tmp")
    with open(tmp, "w") as f:
        json.dump({"id": rid, "argv": args, "cwd": os.getcwd(), "t": time.time()}, f)
    os.replace(tmp, os.path.join(inbox, f"{rid}.req.json"))
    with open(last + ".tmp", "w") as f:
        f.write(rid)
    os.replace(last + ".tmp", last)
    return _await(qout, rid, wait_s, tool)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
