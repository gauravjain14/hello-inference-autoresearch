"""resin_worker.watch_host_tier: the host tier's counters land in the job's result while the engine serves, and the
watcher ends (with a last snapshot) when serving does; no thread outlives the test."""
import threading
import time

from infra.launcher import resin_worker


class Tier:
    def stats(self):
        return {"store": {"ops": 3, "bytes": 300, "seconds": 0.5, "busy_seconds": 0.2}, "queued_max": 2}


def test_the_counters_are_saved_into_the_result_while_serving_and_the_watcher_stops():
    result, saved = {}, []
    watch = resin_worker.watch_host_tier({"prefix_cache_storage": Tier()}, result, lambda: saved.append(1), every_s=0.01)
    try:
        deadline = time.time() + 2
        while not saved and time.time() < deadline:
            time.sleep(0.01)
        assert saved and result["host_tier"]["store"]["bytes"] == 300 and result["host_tier"]["queued_max"] == 2
        assert result["host_tier"]["serving_s"] >= 0
    finally:
        watch.stop()
    assert not watch.thread.is_alive()
    assert not any(t.name == "host-tier-stats" for t in threading.enumerate())


def test_a_long_interval_still_stops_at_once_with_a_last_snapshot():
    result = {}
    watch = resin_worker.watch_host_tier({"prefix_cache_storage": Tier()}, result, lambda: None, every_s=3600)
    t = time.time()
    watch.stop()
    assert time.time() - t < 5 and not watch.thread.is_alive() and result["host_tier"]["queued_max"] == 2


def test_no_tier_no_thread():
    result = {}
    resin_worker.watch_host_tier({}, result, lambda: None, every_s=0.01).stop()
    time.sleep(0.05)
    assert "host_tier" not in result and not any(t.name == "host-tier-stats" for t in threading.enumerate())


def test_a_worker_exits_cleanly_while_the_watcher_is_mid_print():
    """A process that serves with the watcher and ends without stopping it (the server returns, an exception, sys.exit)
    must exit 0, never abort on the watcher's stdout lock at interpreter shutdown."""
    import subprocess
    import sys
    from pathlib import Path
    root = Path(resin_worker.__file__).resolve().parents[2]
    code = """
import sys, time
sys.path.insert(0, %r)
from infra.launcher import resin_worker
class Tier:
    def stats(self):
        return {"store": {"ops": 1, "bytes": "x" * 20000}}
resin_worker.watch_host_tier({"prefix_cache_storage": Tier()}, {}, lambda: None, every_s=0.0001)
time.sleep(0.05)
sys.exit(0)
""" % str(root)
    for _ in range(20):  # main before this fix aborted 3 of 20 runs
        p = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=60)
        assert p.returncode == 0, p.stderr[-2000:]
        assert "Fatal Python error" not in p.stderr


def test_the_snapshot_carries_the_process_memory_beside_the_tier_size():
    """The engine's own host use is read beside the tier (the tier's fair size is a GPU's share of node memory less it)."""
    class Sized(Tier):
        max_bytes = 4 * 2**30
    result = {}
    resin_worker.watch_host_tier({"prefix_cache_storage": Sized()}, result, lambda: None, every_s=3600).stop()
    memory = result["host_tier"]["memory_gib"]
    assert memory["tier"] == 4.0 and memory["rss"] >= 0
