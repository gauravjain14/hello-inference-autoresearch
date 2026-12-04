"""CPU tests for the host-tier check (infra/h200/arc_host_tier_check.py) against a fake byte store."""
import os
import sys
from concurrent.futures import Future

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from arc_host_tier_check import ChecksumStorage, compare_paths, summarize  # noqa: E402


def _done(value):
    future = Future()
    future.set_result(value)
    return future


class FakeStore:
    """MemoryCacheStorage's layout: objects[key] = ({name: (offset, size)}, size, start) into a uint8 pool."""

    def __init__(self, nbytes=256):
        self.pool = torch.zeros(nbytes, dtype=torch.uint8)
        self.objects, self.cursor = {}, 0

    def lookup(self, keys):
        return _done(tuple(k in self.objects for k in keys))

    def store(self, keys, buffers):
        for key, regions in zip(keys, buffers):
            if key in self.objects:
                continue
            data, start = {}, self.cursor
            for name, region in regions.items():
                self.pool[self.cursor: self.cursor + region.numel()] = region
                data[name] = (self.cursor, region.numel())
                self.cursor += region.numel()
            self.objects[key] = (data, self.cursor - start, start)
        return _done(True)

    def load(self, keys, buffers):
        for key, regions in zip(keys, buffers):
            for name, region in regions.items():
                offset, size = self.objects[key][0][name]
                region.copy_(self.pool[offset: offset + size])
        return _done(True)


def _pages():
    return torch.arange(64, dtype=torch.uint8).reshape(4, 16).clone()


def _round_trip(storage, pages, target, keys=(b"k0h", b"k1h")):
    buffers = [{"0/0/value": pages[0]}, {"0/1/value": pages[1]}]
    assert storage.store(list(keys), buffers).result() is True
    out = [{"0/0/value": target[0]}, {"0/1/value": target[1]}]
    assert storage.load(list(keys), out).result() is True


def test_exact_restore_is_verified():
    storage = ChecksumStorage(FakeStore())
    storage.armed = True
    pages, target = _pages(), torch.zeros(4, 16, dtype=torch.uint8)
    _round_trip(storage, pages, target)
    assert torch.equal(target[:2], pages[:2])
    s = storage.stats
    assert (s["stored_regions"], s["loaded_regions"], s["verified"], s["mismatch"], s["host_mismatch"]) == (2, 2, 2, 0, 0)
    assert s["errors"] == []


def test_corrupted_payload_is_caught():
    storage = ChecksumStorage(FakeStore())
    storage.armed, storage.corrupt_next_store = True, True
    pages, target = _pages(), torch.zeros(4, 16, dtype=torch.uint8)
    _round_trip(storage, pages, target)
    s = storage.stats
    assert storage.corrupt_next_store is False
    assert s["corrupted"] == 1 and s["mismatch"] == 1 and s["verified"] == 1
    assert int(target[0, 0]) == int(pages[0, 0]) ^ 0xFF  # the flipped byte really reached the device copy


def test_wrong_slab_restore_is_caught():
    class SwappingStore(FakeStore):
        def load(self, keys, buffers):  # restores each key's bytes into the other key's buffer
            for key, regions in zip(reversed(keys), buffers):
                (offset, size), = self.objects[key][0].values()
                (region,) = regions.values()
                region.copy_(self.pool[offset: offset + size])
            return _done(True)

    storage = ChecksumStorage(SwappingStore())
    storage.armed = True
    _round_trip(storage, _pages(), torch.zeros(4, 16, dtype=torch.uint8))
    assert storage.stats["mismatch"] == 2


def test_dropped_payload_is_caught():
    class DroppingStore(FakeStore):
        def load(self, keys, buffers):
            return _done(True)  # reports success, copies nothing

    storage = ChecksumStorage(DroppingStore())
    storage.armed = True
    _round_trip(storage, _pages(), torch.zeros(4, 16, dtype=torch.uint8))
    assert storage.stats["mismatch"] == 2 and storage.stats["verified"] == 0


def test_disarmed_passes_through_and_records_nothing():
    inner = FakeStore()
    storage = ChecksumStorage(inner)
    _round_trip(storage, _pages(), torch.zeros(4, 16, dtype=torch.uint8))
    assert storage.stats["stored_regions"] == 0 and storage.stats["loaded_regions"] == 0
    assert storage.cursor == inner.cursor  # other attributes forward to the real storage


def test_restore_of_regions_stored_before_arming_is_unverified():
    storage = ChecksumStorage(FakeStore())
    pages, target = _pages(), torch.zeros(4, 16, dtype=torch.uint8)
    storage.store([b"k0"], [{"0/0/value": pages[0]}]).result()
    storage.armed = True
    storage.load([b"k0"], [{"0/0/value": target[0]}]).result()
    assert storage.stats["unverified"] == 1 and storage.stats["verified"] == 0


def test_compare_paths_stops_at_the_first_divergence():
    top = lambda *pairs: [list(p) for p in pairs]  # noqa: E731
    a = [(5, -0.1, top((5, -0.1), (6, -2.5))), (7, -0.2, top((7, -0.2), (8, -1.9))), (9, -0.3, top((9, -0.3)))]
    b = [(5, -0.1, top((5, -0.1), (6, -2.4))), (8, -0.25, top((8, -0.25), (7, -1.7))), (1, -5.0, top((1, -5.0)))]
    out = compare_paths(a, b)
    assert out["first_divergence"] == 1 and out["positions"] == 2  # position 2 has different contexts: excluded
    assert abs(out["max_abs_dlogprob"][0] - 0.1) < 1e-9 and abs(out["max_abs_dlogprob"][1] - 1.65) < 1e-9  # token 8: -1.9 vs -0.25
    same = compare_paths(a, a)
    assert same["first_divergence"] is None and same["positions"] == 3 and max(same["max_abs_dlogprob"]) == 0
    assert summarize([out])["max"] == out["max_abs_dlogprob"][1]


def test_corruption_waits_for_a_history_payload():
    storage = ChecksumStorage(FakeStore())
    storage.armed, storage.corrupt_next_store = True, True
    pages, target = _pages(), torch.zeros(4, 16, dtype=torch.uint8)
    storage.store([b"k0t"], [{"tail": pages[2]}]).result()  # a tail/state object: left intact
    assert storage.corrupt_next_store is True and storage.stats["corrupted"] == 0
    _round_trip(storage, pages, target)
    assert storage.stats["corrupted"] == 1 and storage.stats["mismatch"] == 1
