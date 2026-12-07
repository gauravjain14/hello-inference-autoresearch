"""Engine-owned prefix matching over asynchronous opaque byte storage."""

import hashlib
import logging
import math

import numpy as np

from resin._resin import CacheGroupFamily

_LOG = logging.getLogger("resin.cache_storage")


def _log_failure(error):
    """Log every provider failure; the Engine raises only the first of a poll."""
    _LOG.error("prefix storage operation failed: %r", error, exc_info=error)


class _Operation:
    def __init__(self, owner, future, finish=lambda value: value, buffers=()):
        self.owner = owner
        self.future, self.finish, self.buffers = future, finish, buffers

    def poll(self, wait=False):
        """None while buffer access may be outstanding, otherwise the result.

        A finished operation's exception, of any type, is returned rather than
        raised. An exception raised here interrupted the poll itself, before the
        operation finished.
        """
        if not wait and not self.future.done():
            return None
        try:
            value = self.future.result()
            return None if value is None else self.finish(value)
        except BaseException as error:
            if not self.future.done():
                raise
            return error


class _PrefixStorage:
    def __init__(self, store, runner, layout):
        self.runner = runner
        buffers = getattr(runner, "cache_storage_buffers", None)
        if not callable(buffers):
            raise NotImplementedError("prefix storage requires cache_storage_buffers")
        if buffers((), prefix_length=0):
            raise ValueError("empty cache export must return no blocks")
        self.store, self.buffers = store, buffers
        if layout is None:
            raise ValueError("prefix storage requires a managed cache layout")
        self.groups = layout.groups
        self.alignment = math.lcm(*(g.block_tokens for g in self.groups))
        self.widths = tuple(self.alignment // g.block_tokens for g in self.groups)
        self.history = {
            i
            for i, g in enumerate(self.groups)
            if g.family != CacheGroupFamily.STATE
            and g.window_resident_block_count is None
        }

    def _keys(self, key):
        namespace, tokens = key
        encoded, width = np.asarray(tokens, dtype="<u4").tobytes(), self.alignment * 4
        digest, keys = hashlib.sha256(), []
        if namespace:
            digest.update(np.asarray(namespace, dtype="<u4").tobytes())
        for start in range(0, len(encoded) - width + 1, width):
            digest.update(encoded[start : start + width])
            keys.append((b"s" if namespace else b"") + digest.digest())
        return keys

    def lookup(self, key, checkpoint_alignment):
        bases = self._keys(key)
        # History objects keep their storage block size across Engines. Only
        # checkpoint tails that this Engine can restore are lookup candidates.
        stride = checkpoint_alignment // self.alignment
        endpoints = bases[stride - 1 :: stride]
        history = [key + b"h" for key in bases] if self.history else []
        keys = (*history, *(key + b"t" for key in endpoints))

        def matched(mask):
            present, length = dict(zip(keys, mask, strict=True)), 0
            for i, key in enumerate(bases):
                if self.history and not present[key + b"h"]:
                    break
                if (i + 1) % stride == 0 and present[key + b"t"]:
                    length = (i + 1) * self.alignment
            return length

        return _Operation(self, self.store.lookup(keys), matched)

    def transfer(self, key, groups, load):
        import torch

        tensor_type, byte_dtype = torch.Tensor, torch.uint8
        _, tokens = key
        bases = self._keys(key)
        regions = iter(self.buffers(groups, prefix_length=len(tokens)))
        chunks, tail = [{} for _ in bases], {}
        for i, (first, rows) in enumerate(groups):
            width = self.widths[i]
            for j in range(len(rows)):
                target = chunks[j // width] if i in self.history else tail
                name_prefix = f"{i}/{first + j}/"
                for name, region in next(regions).items():
                    if not isinstance(name, str) or not isinstance(region, tensor_type):
                        raise TypeError(
                            "cache regions must map string names to tensors"
                        )
                    if region.dtype != byte_dtype or not region.is_contiguous():
                        raise ValueError("cache regions must be contiguous uint8 views")
                    target[name_prefix + name] = region
        if next(regions, None) is not None:
            raise ValueError("cache export returned too many blocks")
        keys, buffers = ([], [])
        if self.history:
            keys, buffers = [key + b"h" for key in bases], chunks
        # Even an empty tail authenticates this exact checkpoint boundary.
        keys.append(bases[-1] + b"t")
        buffers.append(tail)
        buffers = tuple(buffers)
        future = (self.store.load if load else self.store.store)(tuple(keys), buffers)
        finish = lambda value: value
        if load:
            sync = getattr(self.runner, "sync_restored_cache_storage", None)
            if callable(sync):
                prefix_len = len(tokens)
                groups_copy = tuple(
                    (int(first), tuple((int(s), int(sl)) for s, sl in rows))
                    for first, rows in groups
                )

                def _finish_load(value):
                    if value:
                        sync(groups_copy, prefix_length=prefix_len)
                    return value

                finish = _finish_load
        return _Operation(self, future, finish=finish, buffers=buffers)

    def wants_eviction_hints(self):
        """Whether the store orders itself by the device cache's evictions (MemoryCacheStorage.promote_on_evict)."""
        return bool(getattr(self.store, "promote_on_evict", False))

    def evicted(self, namespaced, digest):
        """The device prefix cache evicted the snapshot whose prefix digest is `digest`: its store named this
        checkpoint's tail key last (`transfer`), and the store's copy is now the only one."""
        self.store.promote((b"s" if namespaced else b"") + bytes(digest) + b"t")
