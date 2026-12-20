"""Serving over shared ranks with attention and expert meshes.

The Rust Engine retains scheduling and page ownership. This module coordinates
its existing step boundary; model runtimes own partitioning and device collectives.
"""

from __future__ import annotations

import json
import os
import sys
import traceback
from dataclasses import dataclass, replace
from time import perf_counter
from types import SimpleNamespace
from typing import Protocol

import torch

from resin import BatchPhase, BatchPlan, Engine, ForwardOutput, Runner, RunnerConfig
from resin._resin import _HistogramAccumulator
from resin.backend.command_transport import CommandTransport
from resin.backend.control_plane import ControlPlane
from resin.backend.decode_turns import (
    DecodeTurns,
    TurnSchedule,
    available_phases,
    choose_phase,
    overlap_allowed,
    pack_phase_load,
    unpack_phase_load,
)
from resin.backend.metrics import RunnerMetrics
from resin.backend.plan_transport import PlanTransport
from resin.backend.topology import ParallelGroups, RankGroup


class DistributedExecutionError(RuntimeError):
    """A coordinated failure is fatal: another rank may have changed model state."""

    _resin_post_accept = True


def _source_path(filename: str) -> str:
    """A source file's path below the longest ``sys.path`` entry that holds it.

    Falls back to the file's base name. Reports therefore never carry a host's
    install prefix, and one failure reads the same on ranks installed under
    different prefixes, so their entries still group.
    """
    path = os.path.abspath(filename)
    roots = {os.path.abspath(entry or os.curdir) for entry in sys.path}
    containing = [root for root in roots if path.startswith(os.path.join(root, ""))]
    if not containing:
        return os.path.basename(path)
    return os.path.relpath(path, max(containing, key=len))


def _message(error: BaseException | None) -> str | None:
    """One line per failure: type, message, and the innermost raising frame.

    The frame locates a rank-local failure without shipping a whole traceback
    through every vote. A DistributedExecutionError already names its ranks
    and their frames, so it carries no location of its own.
    """
    if error is None:
        return None
    text = f"{type(error).__name__}: {' '.join(str(error).split())}"
    if isinstance(error, DistributedExecutionError):
        return text
    innermost = None
    for innermost in traceback.walk_tb(error.__traceback__):
        pass
    if innermost is None:
        return text
    frame, line = innermost
    location = _source_path(frame.f_code.co_filename)
    return f"{text} [at {location}:{line} in {frame.f_code.co_name}]"


def _failure_report(group: RankGroup, errors) -> str | None:
    """Every failing rank's error, or None when all succeeded.

    Ranks that report identical text (typically a failure an earlier vote
    already agreed on) share one entry; entries are ordered by their lowest
    rank, e.g. "ranks 0, 8: A; rank 4: B".
    """
    failures: dict[str, list[int]] = {}
    for rank, error in zip(group.ranks, errors, strict=True):
        if error:
            failures.setdefault(error, []).append(rank)
    if not failures:
        return None
    return "; ".join(
        f"rank {ranks[0]}: {error}"
        if len(ranks) == 1
        else f"ranks {', '.join(map(str, ranks))}: {error}"
        for error, ranks in failures.items()
    )


def _runner_signature(config: RunnerConfig):
    layout = config.cache_layout
    geometry = (
        None
        if layout is None
        else (
            layout.parent_capacity,
            layout.replay_suffix_tokens,
            layout.decode_write_extra_tokens,
            tuple(
                (
                    group.block_tokens,
                    group.blocks_per_slab,
                    int(group.family),
                    int(group.retention),
                    group.window_tokens,
                    group.read_window_tokens,
                )
                for group in layout.groups
            ),
        )
    )
    return (
        config.max_batch_tokens,
        config.prefill_chunk_size,
        config.continuation_prefill,
        config.max_accepted_per_step,
        getattr(config, "interior_prefill_checkpoints", False),
        geometry,
    )


_PHASE_NAMES = {
    BatchPhase.PREFILL: "prefill",
    BatchPhase.DECODE: "decode",
    BatchPhase.MIXED: "mixed",
}
_PHASES_BY_NAME = {name: phase for phase, name in _PHASE_NAMES.items()}


def _vote_flag(value, name: str) -> int:
    """A bool as a 0/1 vote field; anything else is this rank's error."""
    if value is not True and value is not False:
        raise ValueError(f"{name} must be a bool, not {value!r}")
    return int(value)


def _mixed_rows(plan: BatchPlan) -> tuple[int, int, int]:
    """(decode rows, prefill rows, first prefill row's tokens) of one plan.

    Decode rows come first in every plan; pure plans have none of the other kind.
    """
    decode, rows = plan.num_decode_rows, plan.num_sequences
    first = (
        0
        if decode == rows
        else int(plan.token_indptr[decode + 1]) - int(plan.token_indptr[decode])
    )
    return decode, rows - decode, first


@dataclass(frozen=True)
class StepContext:
    """Logical replica capacities; CP sharding and graph buckets belong to the model.

    A MIXED step also carries ``mixed_rows``: per attention replica, in
    ``replica_sizes`` order, (decode rows, prefill rows, first prefill row's
    tokens). A replica's plan in a MIXED step lists its decode rows first and
    may be a MIXED, PREFILL or DECODE plan, or none. Other phases leave it empty.
    """

    groups: ParallelGroups
    step_id: int
    phase: BatchPhase
    replica_sizes: tuple[tuple[int, int], ...]
    num_sequences: int
    num_tokens: int
    mixed_rows: tuple[tuple[int, int, int], ...] = ()

    @property
    def max_num_sequences(self) -> int:
        return max(rows for rows, _ in self.replica_sizes)

    @property
    def max_num_tokens(self) -> int:
        return max(tokens for _, tokens in self.replica_sizes)

    @property
    def max_decode_rows(self) -> int:
        return max((decode for decode, _, _ in self.mixed_rows), default=0)

    @property
    def max_prefill_rows(self) -> int:
        return max((prefill for _, prefill, _ in self.mixed_rows), default=0)


class DistributedRunner(Protocol):
    """Model-owned execution over explicit process groups, including empty ranks."""

    runner_config: RunnerConfig

    def forward_distributed(
        self, plan: BatchPlan | None, context: StepContext, *, prepared=None
    ) -> ForwardOutput | None: ...


class DistributedWorker:
    """One model runtime per rank; only the replica source is called by an Engine.

    CP/EP/attention-DP runtimes implement forward_distributed(plan_or_none, context),
    including empty participation. Optional validate_distributed performs host
    checks before a domain-wide readiness vote. A non-None validation result is
    passed to forward_distributed as the keyword-only ``prepared`` argument;
    runners can reuse validated host metadata without retaining pending state.
    The forward callback finishes device work before returning. Optional enqueue
    callbacks return an owned completion with GPU feedback; the Engine retains
    scheduling and cache leases while it overlaps the next submission.
    Bind/release may communicate within a replica;
    collectives across replicas belong only in the forward callback.
    """

    def __init__(self, runner: Runner | DistributedRunner, groups: ParallelGroups):
        self.runner, self.groups = runner, groups
        self.closed = False
        self.failure = None
        self._entered = False
        self._step_id, self._phase = 0, None
        self._forward, self._validate, self._enqueue = None, None, None
        self._completion = None
        self._metrics: _HistogramAccumulator | None = None
        self._control = ControlPlane(groups.distributed)
        self._plans = PlanTransport()
        self._wire = CommandTransport(
            groups.distributed, groups.replica.handle, source=groups.replica.source
        )
        max_accepted = None
        error = None
        try:
            self._forward = getattr(runner, "forward_distributed", None)
            self._validate = getattr(runner, "validate_distributed", None)
            self._enqueue = (
                getattr(runner, "enqueue_distributed", None)
                if self._forward is not None
                else getattr(runner, "enqueue", None)
            )
            self.runner_config = getattr(runner, "runner_config", RunnerConfig())
            capabilities = getattr(runner, "parallelism_capabilities", None)
            if capabilities is not None:
                capabilities.validate(groups.topology, model=type(runner).__name__)
            if (
                groups.topology.cp > 1
                or groups.topology.ep > 1
                or groups.topology.attn_dp > 1
            ) and not callable(self._forward):
                raise ValueError(
                    "CP, EP, and attention DP require forward_distributed(plan_or_none, context)"
                )
            signature = _runner_signature(self.runner_config)
            max_accepted = self.runner_config.max_accepted_per_step
        except BaseException as exc:
            signature, error = None, _message(exc)
        configs = self._gather(groups.replica, (signature, error))
        # Each rank reports its own failure; the domain report below names them
        # all. Configurations are compared only once every replica rank has one.
        if not any(item[1] for item in configs) and any(
            item[0] != configs[0][0] for item in configs
        ):
            error = "runner configurations must agree within each attention replica"
        # Replicas own independent caches and limits, but the output bound fixes
        # the distributed decode protocol and captured token capacities.
        contracts = self._gather(groups.domain, (max_accepted, error))
        failure = _failure_report(groups.domain, [item[1] for item in contracts])
        if failure:
            raise DistributedExecutionError(failure)
        if any(item[0] != contracts[0][0] for item in contracts):
            raise DistributedExecutionError(
                "max_accepted_per_step must agree across the expert communication domain"
            )

    def _gather(self, group: RankGroup, value):
        if group.size == 1:
            return [value]
        results = [None] * group.size
        try:
            self.groups.distributed.all_gather_object(
                results, value, group=group.handle
            )
        except BaseException as exc:
            self.failure = _message(exc)
            raise DistributedExecutionError(self.failure) from exc
        return results

    def _vote(self, group, operation, values=(), *, error=None):
        metrics = self._metrics
        timed = (
            metrics is not None
            and self.groups.topology.attn_dp > 1
            and (group is self.groups.domain or group is self.groups.drivers)
        )
        started = perf_counter() if timed else 0.0
        try:
            return self._control.gather(group, operation, values, error=error)
        except BaseException as exc:
            self.failure = _message(exc)
            raise DistributedExecutionError(self.failure) from exc
        finally:
            if timed:
                assert metrics is not None
                metrics.observe(perf_counter() - started)

    def configure_metrics(self, *, enabled: bool = True) -> None:
        """Configure all replica ranks once; metrics reads never communicate."""

        command = {"operation": "metrics", "metrics": enabled}
        self._send(command)
        self._local_command(command)

    def metrics_snapshot(self) -> RunnerMetrics:
        """Return this rank's physical execution and coordinator observations."""

        snapshot = getattr(self.runner, "metrics_snapshot", None)
        result = RunnerMetrics() if snapshot is None else snapshot()
        metrics = self._metrics
        if metrics is None:
            return result
        return metrics.attach(result)

    def collect_metrics(self) -> tuple[tuple[int, RunnerMetrics], ...]:
        """Publish every physical rank at a coordinated serving boundary.

        This is an explicit CPU collective, separate from the nonblocking local
        snapshot hook. The serving loop calls it periodically; scrapes read the
        published result without entering inference or process groups.
        """

        command = {"operation": "metrics_snapshot"}
        self._send(command)
        return self._collect_metrics()

    def _collect_metrics(self) -> tuple[tuple[int, RunnerMetrics], ...]:
        snapshot, error = None, None
        try:
            snapshot = self.metrics_snapshot().as_dict()
            payload = json.dumps(
                (snapshot, None), separators=(",", ":"), allow_nan=False
            ).encode()
        except BaseException as exc:
            snapshot = None
            error = _message(exc)
            payload = json.dumps((None, error)).encode()
        group = self.groups.replica
        value = (snapshot, error)
        if group.size == 1:
            gathered = [value]
        else:
            # Snapshot transport is intentionally separate from step packets:
            # bounded, infrequent UTF-8 records without Python object pickling.
            with torch.inference_mode(False):
                size = torch.tensor([len(payload)], dtype=torch.int64)
                sizes = [torch.empty_like(size) for _ in group.ranks]
                self.groups.distributed.all_gather(sizes, size, group=group.handle)
                capacity = max(int(item.item()) for item in sizes)
                source = torch.zeros(capacity, dtype=torch.uint8)
                source[: len(payload)] = torch.frombuffer(
                    bytearray(payload), dtype=torch.uint8
                )
                records = [torch.empty_like(source) for _ in group.ranks]
                self.groups.distributed.all_gather(records, source, group=group.handle)
            gathered = [
                json.loads(record[: int(size.item())].numpy().tobytes())
                for record, size in zip(records, sizes, strict=True)
            ]
        failure = _failure_report(self.groups.replica, [item[1] for item in gathered])
        if failure:
            raise DistributedExecutionError(failure)
        snapshots = []
        for rank, (value, _) in zip(group.ranks, gathered, strict=True):
            assert isinstance(value, dict)
            snapshots.append((rank, RunnerMetrics(**value)))
        return tuple(snapshots)

    def _consensus(self, group: RankGroup, error: str | None):
        _, errors = self._vote(group, "validate", error=error)
        failure = _failure_report(group, errors)
        if failure:
            raise DistributedExecutionError(failure)

    @property
    def _driver_group(self) -> RankGroup:
        group = self.groups.drivers
        if group is None:
            raise RuntimeError("only replica drivers coordinate serving")
        return group

    def _gather_drivers(self, operation, value):
        """Exchange objects during setup, using the same operation-order check as steps."""
        group = self._driver_group
        self._vote(group, f"object {operation}")
        return self._gather(group, value)

    def driver_vote(self, operation: str, values=(), *, error: str | None = None):
        """Exchange a small fixed integer record and optional failure on drivers.

        Successful votes never serialize Python objects. Error text is gathered
        only when a participant reports failure, after operation-order validation.
        """
        return self._vote(self._driver_group, operation, values, error=error)

    def _send(self, command):
        if self.closed:
            raise DistributedExecutionError("workers are closed")
        if self.groups.replica.size > 1:
            try:
                self._wire.send(command)
            except BaseException as exc:
                self.failure = _message(exc)
                raise DistributedExecutionError(self.failure) from exc

    def _local_command(self, command):
        operation = command["operation"]
        if operation == "metrics_snapshot":
            # Do not harvest the pending inference completion: observation must
            # not drain the GPU pipeline even when driver snapshots communicate.
            self._collect_metrics()
            return
        error = None
        try:
            if operation != "cache_broadcast" and self._completion is not None:
                self._completion.result()
                self._completion = None
            if operation == "metrics":
                enabled = command["metrics"]
                self._metrics = _HistogramAccumulator() if enabled else None
                configure = getattr(self.runner, "configure_metrics", None)
                if configure is not None:
                    configure(enabled=enabled)
            elif operation == "bind":
                getattr(self.runner, "bind_resources")(
                    SimpleNamespace(
                        cache_pool_id=command["cache_pool_id"],
                        cache_layout=self.runner_config.cache_layout,
                    )
                )
            elif operation == "release":
                release = getattr(self.runner, "release", None)
                if release is not None:
                    release(command["ids"])
                self._plans.release(command["ids"])
            elif operation == "cache_broadcast":
                self._broadcast_cache_storage(
                    command["groups"], prefix_length=command["prefix_length"]
                )
            else:
                raise ValueError(f"unknown worker operation: {operation}")
        except BaseException as exc:
            error = _message(exc)
        self._consensus(self.groups.replica, error)

    def _broadcast_cache_storage(
        self, groups, *, prefix_length, _chunk_bytes: int = 64 << 20
    ):
        """Coalesced chunked broadcast of restored prefix cache pages from replica driver to TP followers.

        Runs on all ranks of `self.groups.replica` in lockstep (via `_local_command`) strictly after the
        driver's Host->GPU DMA has retired and before any forward pass touches the restored slabs.
        Uses Hopper NVLink (`device_replica`) on CUDA tensors and `replica` (Gloo) on CPU tensors.
        Caps peak staging scratch to `<= _chunk_bytes` (64 MiB default) and unpacks with fused
        `torch._foreach_copy_` to avoid per-page launch overhead.
        """
        export = getattr(self.runner, "cache_storage_buffers", None)
        if not callable(export):
            raise NotImplementedError("prefix storage requires cache_storage_buffers")
        blocks = export(groups, prefix_length=prefix_length)
        views = []
        for regions in blocks:
            for name in sorted(regions.keys()):
                t = regions[name]
                if t.nbytes:
                    views.append(t.view(-1))
        if not views:
            return
        device = views[0].device
        bcast_group = (
            self.groups.device_replica if device.type == "cuda" else self.groups.replica
        )
        chunk_views = []
        chunk_bytes = 0

        def _flush(batch_views, batch_bytes):
            if self.groups.is_driver:
                packed = (
                    batch_views[0].contiguous()
                    if len(batch_views) == 1
                    else torch.cat(batch_views, dim=0).contiguous()
                )
            else:
                packed = torch.empty(batch_bytes, dtype=torch.uint8, device=device)
            self.groups.distributed.broadcast(
                packed, src=bcast_group.source, group=bcast_group.handle
            )
            if not self.groups.is_driver:
                cursor = 0
                slices = []
                for v in batch_views:
                    n = v.numel()
                    slices.append(packed[cursor : cursor + n])
                    cursor += n
                torch._foreach_copy_(batch_views, slices)

        for v in views:
            n = v.numel()
            if chunk_views and chunk_bytes + n > _chunk_bytes:
                _flush(chunk_views, chunk_bytes)
                chunk_views, chunk_bytes = [], 0
            chunk_views.append(v)
            chunk_bytes += n
        if chunk_views:
            _flush(chunk_views, chunk_bytes)

    def sync_restored_cache_storage(self, groups, *, prefix_length):
        """Synchronize Host->GPU restored prefix cache pages from the replica driver to all TP followers."""
        if self.groups.replica.size <= 1 or self.closed or not any(rows for _, rows in groups):
            return
        if self.failure:
            raise DistributedExecutionError(self.failure)
        command = {
            "operation": "cache_broadcast",
            "groups": [
                (int(first), [(int(s), int(sl)) for s, sl in rows])
                for first, rows in groups
            ],
            "prefix_length": int(prefix_length),
        }
        self._send(command)
        self._local_command(command)

    def cache_storage_buffers(self, groups, *, prefix_length):
        """Prefix-storage export of this rank's own cache pages. Single-rank replicas (attention DP) export directly;
        replicated TP replicas (cp.size == 1) export on the replica driver when `RESIN_TP_HOST_TIER=1` and mirror
        restored pages to follower ranks via coalesced NVLink broadcast (`sync_restored_cache_storage`)."""
        if self.groups.replica.size != 1:
            if os.environ.get("RESIN_TP_HOST_TIER") != "1" or self.groups.cp.size != 1:
                raise NotImplementedError("prefix storage requires single-rank attention replicas")
        export = getattr(self.runner, "cache_storage_buffers", None)
        if not callable(export):
            raise NotImplementedError("prefix storage requires cache_storage_buffers")
        return export(groups, prefix_length=prefix_length)

    def bind_resources(self, binding):
        command = {"operation": "bind", "cache_pool_id": binding.cache_pool_id}
        self._send(command)
        self._local_command(command)

    def release(self, sequence_ids):
        if self.failure:
            raise DistributedExecutionError(self.failure)
        command = {"operation": "release", "ids": list(sequence_ids)}
        self._send(command)
        self._local_command(command)

    def forward(self, plan: BatchPlan):
        try:
            return self._coordinate(plan)
        except DistributedExecutionError:
            raise
        except BaseException as exc:
            # A transport exception can occur after kernels have changed state.
            # All exits from this callback must carry the acceptance marker.
            self.failure = _message(exc)
            raise DistributedExecutionError(self.failure) from exc

    def enqueue(self, plan: BatchPlan, *, feedback=None):
        try:
            return self._coordinate(plan, enqueue=True, feedback=feedback is not None)
        except DistributedExecutionError:
            raise
        except BaseException as exc:
            self.failure = _message(exc)
            raise DistributedExecutionError(self.failure) from exc

    def _coordinate(
        self,
        plan: BatchPlan | None,
        error: str | None = None,
        *,
        enqueue=False,
        feedback=False,
    ):
        self._entered = True
        payload = None
        decode_rows, first_prefill_tokens = 0, 0
        try:
            if plan is not None:
                # A MIXED step accepts each replica's cohort as built: MIXED,
                # PREFILL (no decoders) or DECODE (no prompt work).
                if self._phase != BatchPhase.MIXED and plan.phase != self._phase:
                    raise ValueError("local plan disagrees with the coordinated phase")
                decode_rows, _, first_prefill_tokens = _mixed_rows(plan)
                if self.groups.replica.size > 1:
                    payload = self._plans.prepare(plan)
        except BaseException as exc:
            error = _message(exc)
        # All six control-record fields are in use; a further per-replica
        # value needs a wider record or a second vote.
        descriptors, errors = self.driver_vote(
            "prepare",
            (
                0 if plan is None else plan.num_sequences,
                0 if plan is None else len(plan.token_ids),
                enqueue and self._enqueue is not None,
                feedback,
                decode_rows,
                first_prefill_tokens,
            ),
            error=error,
        )
        failure = _failure_report(self._driver_group, errors)
        if failure:
            raise DistributedExecutionError(failure)
        sizes = tuple((rows, tokens) for rows, tokens, *_ in descriptors)
        asynchronous = all(can_enqueue for _, _, can_enqueue, *_ in descriptors)
        if any(feedback for _, _, _, feedback, *_ in descriptors) and not asynchronous:
            raise DistributedExecutionError(
                "decode continuations must enqueue together across attention replicas"
            )
        if not any(rows for rows, _ in sizes):
            return None
        command = {
            "operation": "forward",
            "payload": payload,
            "step_id": self._step_id,
            "phase": _PHASE_NAMES[self._phase],
            "sizes": sizes,
            "enqueue": asynchronous,
            "feedback": bool(feedback),
        }
        if self._phase == BatchPhase.MIXED:
            command["mixed_rows"] = tuple(
                (decode, rows - decode, first)
                for rows, _, _, _, decode, first in descriptors
            )
        self._send(command)
        return self._execute(command, plan)

    def _execute(self, command, plan=None):
        error, context, prepared = None, None, None
        try:
            if plan is None and command["payload"] is not None:
                plan = self._plans.restore(command["payload"])
            context = StepContext(
                self.groups,
                command["step_id"],
                _PHASES_BY_NAME[command["phase"]],
                command["sizes"],
                0 if plan is None else plan.num_sequences,
                0 if plan is None else len(plan.token_ids),
                command.get("mixed_rows", ()),
            )
            if self._validate is not None:
                prepared = self._validate(plan, context)
        except BaseException as exc:
            error = _message(exc)
        self._consensus(self.groups.domain, error)
        result, error = None, None
        previous = self._completion
        try:
            asynchronous = command.get("enqueue", False)
            if not asynchronous and previous is not None:
                previous.result()
                self._completion = None
                previous = None
            if asynchronous:
                enqueue = self._enqueue
                if enqueue is None:
                    raise RuntimeError(
                        "coordinated enqueue requires an asynchronous runner"
                    )
                kwargs = {} if prepared is None else {"prepared": prepared}
                if command.get("feedback", False):
                    if previous is None:
                        raise RuntimeError(
                            "device continuation has no previous completion"
                        )
                    kwargs["feedback"] = previous.feedback
                result = (
                    enqueue(plan, context, **kwargs)
                    if self._forward is not None
                    else enqueue(plan, **kwargs)
                )
                self._completion = (
                    result if callable(getattr(result, "result", None)) else None
                )
                # Resolve the previous copy only after current GPU submission.
                # Followers harvest too, so their release/poison lifetime agrees.
                if previous is not None:
                    previous.result()
            elif self._forward is not None:
                result = (
                    self._forward(plan, context)
                    if prepared is None
                    else self._forward(plan, context, prepared=prepared)
                )
            elif plan is not None:
                result = getattr(self.runner, "forward")(plan)
        except BaseException as exc:
            error = _message(exc)
        self._consensus(self.groups.domain, error)
        return result

    def serve(self):
        """Follower loop; failures remain contained until the driver closes it."""
        if self.groups.is_driver:
            raise ValueError("replica drivers construct DistributedEngine instead")
        while True:
            command = self._wire.receive()
            operation = command["operation"]
            if operation == "close":
                if self._completion is not None and not command["error"]:
                    self._completion.result()
                    self._completion = None
                self.closed = True
                if command["error"]:
                    raise DistributedExecutionError(command["error"])
                self._plans.clear()
                return
            try:
                if operation == "forward":
                    self._execute(command)
                elif operation == "finish":
                    self.failure = self.failure or command["error"]
                else:
                    self._local_command(command)
            except DistributedExecutionError as exc:
                self.failure = self.failure or str(exc)


def _turns_from_environment(turns: DecodeTurns) -> DecodeTurns:
    """``RESIN_STACK_TURN_OVERLAP=1`` adds ``overlap_while_prefilling`` to turns
    that run decoders beside prompts (default off; every rank sets the same)."""
    if os.environ.get("RESIN_STACK_TURN_OVERLAP") != "1":
        return turns
    return replace(turns, overlap_while_prefilling=turns.decode_on_prefilling_ranks)


class DistributedEngine:
    """One native request engine per attention-DP replica, plus coordinated steps.

    Drivers in the same topology call has_work(), step(), and close() in the
    same order. submit/cancel are local to an attention replica. There is no
    distributed request router or pending step API.

    Any rank-local step failure is fatal on every rank, including a prefix-storage
    failure raised under prefix_cache_storage_errors="raise": all engines are
    poisoned and close() raises the failure. Under "disable" a replica detaches its
    own storage tier instead, and no rank fails.

    Without mixed steps a domain with both prefill and decode work alternates
    PREFILL and DECODE steps. With them (``SchedulerConfig(mixed_steps=True)``
    and a runner that declares ``RunnerConfig.mixed_steps``, as for one Engine)
    such a domain runs MIXED steps instead: each replica runs whatever cohort
    it has, so its decoders advance in every step. A per-replica setting
    cannot gate a collective by itself, so the initialize vote requires every
    driver's effective setting to agree.

    ``SchedulerConfig.prefill_budget_while_decoding`` caps a replica's prefill
    tokens while decoders are present anywhere in the domain, since every
    replica's decoders wait for the step's slowest prefill: each driver's phase
    record carries whether its engine has running decoders, and every driver
    passes the same ``any`` over that table to its engine for the step. The
    cap changes only local plan sizes, which the step's later votes carry, so
    drivers need not agree on the setting.

    Without mixed steps, ``decode_turns`` (``DecodeTurns``; see
    ``resin.backend.decode_turns``) sets how many DECODE steps follow each
    PREFILL step while both kinds of work exist, and whether replicas with
    prefill work run their decoders in DECODE steps. The defaults alternate
    one of each, as before. Each driver's phase record carries its turns; the
    step uses them only if every driver's agree (else the defaults).
    """

    def __init__(
        self,
        worker: DistributedWorker,
        *,
        decode_turns: DecodeTurns | None = None,
        **engine_options,
    ):
        if not worker.groups.is_driver:
            raise ValueError("only replica drivers own a request engine")
        self.worker, self.closed = worker, False
        self._step_id, self._last_phase = 0, None
        self._decode_turns, self._decode_run = DecodeTurns(), 0
        self._turn_schedule: TurnSchedule | None = None
        self._decode_turns_fallback_steps = 0
        self._local: Engine | None = None
        self._mixed_steps = False
        mixed_steps, error = False, None
        try:
            self._local = Engine(worker, **engine_options)
            mixed_steps = self._local.mixed_steps
            if decode_turns is not None:
                self.set_decode_turns(decode_turns)
        except BaseException as exc:
            error = _message(exc)
        records, errors = worker.driver_vote(
            "initialize", (int(bool(mixed_steps)),), error=error
        )
        failure = _failure_report(worker._driver_group, errors)
        if not failure and any(record != records[0] for record in records):
            failure = "mixed_steps must agree across attention replicas"
        if failure:
            self._record_failure(failure)
            worker._send({"operation": "close", "error": failure})
            worker.closed = self.closed = True
            raise DistributedExecutionError(failure)
        self._mixed_steps = bool(mixed_steps)

    @property
    def mixed_steps(self) -> bool:
        """Whether this domain runs MIXED steps (agreed by every driver)."""
        return self._mixed_steps

    @property
    def decode_turns(self) -> DecodeTurns:
        """This driver's decode turns (a step uses them when all drivers agree)."""
        return self._decode_turns

    @property
    def dynamic_turns(self) -> TurnSchedule | None:
        """Optional batch/queue-aware decode_steps_per_prefill schedule."""
        return self._turn_schedule

    @property
    def decode_turns_fallback_steps(self) -> int:
        """Steps (since start) that ran the default turns because drivers' turns differed."""
        return self._decode_turns_fallback_steps

    def set_decode_turns(
        self, turns: DecodeTurns, *, schedule: TurnSchedule | None = None
    ) -> None:
        """Replace the decode turns for the steps that follow. Change them
        between workloads, when no request is in flight, on every driver."""
        if not isinstance(turns, DecodeTurns):
            raise TypeError("decode turns must be a DecodeTurns")
        if schedule is not None and not isinstance(schedule, TurnSchedule):
            raise TypeError("schedule must be a TurnSchedule or None")
        turns = _turns_from_environment(turns)
        resolved_schedule = TurnSchedule.from_env() if schedule is None else schedule
        self.local.set_decode_on_prefill(turns.decode_on_prefilling_ranks)
        self.local.set_continue_beside_prefill(turns.overlap_while_prefilling)
        self._decode_turns = turns
        self._turn_schedule = resolved_schedule

    @property
    def local(self) -> Engine:
        assert self._local is not None
        return self._local

    @property
    def poisoned(self):
        return self.worker.failure is not None or self.local.poisoned

    @property
    def scheduler_config(self):
        """The replica's scheduler settings in effect (``mixed_steps`` is the
        effective value, as ``mixed_steps``)."""
        return self.local.scheduler_config

    def _check(self):
        if self.closed:
            raise RuntimeError("distributed engine is closed")
        if self.poisoned:
            raise DistributedExecutionError(
                self.worker.failure or self.local.poison_error
            )

    def submit(self, *args, **kwargs):
        self._check()
        return self.local.submit(*args, **kwargs)

    def cancel(self, request):
        self._check()
        try:
            return self.local.cancel(request)
        except BaseException as exc:
            if self.local.poisoned:
                self.worker.failure = _message(exc)
            raise

    def _raise_driver_failure(self, errors):
        failure = _failure_report(self.worker._driver_group, errors)
        if failure:
            self._record_failure(failure)
            self.worker._send({"operation": "finish", "error": failure})
            raise DistributedExecutionError(failure)

    def _record_failure(self, failure):
        if failure:
            self.worker.failure = self.worker.failure or failure
            if self._local is not None:
                self._local.poison(failure)

    def has_work(self):
        if self.closed:
            return False
        states, errors = self.worker.driver_vote(
            "work",
            (self.local.has_work(),),
            error=self.worker.failure or self.local.poison_error,
        )
        self._raise_driver_failure(errors)
        return any(work for (work,) in states)

    def step(self, *, allow_overlap=True):
        if self.closed:
            raise RuntimeError("distributed engine is closed")
        phases = (None, BatchPhase.PREFILL, BatchPhase.DECODE)
        if self._mixed_steps:
            phases += (BatchPhase.MIXED,)
        code, decoding, waiting, decoders, waiting_prefills, error = (
            0,
            0,
            0,
            0,
            0,
            self.worker.failure,
        )
        load_field, vote_pair = 0, (1, 0)
        try:
            # A phase without a code, or a decoder flag that is not a bool,
            # fails this replica through the vote, never while its peers wait
            # in it.
            next_phase = self.local.next_phase()
            code = phases.index(next_phase)
            decoding = _vote_flag(
                self.local.has_running_decoders, "has_running_decoders"
            )
            # A step in flight hides the prompts that wait behind it.
            if self._decode_turns.overlap_while_prefilling:
                waiting = _vote_flag(self.local.prefill_waiting, "prefill_waiting")
            if self._turn_schedule is not None:
                decoders = int(self.local.running_decode_count)
                if waiting or next_phase == BatchPhase.PREFILL:
                    waiting_prefills = max(
                        0, int(self.local.active_request_count) - decoders
                    )
            load_field = (
                pack_phase_load(
                    bool(decoding), bool(waiting), decoders, waiting_prefills
                )
                if self._turn_schedule is not None
                else (int(decoding) | int(waiting) << 1)
            )
            vote_pair = self._decode_turns.vote(self._turn_schedule)
        except BaseException as exc:
            error = _message(exc)
        records, errors = self.worker.driver_vote(
            "phase",
            (
                code,
                self.local.overlap_pending,
                bool(allow_overlap and self.local.overlap and self.local.overlap_ready),
                # All six record fields are in use: bits 0-1 carry decoding/waiting,
                # upper bits carry optional per-replica load counts for dynamic turns.
                load_field,
                *vote_pair,
            ),
            error=error,
        )
        self._raise_driver_failure(errors)
        proposals = [
            (phases[code], pending, ready) for code, pending, ready, *_ in records
        ]
        # Every driver holds the same table, so every engine gets the same
        # answer for this step.
        loads = [unpack_phase_load(record[3]) for record in records]
        decoders_present = any(has_dec for has_dec, _, _, _ in loads)
        domain_decoders = max((dec for _, _, dec, _ in loads), default=0)
        domain_waiting = max((wait for _, _, _, wait in loads), default=0)
        votes = [tuple(record[4:6]) for record in records]
        turns = DecodeTurns.agreed(
            votes,
            schedule=self._turn_schedule,
            decoders=domain_decoders,
            waiting_prefills=domain_waiting,
        )
        if any(vote != votes[0] for vote in votes):
            self._decode_turns_fallback_steps += 1
        available = available_phases(
            proposals, [int(has_wait) << 1 for _, has_wait, _, _ in loads], prefill=BatchPhase.PREFILL
        )
        if not available:
            return []
        if self._mixed_steps and (BatchPhase.MIXED in available or len(available) > 1):
            # Prefill and decode work anywhere in the domain: one MIXED step,
            # in which every replica runs its own cohort (MIXED, PREFILL or
            # DECODE plan). Mixed plans run synchronously.
            phase = BatchPhase.MIXED
            allow_overlap = False
        else:
            # Without mixed steps, a domain with both kinds of work alternates
            # phases (by default one of each), bounding starvation of either.
            phase = choose_phase(
                available,
                decoders_present,
                self._last_phase,
                self._decode_run,
                turns,
                prefill=BatchPhase.PREFILL,
                decode=BatchPhase.DECODE,
            )
            allow_overlap = overlap_allowed(
                proposals,
                phase,
                turns,
                prefill=BatchPhase.PREFILL,
                decode=BatchPhase.DECODE,
            )
        self._decode_run = self._decode_run + 1 if phase == BatchPhase.DECODE else 0
        self._last_phase = phase
        self._step_id += 1
        self.worker._step_id = self._step_id
        self.worker._phase = phase
        self.worker._entered = False
        events, error = [], None
        try:
            self.local.set_decoders_present(decoders_present)
            events = self.local.step(
                phase=self.worker._phase, allow_overlap=allow_overlap
            )
        except BaseException as exc:
            error = _message(exc)
        if not self.worker._entered:
            # Empty, mismatched, or rejected preparation still joins the vote.
            try:
                # Idle attention replicas still enqueue every expert collective.
                # Their zero-row completion belongs to the worker, with no local
                # scheduler/cache continuation and no token feedback to consume.
                self.worker._coordinate(None, error, enqueue=allow_overlap)
            except BaseException as exc:
                error = error or _message(exc)
        _, errors = self.worker.driver_vote("commit", error=error)
        self._raise_driver_failure(errors)
        return events

    def close(self):
        if self.closed:
            return
        self._record_failure(self.worker.failure or self.local.poison_error)
        error = self.worker.failure
        try:
            if not self.local.poisoned:
                self.local.close()
                if self.worker._completion is not None:
                    self.worker._completion.result()
                    self.worker._completion = None
        except BaseException as exc:
            error = error or _message(exc)
        _, errors = self.worker.driver_vote("close", error=error)
        failure = _failure_report(self.worker._driver_group, errors)
        self._record_failure(failure)
        self.worker._send({"operation": "close", "error": failure})
        self.worker.closed = self.closed = True
        if failure:
            raise DistributedExecutionError(failure)
        self.worker._plans.clear()


__all__ = [
    "DistributedEngine",
    "DistributedExecutionError",
    "DistributedRunner",
    "DistributedWorker",
    "StepContext",
]
