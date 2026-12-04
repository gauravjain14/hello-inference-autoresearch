"""Serve ONE engine whose steps a Python driver chooses (``resin.backend.decode_turns.EngineTurns``: decode turns on one
GPU) through the native HTTP frontend.

The native server steps a plain ``Engine`` itself, in Rust, so a Python driver never runs there. Given a coordinator
(``distributed=``), it calls the coordinator's ``round(ingress)`` once per step instead, as it does for a
``DistributedEngine``: admit the step's ingress into the native session, take one step through the driver, process its
events. This is that coordinator for one replica: no votes, no broadcast. What a step computes is the engine's; the
driver only picks its phase.
"""

from __future__ import annotations

from resin._resin import _HttpEvents, _HttpIngress, _HttpSession


class LocalHttpCoordinator:
    """The native HTTP actor's step boundary for one engine driven from Python (size 1, rank 0)."""

    is_frontend = True
    size = 1

    def __init__(self, engine, recipe, *, stream_interval: int = 1, render_workers: int | None = None,
                 admissions_per_step: int = 32, model: str = "resin"):
        self.engine, self.model = engine, model
        self.closed = self.running = self._shutdown = False
        self.session = _HttpSession(engine.local, recipe, stream_interval=stream_interval,
                                    emit_first_token=engine.local.metrics_enabled, render_workers=render_workers,
                                    admissions_per_step=admissions_per_step, model=model, replica=0)

    def _vote(self, stage, error):
        """No other driver to agree with: a local error is the failure."""
        return error

    def shutdown(self):
        """Request shutdown at the next round boundary."""
        self._shutdown = True

    def close(self):
        if not self.closed:
            self.round(_HttpIngress(shutdown=True))

    def serve(self):  # the native server serves the frontend; there are no other drivers to wait on
        raise ValueError("the native HTTP server serves a local coordinator")

    def round(self, ingress: _HttpIngress) -> _HttpEvents:
        """Admit this round's ingress, take one step through the driver, return the step's events."""
        if self.closed:
            if ingress.shutdown:
                return _HttpEvents()
            raise RuntimeError("local HTTP coordinator is closed")
        self.running = True
        if self._shutdown or ingress.shutdown or ingress.error:
            self._close(ingress.error)
            return _HttpEvents()
        try:
            self.session.admit(ingress, rank=0)
            events = self.engine.step() if self.engine.has_work() else []
            packet = self.session.process(events)
            if ingress.collect_metrics:
                snapshot = self.engine.local._metrics_prometheus_protobuf(model_name=self.model, rank=0, attn_dp_rank=0,
                                                                         include_runner=True)
                if snapshot is not None:
                    packet = packet.with_metrics([snapshot])
            return packet
        except BaseException as exc:
            self._close(f"{type(exc).__name__}: {exc}")
            raise

    def _close(self, failure=None):
        if self.closed:
            return
        try:
            self.session.close()
        finally:
            try:
                self.engine.close()
            finally:
                self.closed, self.running = True, False
        if failure:
            raise RuntimeError(failure)
