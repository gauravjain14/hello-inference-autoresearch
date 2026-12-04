"""The live loop (docs/live_loop.md): after deployment, watch the traffic the engine serves, and run the loop again
when the traffic changes.

  records   validates the engine's per-request telemetry (lane L1's schema v1) and counts what it rejects
  profile   a workload profile from a trace (an upload, or a window of live capture), in the spec's and the
            planner's workload schemas
  drift     is a window's traffic really and materially different from the profile the engine was optimized on;
            and is the engine slower than its own baseline on the same traffic
  proposal  the re-run proposal: a child run's spec on the new trace, checked by the planner
  watch     windows in, records out: what a live run's `watch` phase does with each window

Records of a window become a trace through lane L1's converter (arc/telemetry_trace.py), the same mooncake format the
`trace` workload replays (infra/launcher/loadgen.py); nothing here converts records itself.
"""
