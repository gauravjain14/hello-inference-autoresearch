# Lane brief: arithmetic optimizations that keep the benchmark score: $LEVER

Target: phase **$PHASE** in regime **$REGIME** (gap $GAP ms). First-class levers, each with its own KL measurement:
fold scales and constants into weights or epilogues; exp2 and approximate transcendentals where the error budget
allows; reorder reductions only where the error stays inside the budget; remove redundant dequant/quant pairs;
precompute rotary tables; FP8 KV only as a measured lever. State the accumulation precision of every changed op in the
commit message. Change, commit, gate.
