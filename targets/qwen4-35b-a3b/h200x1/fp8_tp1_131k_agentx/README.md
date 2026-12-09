# Qwen4-35B-A3B-FP8 · 1× H200 · FP8 · TP1 · 131K AgentX

Independent inference engine target for `Qwen/Qwen4-35B-A3B-FP8` on `1× H200` compiled specifically
for **131,072-token multi-turn AgentX coding traces** (`semianalysis_cc_traces_weka_062126`).

Decoupled from `targets/qwen4-35b-a3b/h200x1/fp8_tp1_32k/` so short-context (`40K`) and
long-context (`131K` AgentX) traffic regimes each run their own specialized inference engine without compromise.
