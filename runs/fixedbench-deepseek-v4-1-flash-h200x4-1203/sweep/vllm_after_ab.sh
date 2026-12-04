#!/bin/bash
# vLLM DeepSeek fixed-benchmark loads 1, 4, 32 then 2, 8 (the lead, 2026-12-04 ~09:05), queued behind run 060603's
# layout A/B: the runner starts once the A/B's second job (op2-profile) has acquired its GPUs, so its wants queue
# behind both A/B jobs (launch class, FIFO).
M=/home/gaurav/Work/Compilers/autoresearch-claude
L=run-deepseek-v4-1-flash-h200x4-1204-060603-op2-profile
echo "[after-ab $(date +%H:%M:%S)] waiting for $L to acquire its GPUs"
until grep -q "\"op\": \"acquire\".*\"label\": \"$L\"" $M/state/gpu_leases.jsonl; do sleep 30; done
echo "[after-ab $(date +%H:%M:%S)] $L acquired: starting vLLM loads 1, 4, 32"
cd $M && env -u ARC_HOME /home/gaurav/anaconda3/bin/python -m arc.fixed_bench_run fixedbench-deepseek-v4-1-flash-h200x4-1203 --engine vllm --benchmark fixed --loads 1,4,32
echo "[after-ab $(date +%H:%M:%S)] loads 1, 4, 32 ended rc=$?; starting 2, 8"
cd $M && env -u ARC_HOME /home/gaurav/anaconda3/bin/python -m arc.fixed_bench_run fixedbench-deepseek-v4-1-flash-h200x4-1203 --engine vllm --benchmark fixed --loads 2,8
echo "[after-ab $(date +%H:%M:%S)] loads 2, 8 ended rc=$?"
