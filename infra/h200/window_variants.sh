#!/bin/bash
# Variant window on merged main (lead approved +$60, 2026-12-02): replay-140 gate run (parity, top-64 KL on rows <= 8k incl.
# the decode path, full GSM8K), then one scored AgentX c16 fast point (tap off) per variant. No diagnostic run.
cd "$(dirname "$0")/../.."
PY=${PY:-${ARC_PYTHON:-$(command -v python3 || command -v python)}}
echo "$(date) replay-140 gate: parity + KL + GSM8K"; ARC_IMAGE=v2 ARC_GATE_ENV="swa_replay compact 140" $PY -m infra.h200.launch full --fidelity-tag fid1-k64 --full-swa-replay compact --full-swa-replay-tokens 140 > logs/main_full_replay140.log 2>&1
echo "$(date) c16, bounded SWA replay (compact, 140)"; ARC_IMAGE=v2 $PY -m infra.h200.launch agentx --concs 16 --swa-replay compact --swa-replay-tokens 140 > logs/main_agentx_c16_replay140.log 2>&1
echo "$(date) c16, max_batch_tokens 8192"; ARC_IMAGE=v2 $PY -m infra.h200.launch agentx --concs 16 --max-batch-tokens 8192 > logs/main_agentx_c16_mbt8192.log 2>&1
echo "$(date) c16, max_batch_tokens 4096"; ARC_IMAGE=v2 $PY -m infra.h200.launch agentx --concs 16 --max-batch-tokens 4096 > logs/main_agentx_c16_mbt4096.log 2>&1
echo "$(date) window done"
