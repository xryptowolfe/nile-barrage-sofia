#!/usr/bin/env bash
# Mixed-precision T4 batch, detached from the notebook kernel (survives kernel restarts).
# Run from the repo root after the corridor and strips exist: nohup bash scripts/colab_mixed_batch.sh &
set -u
mkdir -p results/gpu logs
( while true; do echo "$(date +%T) $(free -m | sed -n 2p) | gpu $(nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader)"; sleep 60; done ) > logs/mem.log 2>&1 &
MON=$!
R="python scripts/run_nile_reach.py"
$R gci --grids "106.1,106.1;75,75;53,53" --out results/gpu/gci_assiut_mixed.json > logs/gci.log 2>&1; echo "exit $?" >> logs/gci.log
$R steady --ds 150 --dn 150 --hours 1600 --snap-hours 24 --stop-balance 0.01 --max-wall-s 4800 \
    --out results/gpu/steady_150_mixed.json > logs/donor150.log 2>&1; echo "exit $?" >> logs/donor150.log
$R steady --ds 75 --dn 75 --warm-from results/gpu/steady_150_mixed_state.npz --hours 720 --snap-hours 12 \
    --stop-balance 0.01 --max-wall-s 7800 --command --out results/gpu/steady_75_mixed.json > logs/steady75.log 2>&1
echo "exit $?" >> logs/steady75.log
kill $MON
echo done > logs/BATCH_DONE
