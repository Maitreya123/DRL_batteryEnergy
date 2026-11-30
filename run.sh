#!/usr/bin/env bash
# One-command runner for the project.
#
#   ./run.sh          quick demo: setup, data, baselines, short PPO + PPO-Lag training, test-year scores
#                     (4.5 min on a 16-core desktop from a fresh clone; roughly 10 min on a laptop)
#   ./run.sh full     main configuration from the report: 3M steps per agent, one seed (roughly 10x the quick run)
#   ./run.sh test     unit tests
#
# Needs uv (https://docs.astral.sh/uv/). uv installs Python 3.11 and the pinned dependencies itself.
set -euo pipefail
cd "$(dirname "$0")"

MODE="${1:-quick}"
PY=.venv/bin/python
# Small networks train faster on CPU, one thread per process.
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=

export PATH="$PATH:$HOME/.local/bin:$HOME/.cargo/bin"   # where the uv installer puts it
command -v uv >/dev/null || { echo "uv not found: install it from https://docs.astral.sh/uv/"; exit 1; }

if [ "$MODE" = "test" ]; then
    uv sync --python 3.11 --managed-python --group dev
    $PY -m pytest tests
    exit 0
fi

echo "== 1/4 Installing dependencies"
uv sync --python 3.11 --managed-python

echo "== 2/4 Downloading and processing data (ERCOT prices, ResStock load, Austin weather -> PV)"
[ -d data/processed ] && [ -n "$(ls -A data/processed 2>/dev/null)" ] || $PY scripts/download_data.py

echo "== 3/4 Baselines on the test year (no battery, rule, perfect-foresight oracle)"
$PY scripts/check_baselines.py

C="--n-envs 4 --lr 3e-4 --net 64 --battery-reward --linear-actions --log-std-init -1 --gamma 1.0"
case "$MODE" in
    quick)
        echo "== 4/4 Training PPO and PPO-Lag (short demo runs; numbers will be below the report's)"
        C="$C --steps 300000 --eval-every 50000"
        $PY -m battery_rl.train --algo ppo $C --seed 0 --name demo_ppo
        $PY -m battery_rl.train --algo ppo-lag --efc-budget 0.75 --lambda-start 100000 $C --seed 0 --name demo_ppolag
        RUNS="--group PPO demo_ppo --group PPO-Lag(0.75) demo_ppolag" ;;
    full)
        echo "== 4/4 Training PPO and PPO-Lag (report configuration, 3M steps each, run in parallel)"
        C="$C --steps 3000000 --eval-every 250000"
        $PY -m battery_rl.train --algo ppo $C --seed 0 --name ppo_s0 &
        $PY -m battery_rl.train --algo ppo-lag --efc-budget 0.75 $C --seed 0 --name ppolag_b0.75_s0 &
        wait
        RUNS="--group PPO ppo_s0 --group PPO-Lag(0.75) ppolag_b0.75_s0" ;;
    *)
        echo "usage: ./run.sh [quick|full|test]"; exit 1 ;;
esac

echo "== Test-year results (savings vs. no battery, share of oracle, cycles/day)"
$PY scripts/report.py $RUNS
