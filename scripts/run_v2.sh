#!/usr/bin/env bash
# Train one v2 (steerable grasp) variant in the background.
#   scripts/run_v2.sh <tag> <gpu> <seed> [VAR=value ...]
# Base settings match g1_base plus the v2 set/grip stage (C); extra VAR=value pairs override them.
set -euo pipefail
tag=$1; gpu=$2; seed=$3; shift 3
export TPG_V2=1 TPG_FINGER_SCALE=1 TPG_HOLD_WEIGHT=5 TPG_LIFT_DELAY=0.4 TPG_GRASP_REF=1 TPG_ITERS=1500 \
  TPG_SAVE_INTERVAL=250 TPG_HANDOFF=reach_v1_fingers_bal.npz TPG_GRIP_CMD=1 TPG_GRIP_TRACK_WEIGHT=2
for kv in "$@"; do export "$kv"; done
export CUDA_VISIBLE_DEVICES=$gpu OMP_NUM_THREADS=1
mkdir -p logs
env | grep -E '^TPG_' | sort > "logs/v2_${tag}.env"
nohup "$HOME/.local/bin/uv" run train Tpg-Grasp2-XArm6-Wuji --env.scene.num-envs 1024 --agent.seed "$seed" \
  --agent.run-name "$tag" > "logs/v2_${tag}.log" 2>&1 &
echo "$tag pid $!"
