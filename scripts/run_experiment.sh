#!/usr/bin/env bash
# Train one PPO run and evaluate its checkpoints per object.
#   scripts/run_experiment.sh <tag> <gpu> <seed> [VAR=value ...]
# Extra VAR=value pairs are exported (TPG_HOLD_WEIGHT, TPG_FINGER_SCALE, TPG_ARM_SCALE,
# TPG_INIT_STD, TPG_ITERS, TPG_VENDOR_HAND, TPG_FINGER_LEAD) and apply to both training and evaluation.
set -euo pipefail
tag=$1; gpu=$2; seed=$3; shift 3
for kv in "$@"; do export "$kv"; done
export CUDA_VISIBLE_DEVICES=$gpu
UV=${UV:-$HOME/.local/bin/uv}
mkdir -p logs outputs/exp
$UV run train Tpg-Grasp-XArm6-Wuji --env.scene.num-envs 1024 --agent.seed "$seed" \
  --agent.run-name "$tag" > "logs/exp_${tag}.log" 2>&1
run=$(ls -d logs/rsl_rl/tpg_grasp/*_"${tag}"/ | tail -1)
for it in ${EVAL_ITS:-150 250 350 499}; do
  ckpt="${run}model_${it}.pt"
  [ -f "$ckpt" ] || continue
  $UV run python -m tpg.eval.grasp_eval --checkpoint "$ckpt" --num-envs 1040 --episodes-per-env 3 \
    --out "outputs/exp/${tag}_${it}.json" > "logs/exp_${tag}_eval_${it}.log" 2>&1
done
echo done > "outputs/exp/${tag}.done"
