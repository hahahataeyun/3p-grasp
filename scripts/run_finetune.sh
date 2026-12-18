#!/usr/bin/env bash
# Fine-tune a trained policy (default: g1_base_s1, model_999) and evaluate its checkpoints.
#   scripts/run_finetune.sh <tag> <gpu> <seed> [VAR=value ...]
# Extra VAR=value pairs are exported for both training and evaluation (TPG_CLUTTER, TPG_CLUTTER_FRAC, TPG_NB_PENALTY,
# TPG_ITERS, ...). The base run's own settings (g1_base: TPG_HANDOFF=reach_v1.npz TPG_FINGER_SCALE=1
# TPG_HOLD_WEIGHT=5 TPG_LIFT_DELAY=0.4, plus TPG_GRASP_REF=1) are set here unless given.
# Evaluations, every EVAL_EVERY-th saved checkpoint and the last: the single-object pre-grasps (clean) and each held-out
# clutter set in TESTS ("label=file,..."; neighbours in place).
set -euo pipefail
tag=$1; gpu=$2; seed=$3; shift 3
export TPG_HANDOFF=reach_v1.npz TPG_FINGER_SCALE=1 TPG_HOLD_WEIGHT=5 TPG_LIFT_DELAY=0.4 TPG_GRASP_REF=1 TPG_ITERS=300
for kv in "$@"; do export "$kv"; done
export CUDA_VISIBLE_DEVICES=$gpu OMP_NUM_THREADS=1
BASE_RUN=${BASE_RUN:-2026-12-08_22-00-57_g1_base_s1}
BASE_CKPT=${BASE_CKPT:-model_999.pt}
TEST=${TEST:-clutter_v2_test.npz}
UV=${UV:-$HOME/.local/bin/uv}
mkdir -p logs outputs/finetune
$UV run train Tpg-Grasp-XArm6-Wuji --env.scene.num-envs 1024 --agent.seed "$seed" --agent.run-name "$tag" \
  --agent.resume True --agent.load-run "$BASE_RUN" --agent.load-checkpoint "$BASE_CKPT" > "logs/ft_${tag}.log" 2>&1
run=$(ls -d logs/rsl_rl/tpg_grasp/*_"${tag}"/ | tail -1)
# Every EVAL_EVERY-th checkpoint by iteration, and the last one.
all=$(ls "$run"model_*.pt | sed 's/.*model_\([0-9]*\)\.pt/\1/' | sort -n)
pick=$( (echo "$all" | awk -v e="${EVAL_EVERY:-2}" 'NR % e == 0'; echo "$all" | tail -1) | sort -nu)
# Held-out sets: TESTS="label=file,label=file"; default the single clutter test file.
TESTS=${TESTS:-pile=$TEST}
for it in $pick; do
  ckpt="${run}model_${it}.pt"
  (unset TPG_CLUTTER; $UV run python -m tpg.eval.grasp_eval --checkpoint "$ckpt" --num-envs 1040 --episodes-per-env 2 \
    --out "outputs/finetune/${tag}_${it}_clean.json" > "logs/ft_${tag}_eval_${it}_clean.log" 2>&1) || true
  for lt in ${TESTS//,/ }; do
    label=${lt%%=*}; file=${lt#*=}
    TPG_CLUTTER=$file TPG_CLUTTER_FRAC=1.0 $UV run python -m tpg.eval.grasp_eval --checkpoint "$ckpt" --num-envs 960 \
      --episodes-per-env 2 --out "outputs/finetune/${tag}_${it}_${label}.json" > "logs/ft_${tag}_eval_${it}_${label}.log" 2>&1 || true
  done
done
echo done > "outputs/finetune/${tag}.done"
