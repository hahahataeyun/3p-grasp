#!/usr/bin/env bash
# Wait for a v2 training run to end, then evaluate its last checkpoint and render it.
#   scripts/after_v2.sh <tag> <gpu> <train_pid>
# Evaluations (outputs/v2/<tag>_<set>.json + _eps.npz): "base" = reach_v1.npz (thumb/index/middle only, the gate
# against g1_base), "sets" = reach_v1_fingers.npz (all derived rows, per-set rates from the episode file), and with
# clutter training "pile" = clutter_r2_test.npz. Renders: orange, one video per finger set (outputs/videos/v2/).
set -uo pipefail
tag=$1; gpu=$2; pid=$3
cd "$HOME/3point-grasp"
while kill -0 "$pid" 2>/dev/null; do sleep 60; done
mkdir -p outputs/v2 outputs/videos/v2
set -a; source "logs/v2_${tag}.env"; set +a
export CUDA_VISIBLE_DEVICES=$gpu OMP_NUM_THREADS=1 MUJOCO_GL=egl
UV=$HOME/.local/bin/uv
run=$(ls -d logs/rsl_rl/tpg_grasp2/*_"${tag}"/ | tail -1)
ckpt=$(ls "$run"model_*.pt | sort -V | tail -1)
[ -n "$ckpt" ] || { echo "no checkpoint" > "outputs/v2/${tag}.done"; exit 1; }
ev() {  # <label> [VAR=value ...]
  local label=$1; shift
  env "$@" $UV run python -m tpg.eval.grasp_eval --checkpoint "$ckpt" --num-envs 1040 --episodes-per-env 2 \
    --out "outputs/v2/${tag}_${label}.json" --episodes-out "outputs/v2/${tag}_${label}_eps.npz" \
    > "logs/v2_${tag}_eval_${label}.log" 2>&1 || echo "eval $label failed" >> "outputs/v2/${tag}.errors"
}
ev base TPG_HANDOFF=reach_v1.npz TPG_CLUTTER=
ev sets TPG_HANDOFF=reach_v1_fingers.npz TPG_CLUTTER=
[ -n "${TPG_CLUTTER:-}" ] && ev pile TPG_CLUTTER=clutter_r2_test.npz TPG_CLUTTER_FRAC=1.0
for s in 123 134 125 145; do
  h=v2_only_$s.npz; [ $s = 123 ] && h=reach_v1.npz
  env TPG_HANDOFF=$h TPG_CLUTTER= timeout 1800 $UV run python scripts/render_rollouts.py --object orange \
    --checkpoint "$ckpt" --episodes 6 --seed 3 --world-cam --distance 1.0 --elevation -25 --held-banner \
    --frame-skip 4 --fps 25 --tag "${tag} ${s}" --out "outputs/videos/v2/${tag}_${s}_orange.mp4" \
    > "logs/v2_${tag}_render_${s}.log" 2>&1 || echo "render $s failed" >> "outputs/v2/${tag}.errors"
done
echo "$ckpt" > "outputs/v2/${tag}.done"
