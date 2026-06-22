#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

OUTPUT_ROOT="${OUTPUT_ROOT:-out/label_agnostic_benchmark}"
mkdir -p "$OUTPUT_ROOT"
OUTPUT_ROOT="$(cd "$OUTPUT_ROOT" && pwd)"
SHARED_DIR="$OUTPUT_ROOT/shared"
PRETRAIN_MODEL_PATH="$SHARED_DIR/pretrain_model.pt"
TEACHER_ARTIFACTS_PATH="$SHARED_DIR/teacher_artifacts.npz"
EVAL_TRIPLETS_PATH="$SHARED_DIR/eval_triplets.npz"
CENTROIDS_INIT_PATH="$SHARED_DIR/centroids_seed0.pkl"
METRIC_EPOCHS="${METRIC_EPOCHS:-20}"
FORCE="${FORCE:-0}"

mkdir -p "$SHARED_DIR"

run_training() {
  local run_name="$1"
  local objective="$2"
  local pretrain="$3"
  local run_dir="$OUTPUT_ROOT/$run_name"
  local final_path="$run_dir/saturn_results/final_adata.h5ad"
  if [[ -e "$final_path" && "$FORCE" != "1" ]]; then
    echo "Refusing to overwrite completed run: $run_dir (set FORCE=1 to rerun)" >&2
    return 1
  fi
  mkdir -p "$run_dir"
  WORK_DIR="$run_dir" \
  CENTROIDS_INIT_PATH="$CENTROIDS_INIT_PATH" \
  PRETRAIN="$pretrain" \
  PRETRAIN_MODEL_PATH="$PRETRAIN_MODEL_PATH" \
  METRIC_MODEL_PATH="$run_dir/saturn_results/final_model.pt" \
  FINETUNE_OBJECTIVE="$objective" \
  TEACHER_ARTIFACTS_PATH="${TEACHER_ARTIFACTS_PATH_IF_NEEDED:-}" \
  POLLING_FREQ=5 \
  METRIC_EPOCHS="$METRIC_EPOCHS" \
  SEED=0 \
  DEVICE=cuda \
  DEVICE_NUM="${DEVICE_NUM:-0}" \
  bash scripts/run_saturn_tiny_benchmark.sh 2>&1 | tee "$run_dir/run.log"
}

unset TEACHER_ARTIFACTS_PATH_IF_NEEDED
run_training baseline labeled true

python scripts/prepare_label_agnostic_artifacts.py \
  --pretrain-adata "$OUTPUT_ROOT/baseline/saturn_results/adata_pretrain.h5ad" \
  --teacher-artifacts "$TEACHER_ARTIFACTS_PATH" \
  --eval-triplets "$EVAL_TRIPLETS_PATH" \
  --neighbor-k 15 \
  --temperature 0.1 \
  --seed 0

python scripts/evaluate_label_agnostic_run.py \
  --run-dir "$OUTPUT_ROOT/baseline" \
  --teacher-artifacts "$TEACHER_ARTIFACTS_PATH" \
  --eval-triplets "$EVAL_TRIPLETS_PATH" \
  --final-epoch "$METRIC_EPOCHS"

export TEACHER_ARTIFACTS_PATH_IF_NEEDED="$TEACHER_ARTIFACTS_PATH"
for specification in \
  "online_mnn:online_mnn" \
  "frozen_neighbors:frozen_neighbors" \
  "mmd:mmd" \
  "partial_ot:partial_ot" \
  "adversarial:adversarial"
do
  run_name="${specification%%:*}"
  objective="${specification##*:}"
  run_training "$run_name" "$objective" false
  python scripts/evaluate_label_agnostic_run.py \
    --run-dir "$OUTPUT_ROOT/$run_name" \
    --teacher-artifacts "$TEACHER_ARTIFACTS_PATH" \
    --eval-triplets "$EVAL_TRIPLETS_PATH" \
    --final-epoch "$METRIC_EPOCHS"
done

LABEL_AGNOSTIC_OUTPUT_ROOT="$OUTPUT_ROOT" \
  jupyter nbconvert \
    --to notebook \
    --execute notebooks/label_agnostic_benchmark.ipynb \
    --inplace \
    --ExecutePreprocessor.timeout=-1

echo "Completed baseline plus five label-free trials in $OUTPUT_ROOT"
