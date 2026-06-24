#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

PHASE1_ROOT="${PHASE1_ROOT:-$ROOT_DIR/out/label_agnostic_benchmark}"
OUTPUT_ROOT="${OUTPUT_ROOT:-$ROOT_DIR/out/label_agnostic_benchmark_phase2}"
SHARED_DIR="$OUTPUT_ROOT/shared"
PHASE1_SHARED="$PHASE1_ROOT/shared"
CHECKPOINT="$PHASE1_SHARED/pretrain_model.pt"
TEACHER="$PHASE1_SHARED/teacher_artifacts.npz"
TRIPLETS="$PHASE1_SHARED/eval_triplets.npz"
CENTROIDS="$PHASE1_SHARED/centroids_seed0.pkl"
PHASE2_ARTIFACTS="$SHARED_DIR/teacher_artifacts_phase2.npz"
ANCHOR_DIAGNOSTICS="$SHARED_DIR/anchor_diagnostics.json"
FORCE="${FORCE:-0}"

for required in "$CHECKPOINT" "$TEACHER" "$TRIPLETS" "$CENTROIDS"; do
  [[ -f "$required" ]] || { echo "Missing phase-1 artifact: $required" >&2; exit 1; }
done
mkdir -p "$SHARED_DIR"

python scripts/prepare_phase2_artifacts.py \
  --phase1-artifacts "$TEACHER" \
  --output "$PHASE2_ARTIFACTS" \
  --diagnostics "$ANCHOR_DIAGNOSTICS" \
  --seed 0

run_trial() {
  local objective="$1"
  local run_dir="$OUTPUT_ROOT/$objective"
  local final_path="$run_dir/saturn_results/final_adata.h5ad"
  if [[ -e "$final_path" && "$FORCE" != "1" ]]; then
    echo "Refusing to overwrite completed trial: $run_dir (set FORCE=1 to rerun)" >&2
    exit 1
  fi
  mkdir -p "$run_dir"
  WORK_DIR="$run_dir" \
  CENTROIDS_INIT_PATH="$CENTROIDS" \
  PRETRAIN=false \
  PRETRAIN_MODEL_PATH="$CHECKPOINT" \
  METRIC_MODEL_PATH="$run_dir/saturn_results/final_model.pt" \
  FINETUNE_OBJECTIVE="$objective" \
  TEACHER_ARTIFACTS_PATH="$TEACHER" \
  PHASE2_ARTIFACTS_PATH="$PHASE2_ARTIFACTS" \
  ANCHOR_DIAGNOSTICS_PATH="$ANCHOR_DIAGNOSTICS" \
  POLLING_FREQ=5 \
  METRIC_EPOCHS=20 \
  SEED=0 \
  DEVICE=cuda \
  DEVICE_NUM="${DEVICE_NUM:-0}" \
  bash scripts/run_saturn_tiny_benchmark.sh 2>&1 | tee "$run_dir/run.log"

  python scripts/evaluate_label_agnostic_run.py \
    --run-dir "$run_dir" \
    --teacher-artifacts "$TEACHER" \
    --eval-triplets "$TRIPLETS" \
    --final-epoch 20
}

for objective in bridge_frozen bridge_mmd low_mass_ot fused_gw anchor_curriculum; do
  run_trial "$objective"
done

python scripts/replay_phase2_diagnostics.py \
  --phase1-root "$PHASE1_ROOT" \
  --phase2-root "$OUTPUT_ROOT" \
  --phase1-artifacts "$TEACHER" \
  --phase2-artifacts "$PHASE2_ARTIFACTS"

python scripts/audit_phase2_benchmark.py \
  --phase1-root "$PHASE1_ROOT" \
  --phase2-root "$OUTPUT_ROOT" \
  --skip-notebook

python scripts/append_phase2_notebook.py \
  --notebook notebooks/label_agnostic_benchmark.ipynb \
  --phase1-root "$PHASE1_ROOT" \
  --phase2-root "$OUTPUT_ROOT" \
  --audit-output "$OUTPUT_ROOT/notebook_append_audit.json"

python scripts/audit_phase2_benchmark.py \
  --phase1-root "$PHASE1_ROOT" \
  --phase2-root "$OUTPUT_ROOT"

echo "Completed exactly five phase-2 trials in $OUTPUT_ROOT"
