#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

export PYTHONHASHSEED="${PYTHONHASHSEED:-0}"

SEED="${SEED:-0}"
DEVICE="${DEVICE:-cuda}"
DEVICE_NUM="${DEVICE_NUM:-0}"

IN_DATA="${IN_DATA:-data/saturn_run_tiny.csv}"
WORK_DIR="${WORK_DIR:-out/saturn_tiny_benchmark/}"
CENTROIDS_INIT_PATH="${CENTROIDS_INIT_PATH:-out/saturn_tiny_benchmark_centroids_seed${SEED}.pkl}"

HV_GENES="${HV_GENES:-2000}"
NUM_MACROGENES="${NUM_MACROGENES:-200}"
MODEL_DIM="${MODEL_DIM:-256}"
HIDDEN_DIM="${HIDDEN_DIM:-256}"

PRETRAIN_EPOCHS="${PRETRAIN_EPOCHS:-20}"
METRIC_EPOCHS="${METRIC_EPOCHS:-20}"
PRETRAIN_BATCH_SIZE="${PRETRAIN_BATCH_SIZE:-512}"
METRIC_BATCH_SIZE="${METRIC_BATCH_SIZE:-512}"

PRETRAIN_LR="${PRETRAIN_LR:-0.0005}"
METRIC_LR="${METRIC_LR:-0.001}"
PRETRAIN="${PRETRAIN:-true}"
PRETRAIN_MODEL_PATH="${PRETRAIN_MODEL_PATH:-}"
METRIC_MODEL_PATH="${METRIC_MODEL_PATH:-}"
FINETUNE_OBJECTIVE="${FINETUNE_OBJECTIVE:-labeled}"
TEACHER_ARTIFACTS_PATH="${TEACHER_ARTIFACTS_PATH:-}"
PHASE2_ARTIFACTS_PATH="${PHASE2_ARTIFACTS_PATH:-}"
ANCHOR_DIAGNOSTICS_PATH="${ANCHOR_DIAGNOSTICS_PATH:-}"
POLLING_FREQ="${POLLING_FREQ:-5}"
TOPOLOGY_WEIGHT="${TOPOLOGY_WEIGHT:-0.1}"
TOPOLOGY_TEMPERATURE="${TOPOLOGY_TEMPERATURE:-0.1}"
OT_EPSILON="${OT_EPSILON:-0.05}"
OT_MASS="${OT_MASS:-0.8}"
OT_ITERATIONS="${OT_ITERATIONS:-50}"
ADVERSARIAL_MAX_WEIGHT="${ADVERSARIAL_MAX_WEIGHT:-0.1}"
PE_SIM_PENALTY="${PE_SIM_PENALTY:-0.2}"
L1_PENALTY="${L1_PENALTY:-0.0}"
CENTROID_SCORE_FUNC="${CENTROID_SCORE_FUNC:-default}"

mkdir -p "$WORK_DIR" "$(dirname "$CENTROIDS_INIT_PATH")"

COMMAND=(python fabio-saturn/train-saturn.py \
  --in_data "$IN_DATA" \
  --work_dir "$WORK_DIR" \
  --device "$DEVICE" \
  --device_num "$DEVICE_NUM" \
  --seed "$SEED" \
  --ref_label_col cellType \
  --hv_genes "$HV_GENES" \
  --num_macrogenes "$NUM_MACROGENES" \
  --model_dim "$MODEL_DIM" \
  --hidden_dim "$HIDDEN_DIM" \
  --pretrain_epochs "$PRETRAIN_EPOCHS" \
  --pretrain "$PRETRAIN" \
  --epochs "$METRIC_EPOCHS" \
  --pretrain_batch_size "$PRETRAIN_BATCH_SIZE" \
  --batch_size "$METRIC_BATCH_SIZE" \
  --pretrain_lr "$PRETRAIN_LR" \
  --metric_lr "$METRIC_LR" \
  --finetune_objective "$FINETUNE_OBJECTIVE" \
  --polling_freq "$POLLING_FREQ" \
  --topology_weight "$TOPOLOGY_WEIGHT" \
  --topology_temperature "$TOPOLOGY_TEMPERATURE" \
  --ot_epsilon "$OT_EPSILON" \
  --ot_mass "$OT_MASS" \
  --ot_iterations "$OT_ITERATIONS" \
  --adversarial_max_weight "$ADVERSARIAL_MAX_WEIGHT" \
  --embedding_model ESM1b \
  --centroid_score_func "$CENTROID_SCORE_FUNC" \
  --centroids_init_path "$CENTROIDS_INIT_PATH" \
  --pe_sim_penalty "$PE_SIM_PENALTY" \
  --l1_penalty "$L1_PENALTY")

if [[ -n "$PRETRAIN_MODEL_PATH" ]]; then
  COMMAND+=(--pretrain_model_path "$PRETRAIN_MODEL_PATH")
fi
if [[ -n "$METRIC_MODEL_PATH" ]]; then
  COMMAND+=(--metric_model_path "$METRIC_MODEL_PATH")
fi
if [[ -n "$TEACHER_ARTIFACTS_PATH" ]]; then
  COMMAND+=(--teacher_artifacts_path "$TEACHER_ARTIFACTS_PATH")
fi
if [[ -n "$PHASE2_ARTIFACTS_PATH" ]]; then
  COMMAND+=(--phase2_artifacts_path "$PHASE2_ARTIFACTS_PATH")
fi
if [[ -n "$ANCHOR_DIAGNOSTICS_PATH" ]]; then
  COMMAND+=(--anchor_diagnostics_path "$ANCHOR_DIAGNOSTICS_PATH")
fi

"${COMMAND[@]}"
