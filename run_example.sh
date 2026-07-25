#!/bin/bash
# ===========================================================================
# PG-LLMs example experiment script
# ===========================================================================
#
# Usage:
#   export API_KEY="your-api-key"
#   bash scripts/run_example.sh
#
# Edit the variables below to change model, dataset, or experiment settings.
# ===========================================================================

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$SCRIPT_DIR"
cd "$PROJECT_ROOT"

# --- Configuration ---
MODEL_NAME="deepseek-chat"
API_KEY="${API_KEY:-YOUR_API_KEY}"
API_PROVIDER="deepseek_platform"
BASE_URL=""                                    # Leave empty unless using custom endpoint

DATASET_KEY="simulated"                        # simulated, measured, car_measured
SNR_DB=""                                      # Leave empty for clean data, e.g. "0" for 0dB
SC_METHOD="lista"                              # ista, lista, peak
COT_MODE="physics"                             # physics, standard

N_WAY=3
K_SHOT=1
Q_SHOT=1
NUM_TASKS=50
CONSISTENCY_PATHS=3

EXP_TAG="PGLLMs_${DATASET_KEY}"
RESULTS_DIR="results/${EXP_TAG}"
mkdir -p "$RESULTS_DIR"

echo "============================================================"
echo " PG-LLMs Experiment"
echo " Dataset: ${DATASET_KEY} | SC: ${SC_METHOD} | CoT: ${COT_MODE}"
echo " FSL: ${N_WAY}-way ${K_SHOT}-shot ${NUM_TASKS} tasks"
echo " Results: ${RESULTS_DIR}"
echo "============================================================"

python pgllms/experiment.py \
  --model_name "$MODEL_NAME" \
  --api_key "$API_KEY" \
  --api_provider "$API_PROVIDER" \
  $([ -n "$BASE_URL" ] && echo "--base_url $BASE_URL") \
  --dataset_key "$DATASET_KEY" \
  $([ -n "$SNR_DB" ] && echo "--snr_db $SNR_DB") \
  --sc_method "$SC_METHOD" \
  --cot_mode "$COT_MODE" \
  --n_way "$N_WAY" \
  --k_shot_support "$K_SHOT" \
  --q_shot_query "$Q_SHOT" \
  --num_fsl_tasks "$NUM_TASKS" \
  --num_consistency_paths "$CONSISTENCY_PATHS" \
  --experiment_tag "$EXP_TAG" \
  --output_csv_llm "${RESULTS_DIR}/results_summary.csv" \
  --results_base_dir "$RESULTS_DIR"

echo ""
echo "Done. Results saved to ${RESULTS_DIR}/"
