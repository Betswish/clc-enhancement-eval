#!/usr/bin/env bash
# Sec. 4.1 (Table 3) and App. B (Tables 19, 20): score the base models and the paper's post-trained checkpoints on the
# in-domain test splits (GPU, vLLM), then print the tables (CPU). Needs the data of step 0. Checkpoints are loaded
# from CKPT_DIR if trained locally (train.sh), else from the Hugging Face Hub.
# INCLINE (FFN), INCLINE (hidden) and RTV have their own scorers (methods/incline/run.sh, methods/rtv/run.sh) that
# write into the same result layout, including their un-intervened references (base_hf; INCLINE (FFN) at sigma 0);
# until they have run, their rows show "--". LEGACY=1: the tables compare INCLINE (FFN) as the submitted paper.
#   bash experiments/1_in_domain/run.sh
#   MODELS="qwen" DATASETS="bmlama" bash experiments/1_in_domain/run.sh
set -euo pipefail
cd "$(dirname "$0")/../.."
DATA_DIR=${DATA_DIR:-data}
RESULTS_DIR=${RESULTS_DIR:-results}
CKPT_DIR=${CKPT_DIR:-checkpoints}
MODELS=${MODELS:-"qwen gemma aya"}
DATASETS=${DATASETS:-"bmlama mmmlu xcsqa"}
TABLE_FLAGS=(--results_dir "$RESULTS_DIR" --data_dir "$DATA_DIR")
if [[ "${LEGACY:-0}" == 1 ]]; then TABLE_FLAGS+=(--legacy); fi

evaluate() {
    python experiments/1_in_domain/evaluate.py --data_dir "$DATA_DIR" --results_dir "$RESULTS_DIR" \
        --checkpoints_dir "$CKPT_DIR" "$@"
}

for ds in $DATASETS; do
    targets=$(python -c "from clc.config import DATASETS; print(*DATASETS['$ds'].langs[1:])")
    for model in $MODELS; do
        evaluate --dataset "$ds" --model "$model"  # base model
        for method in calm_joint mapo_joint lidr_joint dco_joint; do
            evaluate --dataset "$ds" --model "$model" --method "$method"
        done
        for x in $targets; do
            for method in mapo_bi lidr_bi dco_bi; do
                evaluate --dataset "$ds" --model "$model" --method "$method" --target "$x"
            done
        done
    done
done

python experiments/1_in_domain/tables.py "${TABLE_FLAGS[@]}"
