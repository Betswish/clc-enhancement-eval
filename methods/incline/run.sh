#!/usr/bin/env bash
# INCLINE (FFN) and INCLINE (hidden) in every setting of the paper (GPU): for each model and training dataset, fit the
# en-X alignment matrices and evaluate the target languages in-domain (Table 3; App. B: Table 19), on MMMLU after
# BMLAMA and XCSQA (Figure 1, Table 21) and on GEOMLAMA (Figure 2) at sigma 0.1. INCLINE (FFN) also runs at sigma 0,
# the reference it is compared with, in every setting; INCLINE (hidden) is compared with base_hf, scored here with
# methods/rtv/rtv.py. Needs the data of step 0.
# By default no variant intervenes on GEOMLAMA prompts that start with the mask (no token precedes the answer).
# LEGACY=1 reproduces the submitted paper (use a separate RESULTS_DIR): BMLAMA scored on the prompt + answer texts,
# both variants intervening on the first token of GEOMLAMA prompts that start with the mask, and INCLINE (FFN) at
# sigma 0 on GEOMLAMA only (elsewhere the paper compares it with the vLLM base model of experiments/1_in_domain).
#   bash methods/incline/run.sh
#   MODELS="qwen" DATASETS="bmlama" LEGACY=1 RESULTS_DIR=results_legacy bash methods/incline/run.sh
set -euo pipefail
cd "$(dirname "$0")/../.."
DATA_DIR=${DATA_DIR:-data}
RESULTS_DIR=${RESULTS_DIR:-results}
CACHE_DIR=${CACHE_DIR:-cache}
MODELS=${MODELS:-"qwen gemma aya"}
DATASETS=${DATASETS:-"bmlama mmmlu xcsqa"}
FLAGS=(--data_dir "$DATA_DIR" --results_dir "$RESULTS_DIR")
if [[ "${LEGACY:-0}" == 1 ]]; then FLAGS+=(--legacy); fi
ffn() { python methods/incline/ffn.py --cache_dir "$CACHE_DIR" "${FLAGS[@]}" "$@"; }

for model in $MODELS; do
    for ds in $DATASETS mmmlu geomlama; do  # un-intervened reference of INCLINE (hidden); existing results are skipped
        python methods/rtv/rtv.py base --model "$model" --dataset "$ds" "${FLAGS[@]}"
    done
    for ds in $DATASETS; do
        if [[ "${LEGACY:-0}" == 1 ]]; then
            ffn --model "$model" --train_dataset "$ds"
            ffn --model "$model" --train_dataset "$ds" --datasets geomlama --sigmas 0
        else
            ffn --model "$model" --train_dataset "$ds" --sigmas 0.1 0
        fi
        python methods/incline/hidden.py --model "$model" --train_dataset "$ds" "${FLAGS[@]}"
    done
done
