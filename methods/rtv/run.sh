#!/usr/bin/env bash
# RTV in every setting of the paper (GPU), with its un-intervened reference base_hf (also INCLINE (hidden)'s): for each
# model, base_hf on every evaluation dataset; for each training dataset, the dev selection of the configuration
# (Table 16), then the test runs in-domain (Table 3; App. B: Tables 19, 20), on MMMLU after BMLAMA and XCSQA (Figure 1,
# Table 21) and on GEOMLAMA (Figure 2). Ends with Table 16. Needs the data of step 0.
# BMLAMA is scored on its cloze texts (also for fitting the vectors and choosing the configuration), and GEOMLAMA
# prompts that start with the mask get no vectors. LEGACY=1 reproduces the submitted paper (use a separate
# RESULTS_DIR): BMLAMA prompt + answer texts, vectors at the first token of prompts that start with the mask.
#   bash methods/rtv/run.sh
#   MODELS="qwen" DATASETS="xcsqa" bash methods/rtv/run.sh
set -euo pipefail
cd "$(dirname "$0")/../.."
DATA_DIR=${DATA_DIR:-data}
RESULTS_DIR=${RESULTS_DIR:-results}
CACHE_DIR=${CACHE_DIR:-cache}
MODELS=${MODELS:-"qwen gemma aya"}
DATASETS=${DATASETS:-"bmlama mmmlu xcsqa"}
FLAGS=(--data_dir "$DATA_DIR" --results_dir "$RESULTS_DIR" --cache_dir "$CACHE_DIR")
if [[ "${LEGACY:-0}" == 1 ]]; then FLAGS+=(--legacy); fi
rtv() { python methods/rtv/rtv.py "$@" "${FLAGS[@]}"; }

for model in $MODELS; do
    for ds in $DATASETS mmmlu geomlama; do  # existing results are skipped
        rtv base --model "$model" --dataset "$ds"
    done
    for ds in $DATASETS; do
        rtv sweep --model "$model" --dataset "$ds"
        rtv test --model "$model" --dataset "$ds"
        if [[ "$ds" != mmmlu ]]; then rtv test --model "$model" --dataset "$ds" --eval_dataset mmmlu; fi
        rtv test --model "$model" --dataset "$ds" --eval_dataset geomlama
    done
done
python methods/rtv/table16.py --results_dir "$RESULTS_DIR"
