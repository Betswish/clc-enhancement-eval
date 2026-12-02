#!/usr/bin/env bash
# Sec. 4.2 (Figure 1, Table 5) and App. B (Tables 18, 21): models post-trained on BMLAMA or XCSQA, evaluated on MMMLU
# with letter answers (as in-domain) and with option-text answers. Scoring needs a GPU (vLLM); the tables and the
# figure run on a CPU. Needs the data of step 0 and the in-domain base results of step 1 (results/mmmlu/<model>/base).
# Bilingual en-X checkpoints are evaluated on the languages shared by both datasets (clc.config.TRANSFER_TARGETS),
# loaded from CKPT_DIR if trained locally, else from the Hugging Face Hub.
# INCLINE (FFN), INCLINE (hidden) and RTV come from methods/incline/run.sh and methods/rtv/run.sh, which also cover
# these settings (fitted on the source dataset, evaluated on MMMLU):
# results/<source>_mmmlu/<model>/{incline_ffn_bi,incline_ffn_bi_sigma0,incline_hidden_bi}/en-<x>/<x>.json,
# .../rtv_joint/<lang>.json and the reference results/mmmlu/<model>/base_hf. Until they have run, their rows show "--"
# (and figure1.py stops). LEGACY=1: the tables compare INCLINE (FFN) as the submitted paper (methods/incline/run.sh).
#   bash experiments/2_cross_domain/run.sh
#   MODELS="qwen" SOURCES="xcsqa" bash experiments/2_cross_domain/run.sh
set -euo pipefail
cd "$(dirname "$0")/../.."
DATA_DIR=${DATA_DIR:-data}
RESULTS_DIR=${RESULTS_DIR:-results}
CKPT_DIR=${CKPT_DIR:-checkpoints}
MODELS=${MODELS:-"qwen gemma aya"}
SOURCES=${SOURCES:-"bmlama xcsqa"}
TABLE_FLAGS=(--results_dir "$RESULTS_DIR")
if [[ "${LEGACY:-0}" == 1 ]]; then TABLE_FLAGS+=(--legacy); fi

common=(--data_dir "$DATA_DIR" --results_dir "$RESULTS_DIR" --checkpoints_dir "$CKPT_DIR")
letter() { python experiments/1_in_domain/evaluate.py "${common[@]}" "$@"; }  # option letters (as in-domain)
text() { python experiments/2_cross_domain/evaluate_text.py "${common[@]}" "$@"; }  # option texts

for model in $MODELS; do
    letter --dataset mmmlu --model "$model"  # base model (skipped if step 1 has scored it)
    text --model "$model"
    for src in $SOURCES; do
        targets=$(python -c "from clc.config import TRANSFER_TARGETS; print(*TRANSFER_TARGETS['mmmlu']['$src'])")
        for x in $targets; do
            for method in mapo_bi lidr_bi dco_bi; do
                letter --dataset mmmlu --train_dataset "$src" --model "$model" --method "$method" --target "$x"
                text --train_dataset "$src" --model "$model" --method "$method" --target "$x"
            done
        done
    done
done

python experiments/2_cross_domain/tables.py "${TABLE_FLAGS[@]}"
python experiments/2_cross_domain/figure1.py "${TABLE_FLAGS[@]}"
