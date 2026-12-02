#!/usr/bin/env bash
# Sec. 5.1 (Figure 2, Tables 6, 7) and App. B (Table 22): models post-trained on BMLAMA, MMMLU or XCSQA, evaluated on
# GEOMLAMA (each language asks about its own country, country not named) and on the language x country grid (country
# named, all five countries). Scoring needs a GPU (vLLM); the tables and the figure run on a CPU. Needs the data of
# step 0. Bilingual en-X checkpoints are evaluated on the target languages shared with GEOMLAMA
# (clc.config.TRANSFER_TARGETS), loaded from CKPT_DIR if trained locally, else from the Hugging Face Hub.
# INCLINE (FFN), INCLINE (hidden) and RTV come from methods/incline/run.sh and methods/rtv/run.sh, which also cover
# these settings: results/<source>_geomlama/<model>/{incline_ffn_bi,incline_ffn_bi_sigma0,incline_hidden_bi}/en-<x>/,
# results/<source>_geomlama/<model>/rtv_joint/ and the reference results/geomlama/<model>/base_hf. Until they have
# run, their rows show "--" (and figure2.py stops). The comparisons are the same in default and legacy mode.
#   bash experiments/3_geomlama/run.sh
#   MODELS="qwen" SOURCES="bmlama" bash experiments/3_geomlama/run.sh
set -euo pipefail
cd "$(dirname "$0")/../.."
DATA_DIR=${DATA_DIR:-data}
RESULTS_DIR=${RESULTS_DIR:-results}
CKPT_DIR=${CKPT_DIR:-checkpoints}
MODELS=${MODELS:-"qwen gemma aya"}
SOURCES=${SOURCES:-"bmlama mmmlu xcsqa"}

evaluate() {
    python experiments/1_in_domain/evaluate.py --data_dir "$DATA_DIR" --results_dir "$RESULTS_DIR" \
        --checkpoints_dir "$CKPT_DIR" "$@"
}

for model in $MODELS; do
    for ds in geomlama geomlama-grid; do
        evaluate --dataset "$ds" --model "$model"  # base model, all five languages
    done
    for src in $SOURCES; do
        targets=$(python -c "from clc.config import TRANSFER_TARGETS; print(*TRANSFER_TARGETS['geomlama']['$src'])")
        for x in $targets; do
            for method in mapo_bi lidr_bi dco_bi; do
                for ds in geomlama geomlama-grid; do
                    evaluate --dataset "$ds" --train_dataset "$src" --model "$model" --method "$method" --target "$x"
                done
            done
        done
    done
done

python experiments/3_geomlama/tables.py --results_dir "$RESULTS_DIR" --data_dir "$DATA_DIR"
python experiments/3_geomlama/figure2.py --results_dir "$RESULTS_DIR"
