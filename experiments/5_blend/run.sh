#!/usr/bin/env bash
# Sec. 5.3 (Tables 9, 10; App. A.1, Table 14): BLEnD responses of the base models and of the paper's bilingual DCO
# checkpoints (post-trained on BMLAMA, MMMLU or XCSQA, for the en-X pairs shared with BLEnD), scored with BLEnD's soft
# exact match and compared across languages (BERTScore, bge-m3 cosine similarity); then the tables.
# Steps: data (CPU) -> responses (GPU, vLLM) -> scores (CPU, Java) -> similarity (GPU recommended) -> tables (CPU).
# The scoring and similarity steps run in the Python 3.10 environment of experiments/5_blend/requirements.txt; set
# SCORE_PYTHON to its interpreter if it is not the active one.
# The country-free BLEnD files are downloaded from JRQi/BLEnD-no-country (BLEND_SOURCE: a local copy instead).
#   bash experiments/5_blend/run.sh
#   MODELS="qwen" DATASETS="bmlama" bash experiments/5_blend/run.sh
set -euo pipefail
cd "$(dirname "$0")/../.."
DATA_DIR=${DATA_DIR:-data}
RESULTS_DIR=${RESULTS_DIR:-results}
MODELS=${MODELS:-"qwen gemma aya"}
DATASETS=${DATASETS:-"bmlama mmmlu xcsqa"}
CKPT_DIR=${CKPT_DIR:-checkpoints}
SCORE_PYTHON=${SCORE_PYTHON:-python}
B=experiments/5_blend

if [ ! -d "$DATA_DIR/BLEND" ]; then
    python $B/prepare_data.py --data_dir "$DATA_DIR" ${BLEND_SOURCE:+--source "$BLEND_SOURCE"}
fi

generate() {
    python $B/generate.py --data_dir "$DATA_DIR" --results_dir "$RESULTS_DIR" --checkpoints_dir "$CKPT_DIR" "$@"
}
for model in $MODELS; do
    generate --model "$model"  # base model, all eleven countries
    for ds in $DATASETS; do
        for x in $(cd $B && python -c "from blend import targets; print(*targets('$ds'))"); do
            generate --model "$model" --method dco_bi --train_dataset "$ds" --target "$x"
        done
    done
done

$SCORE_PYTHON $B/score.py --data_dir "$DATA_DIR" --results_dir "$RESULTS_DIR"
$SCORE_PYTHON $B/similarity.py --results_dir "$RESULTS_DIR"
$SCORE_PYTHON $B/tables.py --results_dir "$RESULTS_DIR"
