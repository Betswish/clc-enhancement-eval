#!/usr/bin/env bash
# Sec. 3.2-3.3; App. A (Training details, Table 15): train every post-trained checkpoint of the paper. For each
# training dataset (BMLAMA, MMMLU, XCSQA) and base model: CALM, MAPO, LIDR and DCO on all languages (joint), and MAPO,
# LIDR and DCO for every en-X pair (bilingual). The cross-domain, GEOMLAMA and BLEND evaluations use the same
# checkpoints. GPU; needs the data of step 0 (experiments/0_data/run.sh) and the packages of requirements.txt
# (methods/README.md: versions).
#
# Checkpoints go to $CKPT_DIR/<name> (default checkpoints/), named like the paper's checkpoints on the Hub
# (clc.config.checkpoint_name); runs whose checkpoint exists are skipped. The evaluation scripts load a checkpoint from
# this folder if it is there (--checkpoints_dir, default checkpoints/), else from the Hub.
# vLLM (predictions, reference log-probabilities) and the training runs use all visible GPUs; DCO needs two 80 GB
# GPUs for the 7-8B models, the other methods one. The 441 checkpoints (and 144 first-iteration LIDR models,
# deleted after the second iteration) take a few hundred GPU hours.
#   bash experiments/1_in_domain/train.sh
#   MODELS="qwen" DATASETS="xcsqa" bash experiments/1_in_domain/train.sh
set -euo pipefail
cd "$(dirname "$0")/../.."
DATA_DIR=${DATA_DIR:-data}
CKPT_DIR=${CKPT_DIR:-checkpoints}
MODELS=${MODELS:-"qwen gemma aya"}
DATASETS=${DATASETS:-"bmlama mmmlu xcsqa"}
dirs=(--data_dir "$DATA_DIR" --checkpoints_dir "$CKPT_DIR")

for ds in $DATASETS; do
    targets=$(python -c "from clc.config import DATASETS; print(*DATASETS['$ds'].langs[1:])")
    for model in $MODELS; do
        run=(--dataset "$ds" --model "$model")
        # inputs: the base model's rankings of the training split (MAPO, LIDR, CALM) and its log-probabilities of
        # the DCO training pairs
        python methods/predict.py "${run[@]}" --data_dir "$DATA_DIR"
        python methods/dco/ref_logprobs.py "${run[@]}" --data_dir "$DATA_DIR"

        # joint-language: one model for all languages
        python methods/calm/train.py "${run[@]}" "${dirs[@]}"
        python methods/mapo/train.py --setup joint "${run[@]}" "${dirs[@]}"
        python methods/lidr/train.py --setup joint "${run[@]}" "${dirs[@]}" --iteration 1
        python methods/lidr/train.py --setup joint "${run[@]}" "${dirs[@]}" --iteration 2 --remove_iteration1
        python methods/dco/train.py --setup joint "${run[@]}" "${dirs[@]}"

        # bilingual English-pivot: one model per en-X pair
        for x in $targets; do
            pair=(--setup bilingual "${run[@]}" --target "$x" "${dirs[@]}")
            python methods/mapo/train.py "${pair[@]}"
            python methods/lidr/train.py "${pair[@]}" --iteration 1
            python methods/lidr/train.py "${pair[@]}" --iteration 2 --remove_iteration1
            python methods/dco/train.py "${pair[@]}"
        done
    done
done
