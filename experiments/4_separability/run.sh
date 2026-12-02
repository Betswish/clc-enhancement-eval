#!/usr/bin/env bash
# Sec. 5.2 (Table 8, Figure 3): linear probes separating answer-convergent from answer-divergent GEOMLAMA questions.
# Needs data/GEOMLAMA (step 0) and the packages of experiments/4_separability/requirements.txt. Hidden states need a
# GPU (a few minutes per model); the rest runs on a CPU (the permutation test takes about 1 h on 16 cores).
#   bash experiments/4_separability/run.sh
#   MODELS="qwen" bash experiments/4_separability/run.sh
#   MODELS="" bash experiments/4_separability/run.sh     # CPU only: no new hidden states (missing cells show "--";
#                                                        # Figure 3 needs results/separability/qwen)
set -euo pipefail
cd "$(dirname "$0")/../.."
DATA_DIR=${DATA_DIR:-data}
RESULTS_DIR=${RESULTS_DIR:-results}
MODELS=${MODELS-"qwen gemma aya"}
S=experiments/4_separability

python $S/prepare_data.py --data_dir "$DATA_DIR"
for model in $MODELS; do
    python $S/extract_features.py --model "$model" --data_dir "$DATA_DIR" --results_dir "$RESULTS_DIR"
done
python $S/lexical_features.py --data_dir "$DATA_DIR" --results_dir "$RESULTS_DIR"
python $S/permutation_test.py --results_dir "$RESULTS_DIR"
python $S/tables.py --results_dir "$RESULTS_DIR"
python $S/plot_figure3.py --results_dir "$RESULTS_DIR"
