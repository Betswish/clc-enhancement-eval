#!/usr/bin/env bash
# Step 0 (Sec. 3; App. A): download the datasets and build the splits, the DCO training pairs, the GEOMLAMA files and
# the Global-MMLU labels. CPU only, a few minutes; run from anywhere.
#   bash experiments/0_data/run.sh            # writes ./data
#   DATA_DIR=/path/to/data bash experiments/0_data/run.sh
set -euo pipefail
cd "$(dirname "$0")/../.."
DATA_DIR=${DATA_DIR:-data}

python experiments/0_data/download.py --data_dir "$DATA_DIR"
python experiments/0_data/make_splits.py --data_dir "$DATA_DIR"
python experiments/0_data/make_pairs.py --data_dir "$DATA_DIR"
python experiments/0_data/make_geomlama.py --data_dir "$DATA_DIR"
python experiments/0_data/make_global_mmlu_labels.py --data_dir "$DATA_DIR"
