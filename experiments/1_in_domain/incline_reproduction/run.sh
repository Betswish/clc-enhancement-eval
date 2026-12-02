#!/usr/bin/env bash
# Table 17 (Sec. 4.1, Finding 1; App. A.4): INCLINE reproduced on XCOPA with BLOOMZ-7B1-MT, following the official code.
# GPU (fp32, about 1 A100-hour). Downloads XCOPA and News Commentary v16 into data/incline_reproduction; writes
# results/incline_reproduction/results.json and prints Table 17.
#   bash experiments/1_in_domain/incline_reproduction/run.sh [extra arguments of xcopa_bloomz.py]
set -euo pipefail
cd "$(dirname "$0")/../../.."
python experiments/1_in_domain/incline_reproduction/xcopa_bloomz.py "$@"
