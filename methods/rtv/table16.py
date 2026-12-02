"""Table 16 (App. A.4): the RTV configuration chosen on the dev split for every model and training dataset, read from
results/<dataset>/<model>/rtv_joint/dev/config.json (written by `rtv.py sweep`). CPU only.

    python methods/rtv/table16.py [--results_dir results]
"""
import argparse
import json

from clc.config import DATASETS, MODEL_LABELS, MODELS, TRAINING_DATASETS
from clc.report import show
from clc.scoring import result_dir


def cell(path) -> str:
    """'l_r / s / l_t' of one configuration ('--': no translation vector, or no configuration)."""
    if not path.exists():
        return "--"
    c = json.loads(path.read_text())
    lt = "--" if c["translation_layer"] is None else c["translation_layer"]
    return f"{c['recall_layer']} / {c['recall_scale']} / {lt}"


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--results_dir", default="results")
    args = p.parse_args()
    print("Table 16: RTV configurations chosen on the dev split: recall layer / scale / translation layer "
          "(-- = no translation vector).")
    rows = [["Model"] + [DATASETS[d].label for d in TRAINING_DATASETS]]
    for m in MODELS:
        rows.append([MODEL_LABELS[m]] + [cell(result_dir(args.results_dir, d, m, "rtv_joint") / "dev" / "config.json")
                                         for d in TRAINING_DATASETS])
    show(rows, left=len(rows[0]))


if __name__ == "__main__":
    main()
