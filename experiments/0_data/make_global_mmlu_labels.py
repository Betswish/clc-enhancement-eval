"""Global-MMLU's cultural-sensitivity labels (Singh et al., 2025) of the annotated MMLU questions, for restricting the
MMMLU results to culturally agnostic (CA) or culturally sensitive (CS) questions (Sec. 3.1 footnote; App. B, Table 19).

Keyed by question and options (clc.data.global_mmlu_key); questions annotated more than once with different labels
are dropped. Writes data/global_mmlu_labels.json.

    python experiments/0_data/make_global_mmlu_labels.py [--data_dir data]
"""
import argparse
import json
from pathlib import Path

import datasets

from clc.config import GLOBAL_MMLU
from clc.data import global_mmlu_key


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data_dir", default="data")
    args = parser.parse_args()
    name, revision = GLOBAL_MMLU
    labels: dict[str, set] = {}
    for r in datasets.load_dataset(name, "en", split="test", revision=revision):
        if r["is_annotated"]:
            key = global_mmlu_key(r["question"], [r["option_a"], r["option_b"], r["option_c"], r["option_d"]])
            labels.setdefault(key, set()).add(r["cultural_sensitivity_label"])
    out = {k: v.pop() for k, v in labels.items() if len(v) == 1}
    with open(Path(args.data_dir) / "global_mmlu_labels.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=0)
    n_ca = sum(v == "CA" for v in out.values())
    print(f"{len(out)} labelled questions ({n_ca} CA), {len(labels) - len(out)} dropped")


if __name__ == "__main__":
    main()
