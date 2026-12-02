"""Answer-convergent and answer-divergent GEOMLAMA questions of every en-X pair, for the separability probes
(Sec. 5.2, Table 8; the subsets of Sec. 5.1 and Table 6).

Writes data/separability/en-<x>.json from data/GEOMLAMA (step 0): the questions of the pair without the excluded
Hindi topics, answer-convergent ones first, then answer-divergent ones, each in file order. Per question: `id` (row of
data/GEOMLAMA/<lang>.tsv), `concept` (topic: the question and its paraphrases, id // 5), `divergent` (0/1: the gold
answers differ between English and X after aligning the candidate lists, clc.geomlama) and both prompts.

    python experiments/4_separability/prepare_data.py [--data_dir data]
"""
import argparse
import json

from clc.geomlama import subset_items
from separability import PAIRS, items_path


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data_dir", default="data")
    parser.add_argument("--pairs", nargs="+", default=list(PAIRS), help="target languages")
    args = parser.parse_args()
    for lang in args.pairs:
        items = subset_items(args.data_dir, lang)
        labels = {}
        for it in items:  # the permutation test moves labels between topics, so each topic needs a single label
            if labels.setdefault(it["concept"], it["divergent"]) != it["divergent"]:
                raise ValueError(f"en-{lang}: topic {it['concept']} mixes convergent and divergent questions")
        path = items_path(args.data_dir, lang)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(items, ensure_ascii=False, indent=1), encoding="utf-8")
        n_div = sum(it["divergent"] for it in items)
        t_div = sum(labels.values())
        print(f"en-{lang}: {len(items) - n_div} answer-convergent ({len(labels) - t_div} topics), "
              f"{n_div} answer-divergent ({t_div} topics) -> {path}")


if __name__ == "__main__":
    main()
