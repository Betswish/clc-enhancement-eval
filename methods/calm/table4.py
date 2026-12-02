"""Table 4 (Sec. 4.1): correctness ratio of the chosen completions in CALM's training pairs, i.e. the share of a
language's pairs whose chosen answer (the majority vote, train.py) is the gold answer, averaged over all languages.
CPU; reads the base model's rankings of the training split (methods/predict.py), the input of train.py.

    python methods/calm/table4.py [--data_dir data] [--per_language]
"""
import argparse

import numpy as np

from clc.config import DATASETS, MODEL_LABELS, MODELS, TRAINING_DATASETS
from clc.preference import predictions_dir, top_answers
from clc.report import show
from clc.scoring import load_result
from train import TIE_ORDER, majority


def chosen_correct(top: dict[str, list[int]], gold: list[int], order: list[str]) -> dict[str, float]:
    """{lang: share of the language's CALM pairs whose chosen (majority) answer is the gold answer}."""
    hits = {lang: [] for lang in order}
    for i, answer in enumerate(gold):
        answers = [top[lang][i] for lang in order]
        mode = majority(answers)
        for lang, a in zip(order, answers):
            if a != mode:  # a CALM pair: the majority answer (chosen) over this language's answer
                hits[lang].append(mode == answer)
    return {lang: float(np.mean(h)) if h else float("nan") for lang, h in hits.items()}  # nan: no pairs


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data_dir", default="data")
    p.add_argument("--per_language", action="store_true", help="also print the ratio of every language")
    args = p.parse_args()
    print("Table 4: correctness ratio (%) of the chosen completions in CALM training pairs, averaged over all "
          "languages.")
    rows, per_language = [["Dataset", ""] + [MODEL_LABELS[m] for m in MODELS]], []
    for dataset in TRAINING_DATASETS:
        order = TIE_ORDER[dataset]
        cells = []
        for model in MODELS:
            try:
                top = top_answers(args.data_dir, dataset, model, order)
                english = load_result(predictions_dir(args.data_dir, dataset, model) / "en.json")
            except FileNotFoundError:
                cells.append("--")
                continue
            ratios = chosen_correct(top, [g[0] for g in english.gold], order)
            cells.append(f"{100 * np.mean(list(ratios.values())):.1f}")
            per_language.append([DATASETS[dataset].label, MODEL_LABELS[model]]
                                + [f"{lang} {100 * r:.1f}" for lang, r in ratios.items()])
        rows.append([DATASETS[dataset].label, ""] + cells)
    show(rows)
    if args.per_language:
        print()
        show(per_language)


if __name__ == "__main__":
    main()
