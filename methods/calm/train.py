"""CALM (Wang et al., 2025) self-alignment: DPO towards the majority answer across languages (Sec. 3.2; App. A,
Training details and Table 15). Trains the paper's CALM checkpoints (joint-language only; Table 3; Secs. 4.2 and 5).

For every training question, the majority top-1 answer over all languages, English included (the base model's
rankings of the training split, methods/predict.py), is preferred over the answer of each language that disagrees
with it (calm_pairs), written to data/preference/<dataset>/<model>/calm/<lang>.json. Among equally frequent answers,
the majority is the one given first in TIE_ORDER: the order in which the paper's code read the languages' prediction
files (os.listdir), which reproduces the paper's training data exactly. One model on the files of all languages,
concatenated in language order. DPO with beta 0.1 and learning rate 1e-6 (clc.training).

    python methods/predict.py --dataset bmlama --model qwen        # GPU (vLLM), once per dataset and model
    python methods/calm/train.py --dataset bmlama --model qwen
    python methods/calm/train.py --dataset bmlama --model qwen --pairs_only   # CPU: the pairs only
"""
from collections import Counter
from pathlib import Path

from clc.config import MODELS, checkpoint_name, is_trained
from clc.data import Example
from clc.preference import dpo_row, preference_path, top_answers, train_items, write_rows
from clc.training import parser, targets, train_dpo

LEARNING_RATE = 1e-6
BETA = 0.1
TIE_ORDER = {
    "bmlama": "he uk el hu ja zh nl fa ar es en fr ru vi ko tr ca".split(),
    "mmmlu": "bn hi yo it ja zh ar es en fr id ko de pt sw".split(),
    "xcsqa": "hi it ja zh pl nl ar es en fr ru vi de ur pt sw".split(),
}


def majority(answers: list[int]) -> int:
    """Most frequent answer; among equally frequent answers, the one that occurs first in `answers`."""
    return Counter(answers).most_common(1)[0][0]


def calm_pairs(top: dict[str, list[int]], examples: dict[str, list[Example]],
               order: list[str]) -> dict[str, list[dict[str, str]]]:
    """{lang: CALM pairs}: for every question, the majority answer over the languages in `order` (chosen) against
    the answer of each language that differs from it (rejected), in question order."""
    pairs = {lang: [] for lang in order}
    for i in range(len(top[order[0]])):
        answers = [top[lang][i] for lang in order]
        mode = majority(answers)
        for lang, answer in zip(order, answers):
            if answer != mode:
                pairs[lang].append(dpo_row(examples[lang][i], mode, answer))
    return pairs


def main():
    p = parser(__doc__, setups=("joint",))
    p.add_argument("--pairs_only", action="store_true", help="write the training pairs and stop (no GPU needed)")
    args = p.parse_args()
    langs, order = ["en", *targets(args)], TIE_ORDER[args.dataset]
    assert sorted(order) == sorted(langs)
    output_dir = Path(args.checkpoints_dir) / checkpoint_name("calm_joint", args.dataset, args.model)
    if is_trained(output_dir) and not (args.overwrite or args.pairs_only):
        print(f"{output_dir}: already trained")
        return

    top = top_answers(args.data_dir, args.dataset, args.model, langs)
    pairs = calm_pairs(top, {lang: train_items(args.data_dir, args.dataset, lang)[1] for lang in langs}, order)
    rows = []
    for lang in langs:
        write_rows(preference_path(args.data_dir, args.dataset, args.model, "calm", lang), pairs[lang])
        rows += pairs[lang]
    print(f"{args.dataset} {args.model} joint CALM: {len(rows)} pairs")
    if not args.pairs_only:
        train_dpo(rows, MODELS[args.model], output_dir, args.model, LEARNING_RATE, BETA)


if __name__ == "__main__":
    main()
