"""MAPO (She et al., 2024) adapted to candidate ranking: DPO on English-pivot preference pairs (Sec. 3.2; App. A,
Training details and Table 15). Trains the paper's MAPO checkpoints (Table 3; Secs. 4.2 and 5).

For every training question whose top-1 answers in English and in language X differ (the base model's rankings of
the training split, methods/predict.py), the X candidate of the English answer is preferred over X's own answer
(clc.preference.mapo_pairs), written to data/preference/<dataset>/<model>/mapo/en-<x>.json. Bilingual: one model per
en-X pair on that pair's file; joint: one model on the files of all en-X pairs, concatenated in language order.
DPO with beta 0.1 and learning rate 5e-6 (clc.training).

    python methods/predict.py --dataset bmlama --model qwen          # GPU (vLLM), once per dataset and model
    python methods/mapo/train.py --setup bilingual --dataset bmlama --model qwen --target fr
    python methods/mapo/train.py --setup joint --dataset bmlama --model qwen
    python methods/mapo/train.py --setup joint --dataset bmlama --model qwen --pairs_only   # CPU: the pairs only
"""
from pathlib import Path

from clc.config import MODELS, checkpoint_name, is_trained
from clc.preference import mapo_pairs, preference_path, top_answers, train_items, write_rows
from clc.training import parser, targets, train_dpo

LEARNING_RATE = 5e-6
BETA = 0.1


def main():
    p = parser(__doc__)
    p.add_argument("--pairs_only", action="store_true", help="write the training pairs and stop (no GPU needed)")
    args = p.parse_args()
    langs = targets(args)
    method = "mapo_bi" if args.setup == "bilingual" else "mapo_joint"
    output_dir = Path(args.checkpoints_dir) / checkpoint_name(method, args.dataset, args.model, args.target)
    if is_trained(output_dir) and not (args.overwrite or args.pairs_only):
        print(f"{output_dir}: already trained")
        return

    top = top_answers(args.data_dir, args.dataset, args.model, ["en", *langs])
    rows = []
    for x in langs:
        pairs = mapo_pairs(top["en"], top[x], train_items(args.data_dir, args.dataset, x)[1])
        write_rows(preference_path(args.data_dir, args.dataset, args.model, "mapo", f"en-{x}"), pairs)
        rows += pairs
    print(f"{args.dataset} {args.model} {args.setup} MAPO: {len(rows)} pairs")
    if not args.pairs_only:
        train_dpo(rows, MODELS[args.model], output_dir, args.model, LEARNING_RATE, BETA)


if __name__ == "__main__":
    main()
