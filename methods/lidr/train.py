"""LIDR (Yang et al., ICLR 2025) adapted to candidate ranking: two iterations of DPO plus an NLL term on English-pivot
pairs in both directions (Sec. 3.2; App. A, Training details and Table 15). Trains the paper's LIDR checkpoints
(Table 3; Secs. 4.2 and 5).

Pairs (lidr_pairs): for every training question whose top-1 answers in English and in X differ, MAPO's pair in X
(the X candidate of the English answer over X's own answer), followed by the mirrored English pair (the English
answer over the English candidate of X's answer). Bilingual: one model per en-X pair; joint: one model on the pairs
of all en-X pairs, concatenated in language order. DPO with beta 0.1 and learning rate 5e-6, plus the NLL of the
chosen completions with weight 1 (clc.training).

Iteration 1 starts from the base model, with pairs from the base model's rankings of the training split
(methods/predict.py). Iteration 2 first ranks the training split with the iteration-1 model (methods/predict.py, run
in a subprocess), then trains the iteration-1 model, which is also the reference model, on the new pairs. The final
model gets the paper's checkpoint name (clc.config.checkpoint_name), the iteration-1 model the same name with
"LIDR-iter1".

    data/preference/<dataset>/<model>/lidr_iter1/en-<x>.json          pairs of iteration 1 (both setups)
    data/preference/<dataset>/<model>/lidr_{bi,joint}_iter2/en-<x>.json pairs of iteration 2

    python methods/predict.py --dataset bmlama --model qwen        # GPU (vLLM), once per dataset and model
    python methods/lidr/train.py --setup bilingual --dataset bmlama --model qwen --target fr --iteration 1
    python methods/lidr/train.py --setup bilingual --dataset bmlama --model qwen --target fr --iteration 2
    python methods/lidr/train.py --setup joint --dataset bmlama --model qwen --iteration 1    # then --iteration 2

Under torchrun (several GPUs, same total batch of 4), run iteration 2 once with --pairs_only first: it ranks the
training split in a single process; the training run then reuses these rankings.
"""
import os
import shutil
import subprocess
import sys
from pathlib import Path

from clc.config import MODELS, checkpoint_name, is_trained
from clc.data import Example
from clc.preference import dpo_row, preference_path, top_answers, train_items, write_rows
from clc.training import parser, targets, train_dpo, world_size

PREDICT = Path(__file__).resolve().parents[1] / "predict.py"  # ranks the training split (vLLM)

LEARNING_RATE = 5e-6
BETA = 0.1
RPO_ALPHA = 1.0  # weight of the NLL of the chosen completions


def lidr_pairs(en_top: list[int], x_top: list[int], en_examples: list[Example],
               x_examples: list[Example]) -> list[dict[str, str]]:
    """LIDR pairs of one target language X, two per question whose top-1 answers in English and X differ."""
    pairs = []
    for en, x, en_ex, x_ex in zip(en_top, x_top, en_examples, x_examples, strict=True):
        if en != x:
            pairs.append(dpo_row(x_ex, en, x))  # X: follow the English answer (MAPO's pair)
            pairs.append(dpo_row(en_ex, en, x))  # English: keep the English answer over X's
    return pairs


def run_names(setup: str, dataset: str, model: str, target: str | None) -> dict[str, str]:
    """Names of the iteration-1 and final checkpoints and of the iteration-1 model's rankings."""
    method = "lidr_bi" if setup == "bilingual" else "lidr_joint"
    final = checkpoint_name(method, dataset, model, target)
    return {"iter1": final.replace("_LIDR_", "_LIDR-iter1_"), "final": final, "predictions": f"{method}_iter1"}


def predict(args, checkpoint_dir: Path, name: str) -> None:
    """Rank the training split with a checkpoint (vLLM in a subprocess, so its GPU memory is freed afterwards)."""
    cmd = [sys.executable, str(PREDICT), "--dataset", args.dataset, "--model", args.model,
           "--name", name, "--checkpoint", str(checkpoint_dir), "--data_dir", args.data_dir]
    subprocess.run(cmd + (["--target", args.target] if args.target else []), check=True)


def main():
    p = parser(__doc__)
    p.add_argument("--iteration", type=int, required=True, choices=[1, 2])
    p.add_argument("--pairs_only", action="store_true", help="write the training pairs and stop (iteration 1: no GPU)")
    p.add_argument("--remove_iteration1", action="store_true", help="delete the iteration-1 model after iteration 2")
    args = p.parse_args()
    langs = targets(args)
    names = run_names(args.setup, args.dataset, args.model, args.target)
    iter1_dir, final_dir = Path(args.checkpoints_dir) / names["iter1"], Path(args.checkpoints_dir) / names["final"]
    output_dir = iter1_dir if args.iteration == 1 else final_dir
    if (is_trained(output_dir) or is_trained(final_dir)) and not (args.overwrite or args.pairs_only):
        print(f"{output_dir if is_trained(output_dir) else final_dir}: already trained")
        return

    if args.iteration == 1:  # start from and reference the base model; pairs from its rankings
        init, predictions, pairs_name = MODELS[args.model], "base", "lidr_iter1"
    else:  # start from and reference the iteration-1 model; pairs from its rankings
        if not (is_trained(iter1_dir) or args.pairs_only):
            raise SystemExit(f"{iter1_dir}: train iteration 1 first")
        init, predictions = str(iter1_dir), names["predictions"]
        pairs_name = predictions.replace("_iter1", "_iter2")
        if world_size() == 1:
            predict(args, iter1_dir, predictions)
    top = top_answers(args.data_dir, args.dataset, args.model, ["en", *langs], predictions,
                      args.target if args.iteration == 2 else None)
    en_examples = train_items(args.data_dir, args.dataset, "en")[1]
    rows = []
    for x in langs:
        pairs = lidr_pairs(top["en"], top[x], en_examples, train_items(args.data_dir, args.dataset, x)[1])
        write_rows(preference_path(args.data_dir, args.dataset, args.model, pairs_name, f"en-{x}"), pairs)
        rows += pairs
    print(f"{args.dataset} {args.model} {args.setup} LIDR iteration {args.iteration}: {len(rows)} pairs")
    if args.pairs_only:
        return
    train_dpo(rows, init, output_dir, args.model, LEARNING_RATE, BETA, RPO_ALPHA)
    if args.iteration == 2 and args.remove_iteration1 and int(os.environ.get("RANK", "0")) == 0:
        shutil.rmtree(iter1_dir)


if __name__ == "__main__":
    main()
