"""Rank the candidates of every training question with a base model or checkpoint (GPU, vLLM): the input of the
MAPO, LIDR and CALM preference data (Sec. 3.2; App. A, Training details). The scorer is the one of the evaluation
(clc.scoring: average NLL of the filled cloze prompt); the training questions are scored in ascending id order.

Writes data/train_predictions/<dataset>/<model>/<name>[/en-<target>]/<lang>.json (clc.scoring.LangResult files; see
clc.preference).

    # the base model, every language (MAPO, CALM and the first LIDR iteration)
    python methods/predict.py --dataset bmlama --model qwen
    # a checkpoint, e.g. a first-iteration LIDR model (methods/lidr/train.py --iteration 2 runs this itself)
    python methods/predict.py --dataset bmlama --model qwen --name lidr_bi_iter1 --target fr --checkpoint ckpt/
"""
import argparse

from clc.config import DATASETS, MODELS, TRAINING_DATASETS
from clc.preference import predictions_dir, train_items
from clc.scoring import build_llm, rank, save_result, score_examples


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", required=True, choices=TRAINING_DATASETS)
    p.add_argument("--model", required=True, choices=list(MODELS), help="base model")
    p.add_argument("--name", default="base", help="output folder: base (the base model) or the checkpoint's name")
    p.add_argument("--checkpoint", default=None, help="model to score (default: the base model)")
    p.add_argument("--target", default=None, help="target language X of a bilingual en-X checkpoint")
    p.add_argument("--langs", nargs="+", default=None, help="default: en and --target, or all of the dataset's")
    p.add_argument("--data_dir", default="data")
    p.add_argument("--overwrite", action="store_true", help="re-score languages whose file exists")
    p.add_argument("--batch_size", type=int, default=50_000, help="filled prompts per vLLM generate() call")
    p.add_argument("--max_model_len", type=int, default=8192)
    p.add_argument("--gpu_memory_utilization", type=float, default=0.80)
    p.add_argument("--tensor_parallel_size", type=int, default=None, help="default: all visible GPUs")
    p.add_argument("--download_dir", default=None, help="where vLLM stores model weights (default: HF cache)")
    return p.parse_args()


def main():
    args = parse_args()
    if args.name == "base" and args.checkpoint:
        raise SystemExit("--checkpoint needs a --name other than base")
    out = predictions_dir(args.data_dir, args.dataset, args.model, args.name, args.target)
    langs = args.langs or (["en", args.target] if args.target else list(DATASETS[args.dataset].langs))
    pending = [lang for lang in langs if args.overwrite or not (out / f"{lang}.json").exists()]
    if not pending:
        print(f"{out}: all predictions exist")
        return

    model = args.checkpoint or MODELS[args.model]
    llm = build_llm(model, max_model_len=args.max_model_len, gpu_memory_utilization=args.gpu_memory_utilization,
                    tensor_parallel_size=args.tensor_parallel_size, download_dir=args.download_dir)
    for lang in pending:
        ids, examples = train_items(args.data_dir, args.dataset, lang)
        scores = score_examples(llm, examples, args.batch_size)
        result = rank(ids, examples, scores, meta={"model": model, "dataset": args.dataset, "lang": lang,
                                                   "split": "train"})
        save_result(out / f"{lang}.json", result)
        print(f"{out}/{lang}.json: accuracy {result.accuracy:.4f}", flush=True)
        if hasattr(llm, "reset_prefix_cache"):
            llm.reset_prefix_cache()


if __name__ == "__main__":
    main()
