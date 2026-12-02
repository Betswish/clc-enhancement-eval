"""Score a base model or a post-trained checkpoint on a dataset's test split (Sec. 3.4 and 4.1: Table 3; App. B:
Tables 19 and 20). Also serves the cross-domain and GEOMLAMA evaluations (--train_dataset).

Each test question's candidates are ranked by average NLL (clc.scoring); one result file is written per language:
    results/<setting>/<model>/<method>/[en-<target>/]<lang>.json
with <setting> = the dataset, or <train_dataset>_<dataset> for a checkpoint trained on another dataset.

    # base model, all languages of the dataset
    python experiments/1_in_domain/evaluate.py --dataset bmlama --model qwen
    # the paper's checkpoints: bilingual en-fr DCO, joint-language CALM (from --checkpoints_dir if trained locally,
    # else from the Hugging Face Hub; names: clc.config.checkpoint_name)
    python experiments/1_in_domain/evaluate.py --dataset bmlama --model qwen --method dco_bi --target fr
    python experiments/1_in_domain/evaluate.py --dataset bmlama --model qwen --method calm_joint
    # any checkpoint of a base model
    python experiments/1_in_domain/evaluate.py --dataset bmlama --model qwen --method mine_joint --checkpoint ckpt/
"""
import argparse

from clc.config import DATASETS, MODELS, model_key, model_to_load, setting_name
from clc.data import eval_items
from clc.scoring import build_llm, rank, result_dir, save_result, score_examples


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", required=True, choices=list(DATASETS), help="evaluation dataset")
    p.add_argument("--model", required=True, help=f"base model: one of {list(MODELS)} or a Hugging Face id")
    p.add_argument("--method", default="base", help="result folder name, e.g. base, dco_bi, calm_joint")
    p.add_argument("--target", default=None, help="target language X of a bilingual en-X checkpoint")
    p.add_argument("--checkpoint", default=None, help="model to load (default: the base model, or the paper's "
                                                      "checkpoint of --method)")
    p.add_argument("--checkpoints_dir", default="checkpoints",
                   help="locally trained checkpoints, used instead of the Hub if present")
    p.add_argument("--train_dataset", default=None, help="dataset the checkpoint was trained on (default: --dataset)")
    p.add_argument("--langs", nargs="+", default=None, help="default: en and --target, or all of the dataset's")
    p.add_argument("--data_dir", default="data")
    p.add_argument("--results_dir", default="results")
    p.add_argument("--overwrite", action="store_true", help="re-score languages whose result file exists")
    p.add_argument("--batch_size", type=int, default=50_000, help="filled prompts per vLLM generate() call")
    p.add_argument("--max_model_len", type=int, default=8192)
    p.add_argument("--gpu_memory_utilization", type=float, default=0.85)
    p.add_argument("--tensor_parallel_size", type=int, default=None, help="default: all visible GPUs")
    p.add_argument("--download_dir", default=None, help="where vLLM stores model weights (default: HF cache)")
    return p.parse_args()


def main():
    args = parse_args()
    train = args.train_dataset or args.dataset
    try:
        load = model_to_load(args.model, args.method, train, args.target, args.checkpoint, args.checkpoints_dir)
    except (KeyError, ValueError) as e:
        raise SystemExit(f"no paper checkpoint for --method {args.method} --model {args.model} "
                         f"--target {args.target} ({e}); pass --checkpoint")
    langs = args.langs or (["en", args.target] if args.target else list(DATASETS[args.dataset].langs))
    out = result_dir(args.results_dir, setting_name(train, args.dataset), model_key(args.model), args.method,
                     args.target)
    pending = [lang for lang in langs if args.overwrite or not (out / f"{lang}.json").exists()]
    if not pending:
        print(f"{out}: all results exist")
        return

    print(f"{out}: scoring {load}", flush=True)
    llm = build_llm(load, max_model_len=args.max_model_len, gpu_memory_utilization=args.gpu_memory_utilization,
                    tensor_parallel_size=args.tensor_parallel_size, download_dir=args.download_dir)
    for lang in pending:
        ids, examples = eval_items(args.data_dir, args.dataset, lang)
        scores = score_examples(llm, examples, args.batch_size)
        result = rank(ids, examples, scores, meta={"model": load, "dataset": args.dataset, "lang": lang})
        save_result(out / f"{lang}.json", result)
        print(f"{out}/{lang}.json: accuracy {result.accuracy:.4f}", flush=True)
        if hasattr(llm, "reset_prefix_cache"):
            llm.reset_prefix_cache()


if __name__ == "__main__":
    main()
