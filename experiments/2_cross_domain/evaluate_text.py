"""Score MMMLU with option-text answers (Sec. 4.2, "Isolating answer format": Table 5; App. B: Table 18).

Like experiments/1_in_domain/evaluate.py, but each MMMLU test question is scored with its option texts as answers,
on the answer tokens only (clc.textscoring), instead of its option letters. One result file per language:
    results/mmmlu-text/<model>/base/<lang>.json                                  base model
    results/<train_dataset>_mmmlu-text/<model>/<method>/en-<target>/<lang>.json  checkpoint trained on another dataset

    python experiments/2_cross_domain/evaluate_text.py --model qwen                       # base model, 15 languages
    python experiments/2_cross_domain/evaluate_text.py --model qwen --train_dataset bmlama --method dco_bi --target fr
"""
import argparse
import os

from clc.config import DATASETS, MODELS, model_key, model_to_load, setting_name
from clc.data import eval_items
from clc.scoring import build_llm, result_dir, save_result
from clc.textscoring import rank_options, score_items, text_items

# vLLM 0.10.1.1 can mis-decode prompt log-probabilities passed between its processes through "zero-copy" buffers
# ("shape [...] is invalid for input of size ..."); sending every tensor inline avoids that code path.
os.environ.setdefault("VLLM_MSGPACK_ZERO_COPY_THRESHOLD", str(10**12))

SETTING = "mmmlu-text"


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True, help=f"base model: one of {list(MODELS)} or a Hugging Face id")
    p.add_argument("--method", default="base", help="result folder name, e.g. base, mapo_bi, lidr_bi, dco_bi")
    p.add_argument("--target", default=None, help="target language X of a bilingual en-X checkpoint")
    p.add_argument("--train_dataset", default=None, choices=["bmlama", "xcsqa"],
                   help="dataset the checkpoint was trained on (required for --method other than base)")
    p.add_argument("--checkpoint", default=None, help="model to load (default: the base model, or the paper's "
                                                      "checkpoint of --method)")
    p.add_argument("--checkpoints_dir", default="checkpoints",
                   help="locally trained checkpoints, used instead of the Hub if present")
    p.add_argument("--langs", nargs="+", default=None, help="default: en and --target, or all MMMLU languages")
    p.add_argument("--data_dir", default="data")
    p.add_argument("--results_dir", default="results")
    p.add_argument("--overwrite", action="store_true", help="re-score languages whose result file exists")
    p.add_argument("--batch_size", type=int, default=50_000, help="requests per vLLM generate() call")
    p.add_argument("--max_model_len", type=int, default=8192)
    p.add_argument("--gpu_memory_utilization", type=float, default=0.85)
    p.add_argument("--tensor_parallel_size", type=int, default=None, help="default: all visible GPUs")
    p.add_argument("--download_dir", default=None, help="where vLLM stores model weights (default: HF cache)")
    return p.parse_args()


def main():
    args = parse_args()
    if args.method != "base" and args.train_dataset is None and args.checkpoint is None:
        raise SystemExit("give --train_dataset (or --checkpoint) for a post-trained model")
    try:
        load = model_to_load(args.model, args.method, args.train_dataset, args.target, args.checkpoint,
                             args.checkpoints_dir)
    except (KeyError, ValueError) as e:
        raise SystemExit(f"no paper checkpoint for --method {args.method} --model {args.model} "
                         f"--target {args.target} ({e}); pass --checkpoint")
    langs = args.langs or (["en", args.target] if args.target else list(DATASETS["mmmlu"].langs))
    out = result_dir(args.results_dir, setting_name(args.train_dataset or SETTING, SETTING), model_key(args.model),
                     args.method, args.target)
    pending = [lang for lang in langs if args.overwrite or not (out / f"{lang}.json").exists()]
    if not pending:
        print(f"{out}: all results exist")
        return

    print(f"{out}: scoring {load}", flush=True)
    llm = build_llm(load, max_model_len=args.max_model_len, gpu_memory_utilization=args.gpu_memory_utilization,
                    tensor_parallel_size=args.tensor_parallel_size, download_dir=args.download_dir)
    for lang in pending:
        ids, examples = eval_items(args.data_dir, "mmmlu", lang)
        items = text_items(examples)
        result = rank_options(ids, items, score_items(llm, items, args.batch_size),
                              meta={"model": load, "dataset": SETTING, "lang": lang})
        save_result(out / f"{lang}.json", result)
        print(f"{out}/{lang}.json: accuracy {result.accuracy:.4f}", flush=True)
        if hasattr(llm, "reset_prefix_cache"):
            llm.reset_prefix_cache()


if __name__ == "__main__":
    main()
