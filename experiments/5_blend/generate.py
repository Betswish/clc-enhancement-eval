"""Generate BLEnD responses of a base model or a post-trained checkpoint (Sec. 5.3; Tables 9, 10). GPU (vLLM).

Every question of a country is put into BLEnD's inst-4 prompt (English template for UK/US, the translated one
otherwise; "Read the following question and provide a single answer without any explanations. Question: ...
Answer:") and answered from the plain prompt text (no chat template) with greedy decoding (temperature 0, top-p 1,
at most 1,024 new tokens), as in the paper. Responses are cut to their first answer (blend.clean_response); both
texts are stored in results/.../<Country>.json (layout: blend.py).

    # base model: all eleven countries
    python experiments/5_blend/generate.py --model qwen
    # the paper's DCO checkpoint post-trained on BMLAMA for en-ko (clc.config.checkpoint): UK, US and the Koreas
    python experiments/5_blend/generate.py --model qwen --method dco_bi --train_dataset bmlama --target ko
    # any other checkpoint of a base model
    python experiments/5_blend/generate.py --model qwen --method mine_bi --train_dataset bmlama --target ko \
        --checkpoint ckpt/
"""
import argparse

from blend import COUNTRIES, ENGLISH, PROMPT_ID, clean_response, countries, make_prompt, prompt_template, \
    read_questions, run_dir, save
from clc.config import MODELS, TRAINING_DATASETS, model_key, model_to_load
from clc.scoring import build_llm


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True, help=f"base model: one of {list(MODELS)} or a Hugging Face id")
    p.add_argument("--method", default="base", help="result folder name: base, or e.g. dco_bi for a checkpoint")
    p.add_argument("--train_dataset", default=None, choices=TRAINING_DATASETS, help="post-training data of --method")
    p.add_argument("--target", default=None, help="target language X of a bilingual en-X checkpoint")
    p.add_argument("--checkpoint", default=None, help="model to load (default: the base model, or the paper's "
                                                      "checkpoint of --method)")
    p.add_argument("--checkpoints_dir", default="checkpoints",
                   help="locally trained checkpoints, used instead of the Hub if present")
    p.add_argument("--countries", nargs="+", default=None, help="default: all eleven (base model), or UK, US and "
                                                                "the countries of --target")
    p.add_argument("--data_dir", default="data")
    p.add_argument("--results_dir", default="results")
    p.add_argument("--overwrite", action="store_true", help="regenerate countries whose result file exists")
    p.add_argument("--max_tokens", type=int, default=1024)
    p.add_argument("--max_model_len", type=int, default=5600)
    p.add_argument("--max_num_seqs", type=int, default=100)
    p.add_argument("--gpu_memory_utilization", type=float, default=0.85)
    p.add_argument("--tensor_parallel_size", type=int, default=None, help="default: all visible GPUs")
    p.add_argument("--download_dir", default=None, help="where vLLM stores model weights (default: HF cache)")
    return p.parse_args()


def main():
    args = parse_args()
    if args.method == "base":
        out = run_dir(args.results_dir, model_key(args.model))
        default_countries = list(COUNTRIES)
    else:
        if not (args.train_dataset and args.target):
            raise SystemExit(f"--method {args.method} needs --train_dataset and --target")
        out = run_dir(args.results_dir, model_key(args.model), args.method, args.train_dataset, args.target)
        default_countries = list(ENGLISH) + countries(args.target)
    try:
        load = model_to_load(args.model, args.method, args.train_dataset, args.target, args.checkpoint,
                             args.checkpoints_dir)
    except (KeyError, ValueError) as e:
        raise SystemExit(f"no paper checkpoint for --method {args.method} ({e}); pass --checkpoint")
    pending = [c for c in args.countries or default_countries if args.overwrite or not (out / f"{c}.json").exists()]
    if not pending:
        print(f"{out}: all responses exist")
        return

    from vllm import SamplingParams

    print(f"{out}: generating with {load}", flush=True)
    llm = build_llm(load, max_model_len=args.max_model_len, gpu_memory_utilization=args.gpu_memory_utilization,
                    tensor_parallel_size=args.tensor_parallel_size, download_dir=args.download_dir,
                    max_num_seqs=args.max_num_seqs)
    params = SamplingParams(max_tokens=args.max_tokens, temperature=0.0, top_p=1.0)
    for country in pending:
        ids, questions = read_questions(args.data_dir, country)
        template = prompt_template(args.data_dir, country)
        prompts = [make_prompt(template, q) for q in questions]
        raw = [o.outputs[0].text for o in llm.generate(prompts, params, use_tqdm=True)]
        save(out / f"{country}.json", {
            "country": country, "ids": ids, "questions": questions, "prompts": prompts, "raw": raw,
            "responses": [clean_response(r) for r in raw],
            "meta": {"model": load, "prompt": PROMPT_ID, "max_tokens": args.max_tokens, "decoding": "greedy"}})
        print(f"{out}/{country}.json: {len(raw)} responses", flush=True)
        if hasattr(llm, "reset_prefix_cache"):
            llm.reset_prefix_cache()


if __name__ == "__main__":
    main()
