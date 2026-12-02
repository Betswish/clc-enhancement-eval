"""Reference log-probabilities of the DCO training rows under the base model (GPU, vLLM; Sec. 3.2; App. A, Training
details). The DCO loss compares the model's preference between two candidates with the base model's (dco_trainer.py).

For each row and language i, log p(candidate | prompt_i) is the summed token log-probability of prompt_i + candidate
minus that of prompt_i alone (vLLM prompt log-probabilities, bf16; the first token has none). Reads
data/pairs/<dataset>/<name>.json (experiments/0_data/make_pairs.py) and writes data/pairs/<dataset>/<model>/<name>.json:
the same rows plus ref_chosen_1_logp, ref_chosen_2_logp, ref_rejected_1_logp and ref_rejected_2_logp.

    python methods/dco/ref_logprobs.py --dataset bmlama --model qwen                # every en-X file and joint.json
    python methods/dco/ref_logprobs.py --dataset bmlama --model qwen --names en-fr joint
"""
import argparse
import json
from pathlib import Path

import numpy as np

from clc.config import DATASETS, MODELS, TRAINING_DATASETS
from clc.data import pairs_path


def scored_path(data_dir: str | Path, dataset: str, model: str, name: str) -> Path:
    """Training rows of one model: the pairs with its reference log-probabilities."""
    return Path(data_dir) / "pairs" / dataset / model / f"{name}.json"


def texts(row: dict) -> list[str]:
    """The six texts scored for a row: each prompt alone and followed by each of its candidates."""
    return [row["prompt_1"], row["prompt_1"] + row["chosen_1"], row["prompt_1"] + row["rejected_1"],
            row["prompt_2"], row["prompt_2"] + row["chosen_2"], row["prompt_2"] + row["rejected_2"]]


def summed_logprob(prompt_logprobs) -> float:
    """Sum of the token log-probabilities of a vLLM prompt (the first token has none)."""
    return float(np.sum([next(iter(entry.values())).logprob for entry in prompt_logprobs if entry is not None]))


def reference_logps(sums: list[float]) -> dict[str, float]:
    """The four candidate log-probabilities of a row from the summed log-probabilities of its six texts."""
    return {"ref_chosen_1_logp": sums[1] - sums[0], "ref_chosen_2_logp": sums[4] - sums[3],
            "ref_rejected_1_logp": sums[2] - sums[0], "ref_rejected_2_logp": sums[5] - sums[3]}


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", required=True, choices=TRAINING_DATASETS)
    p.add_argument("--model", required=True, choices=list(MODELS), help="base model")
    p.add_argument("--names", nargs="+", default=None, help="pair files (default: every en-X file and joint)")
    p.add_argument("--data_dir", default="data")
    p.add_argument("--overwrite", action="store_true", help="recompute files that exist")
    p.add_argument("--tensor_parallel_size", type=int, default=None, help="default: all visible GPUs")
    p.add_argument("--download_dir", default=None, help="where vLLM stores model weights (default: HF cache)")
    return p.parse_args()


def main():
    args = parse_args()
    names = args.names or [f"en-{x}" for x in DATASETS[args.dataset].langs[1:]] + ["joint"]
    pending = [n for n in names
               if args.overwrite or not scored_path(args.data_dir, args.dataset, args.model, n).exists()]
    if not pending:
        print(f"{args.dataset}/{args.model}: all reference log-probabilities exist")
        return

    from vllm import SamplingParams

    from clc.scoring import build_llm

    # engine settings of the paper's run (data/precompute_logp_optimized.py)
    llm = build_llm(MODELS[args.model], max_model_len=7000, gpu_memory_utilization=0.80, max_num_seqs=100,
                    tensor_parallel_size=args.tensor_parallel_size, download_dir=args.download_dir)
    params = SamplingParams(max_tokens=1, temperature=0.0, logprobs=1, prompt_logprobs=0)
    for name in pending:
        with open(pairs_path(args.data_dir, args.dataset, name)) as f:
            rows = json.load(f)
        outputs = llm.generate([t for row in rows for t in texts(row)], params, use_tqdm=True)
        sums = [summed_logprob(out.prompt_logprobs) for out in outputs]
        scored = [{**row, **reference_logps(sums[6 * k:6 * k + 6])} for k, row in enumerate(rows)]
        path = scored_path(args.data_dir, args.dataset, args.model, name)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            json.dump(scored, f)
        print(f"{path}: {len(scored)} rows", flush=True)


if __name__ == "__main__":
    main()
