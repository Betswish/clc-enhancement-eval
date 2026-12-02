"""DCO (Liu et al., 2026): direct consistency optimization on parallel candidate pairs (Sec. 3.2; App. A, Training
details and Table 15). Trains the paper's DCO checkpoints (Table 3; Secs. 4.2 and 5).

Each training row is one training question in two languages with two of its candidates at the same positions
(data/pairs/<dataset>/<name>.json, experiments/0_data/make_pairs.py) and the base model's log-probabilities of the
candidates (data/pairs/<dataset>/<model>/<name>.json, ref_logprobs.py). Bilingual: one model per en-X pair on its
5,000 rows (XCSQA 5,600); joint: one model on 30,000 rows (XCSQA 24,000) whose language pairs are drawn from all
pairs of the dataset's languages. Loss: dco_trainer.py, beta 1.0; learning rate 1e-5 (clc.training for the shared
settings). The model is spread over the visible GPUs (the paper used two 80 GB GPUs).

    python methods/dco/ref_logprobs.py --dataset bmlama --model qwen     # GPU (vLLM), once per dataset and model
    python methods/dco/train.py --setup bilingual --dataset bmlama --model qwen --target fr
    python methods/dco/train.py --setup joint --dataset bmlama --model qwen
"""
import json
from pathlib import Path

from clc.config import MODELS, checkpoint_name, is_trained
from clc.training import BATCH_SIZE, TRAINING_ARGS, load_model, parser, save_checkpoint, targets
from ref_logprobs import scored_path

LEARNING_RATE = 1e-5
BETA = 1.0


def main():
    args = parser(__doc__).parse_args()
    targets(args)  # checks --setup and --target
    x = args.target
    method = "dco_bi" if args.setup == "bilingual" else "dco_joint"
    output_dir = Path(args.checkpoints_dir) / checkpoint_name(method, args.dataset, args.model, x)
    if is_trained(output_dir) and not args.overwrite:
        print(f"{output_dir}: already trained")
        return
    with open(scored_path(args.data_dir, args.dataset, args.model, f"en-{x}" if x else "joint")) as f:
        rows = json.load(f)

    from datasets import Dataset
    from dco_trainer import DCOConfig, DCOTrainer

    model, tokenizer = load_model(MODELS[args.model])
    config = DCOConfig(output_dir=str(output_dir), learning_rate=LEARNING_RATE, beta=BETA,
                       per_device_train_batch_size=BATCH_SIZE, **TRAINING_ARGS)
    trainer = DCOTrainer(model=model, args=config, train_dataset=Dataset.from_list(rows), processing_class=tokenizer)
    print(f"{args.dataset} {args.model} {args.setup} DCO: {len(rows)} rows")
    trainer.train()
    save_checkpoint(trainer, output_dir, args.model)


if __name__ == "__main__":
    main()
