"""The command line, training settings, model loading, DPO recipe and checkpoint saving shared by the post-training
methods (methods/: MAPO, LIDR, CALM, DCO; App. A, Training details and Table 15).

Every method fine-tunes all parameters of the bf16 model for one epoch with a batch of 4 and fused AdamW, under the
Hugging Face Trainer defaults of the pinned versions (methods/README.md): linear learning-rate decay without warmup,
no weight decay, gradient clipping at 1.0, data-order seed 42. MAPO, LIDR and CALM use TRL's DPOTrainer (sigmoid
loss, prompts truncated to their last 512 tokens, 1,024 tokens in total); the reference model is the model training
starts from, whose log-probabilities of the pairs are computed once before training.

Checkpoints are saved to <checkpoints_dir>/<name>, with the name of the paper's checkpoint on the Hugging Face Hub
without the user (clc.config.checkpoint_name).
"""
import argparse
import os
import shutil
from pathlib import Path

from .config import DATASETS, MODELS, TRAINING_DATASETS

BATCH_SIZE = 4  # effective batch size of every method
TRAINING_ARGS = dict(  # shared by all methods, as in the paper's training scripts
    num_train_epochs=1,
    gradient_accumulation_steps=1,
    bf16=True,
    optim="adamw_torch_fused",
    logging_strategy="steps",
    logging_steps=100,
    save_strategy="no",
    report_to=[],
)
GEMMA3_PROCESSOR_FILES = ("preprocessor_config.json", "processor_config.json")


def parser(description: str, setups: tuple[str, ...] = ("bilingual", "joint")) -> argparse.ArgumentParser:
    """Command line shared by the training scripts of all methods."""
    p = argparse.ArgumentParser(description=description, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--setup", choices=setups, required=len(setups) > 1, default=setups[0] if len(setups) == 1 else None)
    p.add_argument("--dataset", required=True, choices=TRAINING_DATASETS, help="training dataset")
    p.add_argument("--model", required=True, choices=list(MODELS), help="base model")
    p.add_argument("--target", default=None, help="target language X of the en-X pair (bilingual)")
    p.add_argument("--data_dir", default="data")
    p.add_argument("--checkpoints_dir", default="checkpoints")
    p.add_argument("--overwrite", action="store_true", help="retrain if the checkpoint exists")
    return p


def targets(args) -> list[str]:
    """Target languages of a run: [--target] (bilingual) or every non-English language of the dataset (joint)."""
    langs = DATASETS[args.dataset].langs
    if args.setup == "joint":
        if args.target:
            raise SystemExit("--target is only used with --setup bilingual")
        return list(langs[1:])
    if args.target not in langs[1:]:
        raise SystemExit(f"--setup bilingual needs --target, one of: {' '.join(langs[1:])}")
    return [args.target]


def world_size() -> int:
    """Number of processes under torchrun (1 without): each process holds one model copy and a share of the batch."""
    return int(os.environ.get("WORLD_SIZE", "1"))


def load_model(path: str, device_map="auto"):
    """bf16 model and tokenizer (pad token: EOS if the tokenizer has none). device_map="auto" spreads the model over
    the visible GPUs."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    model = AutoModelForCausalLM.from_pretrained(path, torch_dtype=torch.bfloat16, device_map=device_map)
    tokenizer = AutoTokenizer.from_pretrained(path)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    return model, tokenizer


def save_checkpoint(trainer, output_dir: str | Path, model: str) -> None:
    """Save weights, config and tokenizer. Gemma3 checkpoints also get the base model's image-processor files, which
    vLLM needs to load them (the Trainer does not save them)."""
    trainer.save_model(str(output_dir))
    if model == "gemma" and trainer.is_world_process_zero():
        from huggingface_hub import hf_hub_download

        for name in GEMMA3_PROCESSOR_FILES:
            shutil.copyfile(hf_hub_download(MODELS["gemma"], name), Path(output_dir) / name)


def train_dpo(rows: list[dict], init: str, output_dir: str | Path, model: str, learning_rate: float, beta: float,
              rpo_alpha: float | None = None) -> None:
    """DPO on rows {"prompt", "chosen", "rejected"}, starting from and referencing `init`; saves to output_dir.

    rpo_alpha adds the NLL of the chosen completions (mean over their tokens in the batch) with this weight (LIDR).
    Under torchrun every process trains one model copy on BATCH_SIZE / processes rows of each batch.
    """
    from datasets import Dataset
    from trl import DPOConfig, DPOTrainer

    world = world_size()
    if BATCH_SIZE % world:
        raise ValueError(f"the batch of {BATCH_SIZE} must split evenly over {world} processes")
    device_map = {"": int(os.environ["LOCAL_RANK"])} if world > 1 else "auto"
    policy, tokenizer = load_model(init, device_map)
    args = DPOConfig(output_dir=str(output_dir), learning_rate=learning_rate, beta=beta, rpo_alpha=rpo_alpha,
                     precompute_ref_log_probs=True, per_device_train_batch_size=BATCH_SIZE // world, **TRAINING_ARGS)
    trainer = DPOTrainer(model=policy, ref_model=None, args=args, processing_class=tokenizer,
                         train_dataset=Dataset.from_list(rows))
    trainer.train()
    save_checkpoint(trainer, output_dir, model)
