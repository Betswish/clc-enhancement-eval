"""DCO trainer (Liu et al., 2026; Sec. 3.2; App. A, Training details and Table 15): the SPOTrainer and SPOConfig of the
paper's TRL fork (trl/trainer/spo_trainer.py, spo_config.py, on TRL 0.23.0.dev0), reduced to the configuration used
for the paper: decoder-only models, reference log-probabilities precomputed in the data (ref_logprobs.py), the
constrained loss (constrained_logp=True), equal weight on both languages, no PEFT/DeepSpeed/evaluation.

A training row holds one question in two languages and two of its candidates at the same positions in both
("chosen" and "rejected" are only names; data/pairs, experiments/0_data/make_pairs.py):

    prompt_1, chosen_1, rejected_1, prompt_2, chosen_2, rejected_2,
    ref_chosen_1_logp, ref_rejected_1_logp, ref_chosen_2_logp, ref_rejected_2_logp

With d_i = log p(chosen_i | prompt_i) - log p(rejected_i | prompt_i) under the model and o_i the same difference under
the reference model, the loss of a row is

    | beta (d_1 - o_1) + (d_2 - o_2) / beta - (o_1 + o_2) | + | beta (d_1 - o_1) - (d_2 - o_2) / beta - (o_2 - o_1) |,

which for beta = 1 (the paper) is |d_1 + d_2 - 2 (o_1 + o_2)| + |d_1 - d_2|. Prompts get the tokenizer's BOS token
(if it has one) and keep their last 512 tokens; the candidates get no EOS token; prompt + candidate keep their last
1,024 tokens. The batch loss is the mean over rows.
"""
from collections import defaultdict
from dataclasses import dataclass, field

import torch
from transformers import Trainer, TrainingArguments
from transformers.data.data_collator import DataCollatorMixin
from trl.trainer.utils import disable_dropout_in_model, flush_left, pad, pad_to_length, selective_log_softmax

TEXTS = ("prompt_1", "chosen_1", "rejected_1", "prompt_2", "chosen_2", "rejected_2")
REFERENCE = ("ref_chosen_1_logp", "ref_chosen_2_logp", "ref_rejected_1_logp", "ref_rejected_2_logp")


@dataclass
class DCOConfig(TrainingArguments):
    """Training arguments plus the DCO settings (defaults: the paper's)."""

    beta: float = field(default=1.0, metadata={"help": "Weight of language 1's term, 1/beta that of language 2."})
    max_prompt_length: int = field(default=512, metadata={"help": "Prompts keep their last tokens."})
    max_length: int = field(default=1024, metadata={"help": "Prompt + candidate keep their last tokens."})
    disable_dropout: bool = field(default=True, metadata={"help": "Disable dropout in the model."})


def dco_loss(chosen_1, rejected_1, chosen_2, rejected_2, ref_chosen_1, ref_rejected_1, ref_chosen_2, ref_rejected_2,
             beta: float, device) -> torch.Tensor:
    """Loss of every row from the summed log-probabilities of the candidates under the model and the reference."""
    offset_1 = (ref_chosen_1 - ref_rejected_1).to(device)
    offset_2 = (ref_chosen_2 - ref_rejected_2).to(device)
    reward_1 = beta * (chosen_1 - ref_chosen_1 - rejected_1 + ref_rejected_1).to(device)
    reward_2 = (1.0 / beta) * (chosen_2 - ref_chosen_2 - rejected_2 + ref_rejected_2).to(device)
    return (torch.abs(reward_1 + reward_2 - (offset_1 + offset_2))
            + torch.abs(reward_1 - reward_2 - (offset_2 - offset_1)))


def tokenize_row(row: dict, tokenizer, max_prompt_length: int) -> dict:
    """Token ids of the six texts (BOS before each prompt, prompts truncated from the left) and the reference
    log-probabilities."""
    out = {f"{key}_input_ids": tokenizer(row[key], add_special_tokens=False)["input_ids"] for key in TEXTS}
    for key in ("prompt_1_input_ids", "prompt_2_input_ids"):
        if tokenizer.bos_token_id is not None:
            out[key] = [tokenizer.bos_token_id] + out[key]
        out[key] = out[key][-max_prompt_length:]
    out.update({f"{key}s": row[key] for key in REFERENCE})  # ref_chosen_1_logp -> ref_chosen_1_logps, ...
    return out


@dataclass
class DataCollatorForDCO(DataCollatorMixin):
    """Pads the prompts of both languages together on the left and each candidate column on the right."""

    pad_token_id: int
    return_tensors: str = "pt"

    def torch_call(self, examples: list[dict]) -> dict[str, torch.Tensor]:
        ids = {key: [torch.tensor(ex[f"{key}_input_ids"]) for ex in examples] for key in TEXTS}
        masks = {key: [torch.ones_like(t) for t in ids[key]] for key in TEXTS}
        n = len(examples)
        out = {}
        prompts = pad(ids["prompt_1"] + ids["prompt_2"], padding_value=self.pad_token_id, padding_side="left")
        prompt_masks = pad(masks["prompt_1"] + masks["prompt_2"], padding_value=0, padding_side="left")
        out["prompt_1_input_ids"], out["prompt_2_input_ids"] = prompts[:n], prompts[n:]
        out["prompt_1_attention_mask"], out["prompt_2_attention_mask"] = prompt_masks[:n], prompt_masks[n:]
        for key in ("chosen_1", "chosen_2", "rejected_1", "rejected_2"):
            out[f"{key}_input_ids"] = pad(ids[key], padding_value=self.pad_token_id)
            out[f"{key}_attention_mask"] = pad(masks[key], padding_value=0)
        for key in REFERENCE:
            out[f"{key}s"] = torch.tensor([torch.tensor(ex[f"{key}s"]) for ex in examples])  # float32, as the fork
        return out


class DCOTrainer(Trainer):
    """Hugging Face Trainer with the DCO loss; the data are rows as described in the module docstring."""

    def __init__(self, model, args: DCOConfig, train_dataset, processing_class):
        self.beta = args.beta
        self.max_length = args.max_length
        self.padding_value = processing_class.pad_token_id
        if args.disable_dropout:
            disable_dropout_in_model(model)
        self._stored_metrics = defaultdict(lambda: defaultdict(list))
        model.warnings_issued["estimate_tokens"] = True  # no "input_ids" column to count tokens from
        train_dataset = train_dataset.map(tokenize_row, remove_columns=list(TEXTS), fn_kwargs={
            "tokenizer": processing_class, "max_prompt_length": args.max_prompt_length})
        super().__init__(model=model, args=args, data_collator=DataCollatorForDCO(self.padding_value),
                         train_dataset=train_dataset, processing_class=processing_class)
        self.model_accepts_loss_kwargs = False  # the loss is computed here: let the Trainer scale it

    def _set_signature_columns_if_needed(self):
        if self._signature_columns is None:
            self._signature_columns = [f"{key}_input_ids" for key in TEXTS] + [f"{key}s" for key in REFERENCE]

    def concatenated_forward(self, model, batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        """Summed log-probabilities of chosen_1, rejected_1, chosen_2 and rejected_2 given their prompts, from one
        forward pass over the four prompt + candidate sequences of every row."""
        n = batch["prompt_1_input_ids"].shape[0]
        prompt_ids = torch.cat([batch["prompt_1_input_ids"]] * 2 + [batch["prompt_2_input_ids"]] * 2, dim=0)
        prompt_mask = torch.cat([batch["prompt_1_attention_mask"]] * 2 + [batch["prompt_2_attention_mask"]] * 2, dim=0)
        columns = ("chosen_1", "rejected_1", "chosen_2", "rejected_2")
        length = max(batch[f"{key}_input_ids"].shape[1] for key in columns)
        completion_ids = torch.cat([pad_to_length(batch[f"{key}_input_ids"], length, pad_value=self.padding_value)
                                    for key in columns])
        completion_mask = torch.cat([pad_to_length(batch[f"{key}_attention_mask"], length, pad_value=0)
                                     for key in columns])

        input_ids = torch.cat((prompt_ids, completion_ids), dim=1)
        attention_mask = torch.cat((prompt_mask, completion_mask), dim=1)
        loss_mask = torch.cat((torch.zeros_like(prompt_mask), completion_mask), dim=1)  # score the candidates only
        attention_mask, input_ids, loss_mask = flush_left(attention_mask, input_ids, loss_mask)
        input_ids = input_ids[:, -self.max_length:]
        attention_mask = attention_mask[:, -self.max_length:]
        loss_mask = loss_mask[:, -self.max_length:]

        logits = model(input_ids, attention_mask=attention_mask).logits
        labels = torch.roll(input_ids, shifts=-1, dims=1)
        loss_mask = torch.roll(loss_mask, shifts=-1, dims=1).bool()
        labels[~loss_mask] = 0  # dummy token, masked below
        per_token_logps = selective_log_softmax(logits, labels)
        per_token_logps[~loss_mask] = 0
        logps = torch.roll(per_token_logps, shifts=1, dims=1).sum(-1)
        return {key: logps[k * n:(k + 1) * n] for k, key in enumerate(columns)}

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        logps = self.concatenated_forward(model, inputs)
        losses = dco_loss(logps["chosen_1"], logps["rejected_1"], logps["chosen_2"], logps["rejected_2"],
                          inputs["ref_chosen_1_logps"], inputs["ref_rejected_1_logps"],
                          inputs["ref_chosen_2_logps"], inputs["ref_rejected_2_logps"],
                          beta=self.beta, device=self.accelerator.device)
        same_preference = ((logps["chosen_1"] > logps["rejected_1"]) & (logps["chosen_2"] > logps["rejected_2"])) | (
            (logps["chosen_1"] <= logps["rejected_1"]) & (logps["chosen_2"] <= logps["rejected_2"]))
        metrics = {"rewards/consistencies": self.accelerator.gather_for_metrics(same_preference.float()).mean().item()}
        for key, value in metrics.items():
            self._stored_metrics["train"][key].append(value)
        loss = losses.mean().to(self.args.device)
        return (loss, metrics) if return_outputs else loss

    def log(self, logs: dict[str, float], start_time: float | None = None) -> None:
        """Adds the mean of the stored metrics (share of rows ranked the same way in both languages) to the logs."""
        train_eval = "train" if "loss" in logs else "eval"
        for key, values in self._stored_metrics[train_eval].items():
            logs[key] = torch.tensor(values).mean().item()
        del self._stored_metrics[train_eval]
        return super().log(logs, start_time)
