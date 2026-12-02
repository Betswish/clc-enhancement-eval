"""Final-token hidden states of the GEOMLAMA probe questions at every layer (Sec. 5.2, Table 8 and Figure 3). GPU.

For each en-X pair (data/separability, prepare_data.py), encodes the English prompts and then the target-language
prompts (each with its <mask> slot, in batches of 8, right padding) with the base model in bf16 and keeps the hidden
state of the last non-padding token after every decoder layer (Hugging Face `hidden_states[1..N]`; the last entry
includes the final norm). Writes results/separability/<model>/en-<x>.npz: labels, topics, ids and per layer the
concatenated [English; target] states (fp32), read by permutation_test.py and plot_figure3.py.

    python experiments/4_separability/extract_features.py --model qwen [--pairs zh hi fa sw]
"""
import argparse

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from clc.config import MODELS
from separability import PAIRS, combine, features_path, read_items, save_features, text


def load_model(model_id: str, dtype: str = "bfloat16"):
    """Model and tokenizer as for the paper (pad = EOS if the tokenizer has no pad token; right padding)."""
    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=getattr(torch, dtype), device_map="auto",
                                                 trust_remote_code=True)
    return model.eval(), tokenizer


@torch.no_grad()
def final_token_states(model, tokenizer, texts: list[str], batch_size: int = 8, max_length: int = 512) -> np.ndarray:
    """Hidden states of each text's last token: array [N + 1, len(texts), hidden] (index 0: embeddings)."""
    device = next(model.parameters()).device
    out = []
    for start in range(0, len(texts), batch_size):
        enc = tokenizer(texts[start:start + batch_size], return_tensors="pt", padding=True, truncation=True,
                        max_length=max_length).to(device)
        hidden = model(**enc, output_hidden_states=True).hidden_states
        last = enc["attention_mask"].sum(dim=1) - 1
        rows = torch.arange(len(last))
        out.append(np.stack([h[rows.to(h.device), last.to(h.device)].float().cpu().numpy() for h in hidden]))
    return np.concatenate(out, axis=1)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True, choices=sorted(MODELS))
    parser.add_argument("--pairs", nargs="+", default=list(PAIRS), help="target languages")
    parser.add_argument("--data_dir", default="data")
    parser.add_argument("--results_dir", default="results")
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--max_length", type=int, default=512)
    parser.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float16", "float32"])
    args = parser.parse_args()
    model, tokenizer = load_model(MODELS[args.model], args.dtype)
    for lang in args.pairs:
        items = read_items(args.data_dir, lang)
        h_en, h_x = (final_token_states(model, tokenizer, [text(it[key]) for it in items], args.batch_size,
                                        args.max_length) for key in ("prompt_en", "prompt_x"))
        layers = {k: combine(h_en[k], h_x[k]) for k in range(1, len(h_en))}
        path = features_path(args.results_dir, args.model, lang)
        save_features(path, items, layers)
        print(f"en-{lang}: {len(items)} questions, {len(layers)} layers, {layers[1].shape[1]} features -> {path}")


if __name__ == "__main__":
    main()
