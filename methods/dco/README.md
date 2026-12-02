# DCO

Direct consistency optimization (Liu et al., 2026; Sec. 3.2; App. A, Training details and Table 15). A training row
is one training question in two languages with two of its candidates at the same positions; the loss aligns the
model's preference between the two candidates in the two languages, relative to the base model's preferences
(`dco_trainer.py` gives the formula). Learning rate 1e-5, beta 1.0. Shared training code, settings and environment:
`methods/README.md`.

```bash
python methods/dco/ref_logprobs.py --dataset bmlama --model qwen     # GPU (vLLM): base-model log-probabilities
python methods/dco/train.py --setup bilingual --dataset bmlama --model qwen --target fr
python methods/dco/train.py --setup joint --dataset bmlama --model qwen
```

| File | Content |
|---|---|
| `ref_logprobs.py` | log p(candidate given prompt) of both candidates in both languages under the base model (vLLM) |
| `dco_trainer.py` | the DCO trainer: the `SPOTrainer`/`SPOConfig` of the paper's TRL fork, reduced to the paper's configuration |
| `train.py` | training |

```
data/pairs/<dataset>/en-<x>.json, joint.json   training pairs (experiments/0_data/make_pairs.py): bilingual 5,000 per
                                               en-X pair (XCSQA 5,600); joint 30,000 (XCSQA 24,000) over all language pairs
data/pairs/<dataset>/<model>/<name>.json       the same rows with the base model's log-probabilities (ref_logprobs.py)
checkpoints/<paper checkpoint name>            e.g. seed0_sample5000_bmlama_Qwen-Qwen2.5-7B-Instruct_en-fr_DCO_1.0
```

The model is spread over the visible GPUs (`device_map="auto"`); one 80 GB GPU runs out of memory for the 7-8B
models (the paper used two).

The BMLAMA pairs come from the prompt + answer format of the dataset, which joins the text after the answer slot to
the answer without a space (`" forwardposition."`); the paper's checkpoints were trained on these texts, so the pairs
are kept as they are (MAPO, LIDR and CALM build their pairs from the cloze items, with the space).

The trainer keeps the fork's computation for the paper's settings (checked on CPU against the fork with tiny models:
identical weights after training): prompts get the tokenizer's BOS token and keep their last 512 tokens, candidates
get no EOS token, prompt + candidate keep their last 1,024 tokens. The reference log-probabilities are computed by
vLLM on the full prompts.
