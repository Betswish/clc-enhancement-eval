# Methods

One folder per evaluated method (Sec. 3.2; App. A, Training details and A.4). The post-training methods write
checkpoints, which `experiments/` evaluates; the inference-time methods score the test sets themselves and write into
the result layout of `clc/scoring.py`.

| Method | Folder | Kind | Setups | Results in the paper |
|---|---|---|---|---|
| INCLINE (FFN), INCLINE (hidden) | `incline/` | inference-time representation alignment | bilingual en-X | Tables 3, 19, 21; Figures 1, 2 |
| RTV | `rtv/` | inference-time recall and translation vectors | one vector set per model and dataset | Tables 3, 16, 19, 20, 21; Figures 1, 2 |
| MAPO | `mapo/` | English-pivot preference optimization (DPO) | bilingual, joint | Tables 3, 5, 6, 18-22; Figures 1, 2 |
| LIDR | `lidr/` | English-pivot DPO in both directions + NLL, 2 iterations | bilingual, joint | as MAPO |
| CALM | `calm/` | DPO towards the multilingual majority answer | joint | Tables 3, 4, 19, 20 |
| DCO | `dco/` | direct consistency optimization | bilingual, joint | as MAPO; Tables 9, 10 (BLEnD) |

The reproduction of the original INCLINE result (Table 17) is in `experiments/1_in_domain/incline_reproduction/`.

## Shared parts of the post-training methods

| File | Used by | Content |
|---|---|---|
| `predict.py` | MAPO, LIDR, CALM | ranks the candidates of every training question with the evaluation scorer (vLLM, `clc.scoring`) |
| `clc/preference.py` | MAPO, LIDR, CALM | training items, top-1 answers, DPO rows from the cloze items, MAPO pairs |
| `clc/training.py` | all four | command line, training settings, DPO recipe, model loading, checkpoint saving |
| `experiments/1_in_domain/train.sh` | all four | trains all 441 checkpoints of the paper |

```
data/train_predictions/<dataset>/<model>/<name>[/en-<x>]/<lang>.json   rankings of the training split (clc.scoring.LangResult)
data/preference/<dataset>/<model>/<name>/<file>.json                  DPO rows {"prompt", "chosen", "rejected"}
data/pairs/<dataset>/<model>/<name>.json                              DCO rows with reference log-probabilities
checkpoints/<checkpoint name>                                         trained models
```

Checkpoint folders carry the names of the paper's checkpoints on the Hugging Face Hub without the user
(`clc.config.checkpoint_name`), e.g. `checkpoints/seed0_sample5000_bmlama_Qwen-Qwen2.5-7B-Instruct_en-fr_MAPO_5e-06`.
The evaluation scripts load a checkpoint from `--checkpoints_dir` (default `checkpoints/`) if it holds trained
weights, and from the Hub otherwise.

## Training settings (Table 15)

All methods fine-tune all parameters of the bf16 base model for one epoch with batch size 4, fused AdamW with a
linearly decaying learning rate (no warmup) and the other Hugging Face Trainer defaults (seed 42). MAPO, LIDR and CALM
use TRL's `DPOTrainer` (sigmoid loss, reference = the model training starts from, prompt <= 512 and sequence <= 1,024
tokens); DCO has its own trainer (`dco/dco_trainer.py`).

| Method | Learning rate | beta | Other |
|---|---|---|---|
| MAPO | 5e-6 | 0.1 | |
| LIDR | 5e-6 | 0.1 | NLL of the chosen answers (weight 1); 2 iterations |
| CALM | 1e-6 | 0.1 | joint only |
| DCO | 1e-5 | 1.0 | constrained loss |

## Environment

`requirements.txt` at the top level pins the training stack: PyTorch 2.7.1, Transformers 4.55.0, Accelerate 1.10.0,
vLLM 0.10.1.1 and TRL at upstream commit
[`39faf36a`](https://github.com/huggingface/trl/commit/39faf36a91e25d0b333eb9ef3dc9ebd3dd270aa2). The paper's
checkpoints were trained with a fork of TRL 0.23.0.dev0, which is that commit plus the DCO trainer (ported to
`dco/dco_trainer.py`); its `DPOTrainer` differs from upstream only in two skipped memory clean-up calls and the model
card. Do not substitute the `trl==0.23.0` release: it requires Transformers >= 4.56.1 and treats Gemma3 as a vision
model in `DPOTrainer`.

Transformers versions, as recorded in the training arguments saved with the checkpoints: 4.55.0 for LIDR and the
joint DCO models, 4.57.x (patch version unknown) for MAPO, CALM and the bilingual DCO models. The training settings
are the same in both; model code and Trainer internals may differ slightly.

Gemma3 checkpoints also get the base model's `preprocessor_config.json` and `processor_config.json` (downloaded from
the gated `google/gemma-3-4b-it`), which vLLM needs to load them.
