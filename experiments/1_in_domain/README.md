# Step 1: in-domain evaluation (Sec. 4.1)

Table 3; App. B: Tables 19 and 20. Base models, the post-trained checkpoints (trained and tested on BMLAMA, MMMLU or
XCSQA) and the inference-time methods (fitted on the same training split) on the in-domain test splits.

| File | Purpose |
|---|---|
| `train.sh` | trains all 441 post-trained checkpoints (optional: the evaluation falls back to the Hub) |
| `evaluate.py` | scores a base model or a checkpoint with vLLM (also used by steps 2 and 3) |
| `run.sh` | the base models and all checkpoints of this section (GPU), then `tables.py` |
| `tables.py` | Tables 3, 19 and 20 (CPU, about 4 minutes, 6 GB of memory) |
| `incline_reproduction/` | Table 17: INCLINE reproduced on XCOPA with BLOOMZ-7B1-MT |

```bash
bash experiments/1_in_domain/train.sh     # optional; GPU, a few hundred GPU-hours; writes checkpoints/
bash methods/rtv/run.sh                   # RTV and base_hf, every setting of the paper; then Table 16
bash methods/incline/run.sh               # INCLINE (FFN) at sigma 0.1 and 0, INCLINE (hidden), every setting
bash experiments/1_in_domain/run.sh       # vLLM scoring, then Tables 3, 19, 20
python experiments/1_in_domain/tables.py [--legacy]
```

`evaluate.py` scores any base model or checkpoint on a dataset's test split:

```bash
python experiments/1_in_domain/evaluate.py --dataset bmlama --model qwen                             # base model
python experiments/1_in_domain/evaluate.py --dataset bmlama --model qwen --method dco_bi --target fr  # en-fr DCO
python experiments/1_in_domain/evaluate.py --dataset bmlama --model qwen --method calm_joint          # joint CALM
python experiments/1_in_domain/evaluate.py --dataset bmlama --model qwen --method mine_joint --checkpoint ckpt/
```

The paper's checkpoints are loaded from `--checkpoints_dir` (default `checkpoints/`) if `train.sh` has trained them,
otherwise from the Hugging Face Hub (names: `clc.config.checkpoint_name`).

## Scoring and results

Each candidate is filled into the prompt's `<mask>` slot and scored by its average negative log-likelihood over the
whole text (vLLM, bf16; `clc/scoring.py`); MMMLU and XCSQA score the option letter after the full multiple-choice
prompt. Candidates are ranked by increasing NLL. Accuracy is top-1 accuracy (GEOMLAMA, which can have several gold
answers: the share of gold answers among the top-|gold| candidates). CLC is RankC (App. A) between the English and the
target-language ranking of the same question.

```
results/<setting>/<model>/<method>/<lang>.json          one model for all languages (base model, joint methods, RTV)
results/<setting>/<model>/<method>/en-<x>/<lang>.json   one model per en-X pair (bilingual methods, INCLINE)
```

- `<setting>`: the evaluation dataset (`bmlama`, `mmmlu`, `xcsqa`, `geomlama`, ...) for base models and in-domain
  runs; `<train>_<eval>` for models trained or fitted on another dataset (e.g. `bmlama_mmmlu`).
- `<model>`: `qwen`, `gemma`, `aya`.
- `<method>`: `base` (base model), `base_hf` (base model under the Hugging Face scorer of INCLINE (hidden) and RTV),
  `incline_ffn_bi`, `incline_ffn_bi_sigma0`, `incline_hidden_bi`, `rtv_joint`, `calm_joint`, `mapo_bi`, `mapo_joint`,
  `lidr_bi`, `lidr_joint`, `dco_bi`, `dco_joint` (`dco_joint` = the all-pairs model of the paper).
- A file holds `ids` (dataset rows), `gold` (positions of the gold answers in the candidate list), `ranked`
  (candidate positions by increasing NLL), `nll` (the NLLs in that order), `accuracy` and free-form `meta`. Results
  are aligned by id, never by position.
- INCLINE does not intervene on English, so its pair folders hold the target language only; the English side is the
  reference model's (`clc.config.reference`).

Every method is compared with the un-intervened model under the same scorer (`clc.config.compared_with`): `base` for
the post-trained models, `base_hf` for INCLINE (hidden) and RTV, and INCLINE (FFN)'s own run at sigma 0. `--legacy`
compares INCLINE (FFN) with `base`, as the submitted paper did. Changes are tested with a 95% paired bootstrap over
test questions (10,000 resamples, all language versions of a question resampled together; `clc/bootstrap.py`).

Other tables of this section: Table 4 (CALM's training pairs) is printed by `methods/calm/table4.py`, Table 15
(training settings) is documented in `methods/README.md`, Table 16 (RTV configurations) is printed by
`methods/rtv/table16.py`, and Table 17 by `incline_reproduction/`.
