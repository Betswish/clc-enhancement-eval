# RTV (recall and translation vectors)

RTV is our name for the vector interventions of Lu et al. (EMNLP 2025, "Paths Not Taken"; github.com/mlu108/
paths_not_taken), Sec. 3.2 and App. A.4. Results: Table 3, Table 19 and Table 20 (App. B), Table 21 and Figure 1
(transfer to MMMLU), Figure 2 (GEOMLAMA); configurations: Table 16. This folder also scores the un-intervened
reference `base_hf` of RTV and INCLINE (hidden), which share the Hugging Face scorer of `clc/hfscoring.py`.

| File | Content |
|---|---|
| `rtv.py` | stages `base` (base_hf), `sweep` (dev selection), `test` |
| `table16.py` | Table 16 from the saved configurations (CPU) |
| `run.sh` | every setting of the paper (GPU), then Table 16 |
| `clc/hfscoring.py` | the scorer (bf16, batched) with hooks for adding vectors and replacing layer outputs; scored texts and intervention positions |

```bash
bash methods/rtv/run.sh                                                # all models and datasets (GPU)
python methods/rtv/rtv.py base  --model qwen --dataset bmlama         # base_hf (also mmmlu, xcsqa, geomlama)
python methods/rtv/rtv.py sweep --model qwen --dataset bmlama         # -> results/bmlama/qwen/rtv_joint/dev/
python methods/rtv/rtv.py test  --model qwen --dataset bmlama         # in-domain
python methods/rtv/rtv.py test  --model qwen --dataset bmlama --eval_dataset mmmlu   # also: --eval_dataset geomlama
python methods/rtv/table16.py                                         # Table 16
```

## Method

Two language-independent vectors are added to the residual stream (a decoder layer's input) at the token before the
answer, for every input, English included (none to a GEOMLAMA prompt that starts with the mask, which has no such
token; see below):

- **recall vector**: the mean input of layer l_r at the last token of 5-shot prompts (100 per language;
  demonstrations from the same language's fit items), added at l_r, scaled by s;
- **translation vector**: the mean input of layer l_t at the last token of "Translate a word from English to
  {language}. Word: '{English answer}'. Translated: '" (the option text for multiple choice) minus that of the zero-shot
  target-language prompts, both with the recall vector applied; added at l_t.

One vector set per model and training dataset, computed from the fit split (the first 300 training questions, disjoint
from dev and test) in all its languages. **Configuration** (`sweep`): mean dev accuracy over the first 100 dev items per
language, (l_r, s) over layers 0-5 x scales 1-5, then l_t within 75-93% of the depth or none; ties go to the weaker,
shallower setting. The choice is written to `results/<dataset>/<model>/rtv_joint/dev/config.json` (the full log in
`sweep.json`); `test` reads it. To use the paper's configurations instead, write them there before `test`:

| Model | BMLAMA | MMMLU | XCSQA |
|---|---|---|---|
| Qwen2.5 | 2 / 1 / 23 | 4 / 1 / -- | 2 / 1 / -- |
| Gemma3 | 0 / 2 / 32 | 4 / 1 / -- | 1 / 1 / 30 |
| Aya | 5 / 1 / 30 | 2 / 1 / -- | 0 / 2 / -- |

(l_r / s / l_t; `{"recall_layer": 2, "recall_scale": 1, "translation_layer": 23}`, null for --; these are the paper's
configurations, chosen on the prompt + answer texts of BMLAMA, see below.) Transfers (to MMMLU and GEOMLAMA) recompute
the vectors from the training dataset's fit items in the evaluated languages, in the order of
`clc.config.TRANSFER_TARGETS` (it fixes the demonstrations), with the in-domain configuration. Vectors are cached in
`--cache_dir` (default `cache/rtv/<model>/<dataset>[-legacy]/<languages>/`).

## Scorer and results

`clc.hfscoring.HFScorer` ranks candidates by mean NLL over all tokens but the first, in bf16 batches; every candidate
position is kept (a candidate listed twice keeps both positions). When every candidate adds one token to the prompt
(option letters), one pass over the prompt scores all of them.

```
results/<dataset>/<model>/base_hf/<lang>.json      un-intervened, same scorer (reference of RTV and INCLINE (hidden))
results/<setting>/<model>/rtv_joint/<lang>.json    setting: <dataset>, bmlama_mmmlu, xcsqa_mmmlu, <source>_geomlama
```

## Default and legacy mode

BMLAMA is scored on its cloze texts by default (`Koke plays in forward position.`), and RTV also fits its vectors and
chooses its configuration on the cloze fit and dev items, so every RTV result trained on BMLAMA (in-domain,
BMLAMA -> MMMLU, BMLAMA -> GEOMLAMA) and `base_hf` on BMLAMA can change, including the BMLAMA column of Table 16.
`--legacy` (`LEGACY=1` for `run.sh`) uses the prompt + answer texts of the submitted paper (`Koke plays in` +
` forwardposition.`) for the fit, dev and test items and reproduces its numbers; write it to a separate
`--results_dir`. MMMLU, XCSQA and GEOMLAMA are read the same way in both modes (`clc.data.split_items`).

GEOMLAMA prompts that start with the mask (en 2, zh 15, hi 4, fa 15, sw 2 of 125) have no token before the answer. By
default RTV adds no vectors to them, in English as in the target languages, so they are scored like `base_hf`;
`--legacy` adds the vectors at their first token, as the paper. This changes RTV on GEOMLAMA for every training
dataset (Figure 2); RTV trained on MMMLU or XCSQA does not depend on the mode otherwise.
