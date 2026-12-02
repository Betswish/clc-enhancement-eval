# INCLINE (inference-time representation alignment)

INCLINE (Wang et al., ACL 2025) in the two variants of the paper (Sec. 3.2; App. A.4): **INCLINE (FFN)** intervenes on
each layer's feed-forward output, as the official code does for non-BLOOM models; **INCLINE (hidden)** on the
decoder-layer outputs (hidden states), which is what the official code changes in BLOOM. Results: Table 3, Table 19
(App. B), Table 21 and Figure 1 (transfer to MMMLU), Figure 2 (GEOMLAMA). The reproduction of the original XCOPA result
(Table 17) is in `experiments/1_in_domain/incline_reproduction/`.

| File | Content |
|---|---|
| `ffn.py` | INCLINE (FFN): fitting and test-time intervention, full precision, its own scorer |
| `hidden.py` | INCLINE (hidden): fitting and intervention, with the scorer shared with RTV (`clc/hfscoring.py`) |
| `incline_common.py` | alignment data, settings, command line, the fit-and-score loop of both variants |
| `run.sh` | every setting of the paper, both variants (GPU) |

```bash
bash methods/incline/run.sh                       # all models and training datasets (GPU)
python methods/incline/ffn.py --model qwen --train_dataset bmlama --sigmas 0.1 0     # in-domain + transfers
python methods/incline/hidden.py --model qwen --train_dataset xcsqa --datasets xcsqa --targets zh
```

## Method

- **Alignment data**: the first 500 en-X training pairs (`data/pairs/<dataset>/en-<x>.json`, the DCO pairs in
  training order; only the prompts are used). Odd-indexed pairs are encoded as "X en" (source) and "en en" (target).
- **Fit**: per layer, the representation averaged over the tokens of each sentence, and the least-squares matrix
  W with A W ~ B (A: target language, B: English; 500 sentences, so the minimum-norm solution). FFN: numpy's
  `lstsq` on the fp32 MLP outputs; hidden: `pinv(A) B` in float64 on the bf16 model's layer outputs.
- **Test**: an un-intervened pass over the text before the answer gives h at its last token; while each candidate is
  scored, every layer's representation at the token before the answer is replaced by h + sigma * h W, sigma = 0.1.
  Only target-language inputs are intervened on: English is never changed, so runs store the target language only.
- **Scoring**: FFN uses its own scorer (fp32, one forward pass per candidate, mean NLL over all tokens but the first);
  hidden uses the batched bf16 scorer of RTV.

## Results and references

```
results/<setting>/<model>/incline_ffn_bi/en-<x>/<x>.json          sigma 0.1
results/<setting>/<model>/incline_ffn_bi_sigma0/en-<x>/<x>.json   FFN pipeline at sigma 0 (the reference of INCLINE (FFN))
results/<setting>/<model>/incline_hidden_bi/en-<x>/<x>.json       sigma 0.1
```

`<setting>` = the training dataset in-domain, `bmlama_mmmlu`, `xcsqa_mmmlu`, `<source>_geomlama` for the transfers
(target languages: all in-domain; the shared ones for transfers, `clc.config.TRANSFER_TARGETS`). Other strengths go
to `<method>_sigma<sigma>`; a run scores only the strengths whose results are missing. Each variant is compared with
the un-intervened model under its own scorer (`clc.config.compared_with`); English always comes from the reference
run:

| Variant | Compared with (default) | Submitted paper (`--legacy` for the tables) |
|---|---|---|
| INCLINE (FFN) | its own run at sigma 0, every setting; English from `base` | in-domain and MMMLU: `base` (vLLM); GEOMLAMA: sigma 0 |
| INCLINE (hidden) | `base_hf` (`methods/rtv/rtv.py base`, same scorer); `run.sh` scores it | the same |

The vLLM `base` scores bf16 texts in batches, INCLINE (FFN) fp32 texts one by one, so the paper's in-domain and MMMLU
changes of INCLINE (FFN) mix the intervention with the scorer difference (on BMLAMA also with the text format below);
the sigma-0 run removes both. `run.sh` runs sigma 0.1 and 0 in every setting (`--sigmas 0.1 0`), with `LEGACY=1`
sigma 0 on GEOMLAMA only.

## Default and legacy mode

`--legacy` (`LEGACY=1` for `run.sh`) reproduces the submitted paper; write its results to a separate `--results_dir`.

- **BMLAMA texts.** By default BMLAMA is scored on its cloze texts (`Koke plays in forward position.`), like every
  other method; the mask is filled, and the intervention sits on the last token before it. Legacy: the prompt + answer
  texts of the submitted paper (`Koke plays in` + ` forwardposition.`, intervention on the last prompt token). MMMLU,
  XCSQA and GEOMLAMA are scored the same way in both modes, and the fitted matrices do not depend on the mode (the
  pair prompts are the same).
- **GEOMLAMA prompts that start with the mask** (en 2, zh 15, hi 4, fa 15, sw 2 of 125): no token precedes the answer.
  By default neither variant intervenes on them, so INCLINE (FFN) scores them the same at every sigma and INCLINE
  (hidden) scores them like `base_hf`. Legacy, as the paper, replaces their first token with the representation of
  the last token of the whole prompt, which changes the model even at sigma 0 (for INCLINE (hidden) this enters the
  comparison with `base_hf`; INCLINE (FFN)'s sigma-0 reference does the same replacement).
- **INCLINE (FFN) comparison**: see the table above (a choice of the tables, not of the scores).

## Cost

INCLINE (FFN) is the slow one: one fp32 forward pass per candidate, about 2 A100-hours per MMMLU language and model
at one strength (minutes for BMLAMA, XCSQA and GEOMLAMA); the default sigma-0 reference doubles that. Its cache
(`--cache_dir`, default `cache/incline_ffn/<dataset>/<model>/en-<x>/`) holds the token-averaged MLP outputs
(`acts_x.npy`, `acts_en.npy`, 0.2 GB each for Qwen2.5) and the matrices (`matrices.npy`, 1.4 GB for Qwen2.5). INCLINE
(hidden) fits in memory and scores in batches.
