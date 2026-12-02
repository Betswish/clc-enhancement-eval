# Culturally diverse knowledge: GEOMLAMA (Sec. 5.1)

Figure 2, Tables 6 and 7; App. B: Table 22. Models post-trained (or INCLINE and RTV fitted) on the culture-independent
BMLAMA, MMMLU and XCSQA are evaluated on GEOMLAMA in the target languages each source shares with it
(`clc.config.TRANSFER_TARGETS`):

- BMLAMA: en with zh, fa;  MMMLU and XCSQA: en with zh, hi, sw.

Two GEOMLAMA versions (`experiments/0_data/make_geomlama.py`):

- `geomlama`: each language asks about its own country without naming it (en: US, zh: China, hi: India, fa: Iran,
  sw: Kenya); 125 questions. Figure 2 uses all questions; Table 6 the answer-divergent ones (the gold answers of the
  two countries differ), Table 7 gives the subset sizes.
- `geomlama-grid`: the country is named, and every language asks about all five countries (625 questions); Table 22
  compares English and target-language prompts about the same country.

Target-language candidates are mapped to the English order before RankC and before comparing gold answers, and four
defective Hindi concepts are excluded (`clc/geomlama.py`).

| File | Purpose |
|---|---|
| `run.sh` | the evaluations of this section (GPU, vLLM), then the tables and Figure 2 |
| `tables.py` | the values of Figure 2 (with significance marks), Tables 7, 6 and 22 (CPU, under a minute) |
| `figure2.py` | Figure 2 (CPU; `figures/2_geomlama-cross.{pdf,png}`) |

Order of the steps (each skips results that exist):

```bash
bash experiments/0_data/run.sh
bash methods/rtv/run.sh                   # RTV and its reference base_hf, all settings
bash methods/incline/run.sh               # INCLINE (FFN) at sigma 0.1 and 0, INCLINE (hidden), all settings
bash experiments/3_geomlama/run.sh
```

Results (layout of `clc/scoring.py`; `<source>` is `bmlama`, `mmmlu` or `xcsqa`):

```
results/geomlama/<model>/{base,base_hf}/<lang>.json                    un-intervened models
results/geomlama-grid/<model>/base/<lang>.json
results/<source>_geomlama/<model>/{mapo_bi,lidr_bi,dco_bi}/en-<x>/{en,<x>}.json
results/<source>_geomlama/<model>/{incline_ffn_bi,incline_ffn_bi_sigma0,incline_hidden_bi}/en-<x>/<x>.json
results/<source>_geomlama/<model>/rtv_joint/<lang>.json
results/<source>_geomlama-grid/<model>/{mapo_bi,lidr_bi,dco_bi}/en-<x>/{en,<x>}.json
```

Each method is compared with the un-intervened model scored the same way: `base` (MAPO, LIDR, DCO), the same INCLINE
run at sigma 0 (INCLINE (FFN); English is never intervened and comes from `base`), or `base_hf` (INCLINE (hidden),
RTV). The figure shows the inference-time methods as the base model plus that change. These comparisons are the same
in default and legacy mode.

The inference-time results depend on the mode of `methods/` (`LEGACY=1` reproduces the submitted numbers): by default
INCLINE (FFN), INCLINE (hidden) and RTV do not intervene on the prompts that start with the mask (en 2, zh 15, hi 4,
fa 15, sw 2 of 125; INCLINE never intervenes on English), which the submitted runs intervened on at their first token
(`methods/incline`, `methods/rtv`); RTV fitted on BMLAMA also depends on the BMLAMA texts of its fit and dev items.
The post-trained models score GEOMLAMA the same way in both modes.
