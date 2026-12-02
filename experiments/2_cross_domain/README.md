# Cross-domain generalization (Sec. 4.2)

Figure 1 and Table 5; App. B: Tables 18 and 21. The bilingual en-X models post-trained on BMLAMA or XCSQA (the
checkpoints of the in-domain evaluation), and INCLINE and RTV fitted on these datasets, are evaluated on MMMLU in the
languages both datasets share (`clc.config.TRANSFER_TARGETS`):

- BMLAMA: en with fr, es, ar, ja, zh, ko;
- XCSQA: en with zh, de, es, fr, it, ja, pt, ar, hi, sw.

MMMLU is scored twice: by option letter, as in-domain (Table 21, Figure 1), and by option text on the answer tokens
only (`evaluate_text.py`, `clc/textscoring.py`), to separate the answer format from the source dataset (Tables 5, 18).

| File | Purpose |
|---|---|
| `run.sh` | the evaluations of this section (GPU, vLLM), then the tables and Figure 1 |
| `evaluate_text.py` | MMMLU with option-text answers |
| `tables.py` | Tables 21, 18 and 5 (CPU, a few minutes) |
| `figure1.py` | Figure 1 (CPU, about 2 minutes; `figures/1_cross_domain.{pdf,png}`) |

Order of the steps (each skips results that exist):

```bash
bash experiments/0_data/run.sh
bash experiments/1_in_domain/run.sh       # results/mmmlu/<model>/base
bash methods/rtv/run.sh                   # RTV and its reference base_hf, all settings
bash methods/incline/run.sh               # INCLINE (FFN) at sigma 0.1 and 0, INCLINE (hidden), all settings
bash experiments/2_cross_domain/run.sh    # LEGACY=1: tables and figure as the submitted paper
```

Results (layout of `clc/scoring.py`; `<source>` is `bmlama` or `xcsqa`):

```
results/mmmlu/<model>/{base,base_hf}/<lang>.json                       un-intervened models, letter answers
results/mmmlu-text/<model>/base/<lang>.json                            base model, text answers
results/<source>_mmmlu/<model>/{mapo_bi,lidr_bi,dco_bi}/en-<x>/{en,<x>}.json
results/<source>_mmmlu/<model>/{incline_ffn_bi,incline_ffn_bi_sigma0,incline_hidden_bi}/en-<x>/<x>.json   no English
results/<source>_mmmlu/<model>/rtv_joint/<lang>.json
results/<source>_mmmlu-text/<model>/{mapo_bi,lidr_bi,dco_bi}/en-<x>/{en,<x>}.json
```

Each method is compared with the un-intervened model scored the same way (`clc.config.compared_with`): `base`
(MAPO, LIDR, DCO; text answers: `mmmlu-text/<model>/base`), `base_hf` (INCLINE (hidden), RTV), or INCLINE (FFN)'s own
run at sigma 0. With `--legacy` (`LEGACY=1` for `run.sh`), `tables.py` and `figure1.py` compare INCLINE (FFN) with
`base`, as the submitted paper.

RTV fitted on BMLAMA (BMLAMA -> MMMLU) depends on the BMLAMA text format of its fit and dev items: the submitted
numbers are reproduced with `LEGACY=1 bash methods/rtv/run.sh` (see `methods/rtv`). Every other run of this section
only scores MMMLU, whose texts are the same in both formats.
