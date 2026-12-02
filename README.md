# Evaluating cross-lingual consistency enhancement methods

Code for the paper *A Systematic Evaluation of Cross-Lingual Consistency Enhancement Methods in Multilingual Language
Models* by Jirui Qi, Mingyang Wang, Hinrich Schütze, Raquel Fernández and Arianna Bisazza
([arXiv:2609.04409](https://arxiv.org/abs/2609.04409)). It evaluates inference-time representation interventions (INCLINE in two variants,
RTV), English-pivot preference optimization (MAPO, LIDR), multilingual self-alignment (CALM) and direct consistency
optimization (DCO) on Qwen2.5-7B-Instruct, Gemma3-4B-IT and Aya-Expanse-8B, with bilingual English-pivot and
joint-language training, under one protocol: the same data splits, prompts, candidate sets, scoring and metrics
(RankC consistency, accuracy, paired bootstrap). The experiments cover in-domain evaluation on BMLAMA, MMMLU and XCSQA,
cross-domain transfer, culturally diverse knowledge (GEOMLAMA), separability probes, and open-ended questions
(BLEnD). The shared library `clc/` holds data handling, scoring, metrics and significance testing; `methods/` one
folder per method; `experiments/` one folder per step below.

## Installation

```bash
python3.12 -m venv .venv && . .venv/bin/activate                # Python 3.11 or 3.12
pip install -e . -r requirements.txt                            # library + common path (GPU stack with vLLM)
pip install -r experiments/4_separability/requirements.txt      # step 4: scikit-learn 1.9.0, gensim
pytest                                                          # unit tests (CPU, seconds)
```

- `requirements.txt` pins the versions used for the paper: PyTorch 2.7.1, Transformers 4.55.0, Accelerate 1.10.0,
  vLLM 0.10.1.1 and TRL at commit `39faf36a` (versions per method: `methods/README.md`).
- The CPU steps alone (tables and figures from existing results, tests) need only `pip install -e . matplotlib pytest`.
- Step 5 scores responses in a separate Python 3.10 environment with Java 11 (`experiments/5_blend/README.md`).
- Hugging Face access uses the standard `HF_TOKEN` environment variable or `huggingface-cli login`; Gemma3 and
  Aya Expanse are gated models (accept their licenses on the Hub).

## Data (step 0)

```bash
bash experiments/0_data/run.sh       # CPU, a few minutes; writes data/
```

Downloads BMLAMA (`JRQi/BMLAMA17`), MMMLU (`JRQi/MMMLU`), XCSQA (`JRQi/XCSQA`), GEOMLAMA (`JRQi/geomlama`) and
Global-MMLU's labels at the revisions pinned in `clc/config.py`, and builds the seed-0 splits, the DCO training pairs
and the two GEOMLAMA versions. The files are byte-identical to the paper's. Layout and formats:
`experiments/0_data/README.md`. The BLEnD files are prepared in step 5.

## Checkpoints

The 441 post-trained checkpoints of the paper (405 bilingual: MAPO, LIDR and DCO for every en-X pair of the three
training datasets and models; 36 joint: CALM, MAPO, LIDR, DCO) are on the Hugging Face Hub, under `Betswish/<name>`
with the names of `clc.config.checkpoint_name`:

| Setup | Name |
|---|---|
| bilingual MAPO, LIDR, DCO | `seed0_sample<N>_<dataset>_<Org-Model>_en-<x>_{MAPO_5e-06,LIDR_5e-06,DCO_1.0}` (N = 5000; XCSQA 5600) |
| joint DCO | `seed0_sample<N>_<dataset>_<Org-Model>_multi_allpairs_DCO_1.0` (N = 30000; XCSQA 24000) |
| joint MAPO, LIDR, CALM | `seed0_<dataset>_<Org-Model>_multi_0.1_{MAPO_5e-06,LIDR_5e-06,CALM_1e-06}` |

For example `Betswish/seed0_sample5000_bmlama_Qwen-Qwen2.5-7B-Instruct_en-fr_DCO_1.0`. The training script of step 1
(`experiments/1_in_domain/train.sh`) retrains them into `checkpoints/<name>`; every evaluation script loads a
checkpoint from there if it holds trained weights (`--checkpoints_dir`; `CKPT_DIR` for the launchers) and from the Hub
otherwise.

## Reproducing the paper

Launchers are plain bash loops configured by environment variables (`MODELS`, `DATASETS` or `SOURCES`, `DATA_DIR`,
`RESULTS_DIR`, `CKPT_DIR`, `LEGACY`); they skip results that exist and end by printing their tables. Results go to
`results/<setting>/<model>/<method>/[en-<x>/]<lang>.json` (`experiments/1_in_domain/README.md`). Scoring and training
need GPUs; the tables and figures run on a CPU from `results/`.

**Step 1: in-domain evaluation (Sec. 4.1).**

```bash
bash experiments/1_in_domain/train.sh            # optional: train all checkpoints (else: the Hub)
bash methods/rtv/run.sh                          # RTV + its reference base_hf, every setting; prints Table 16
bash methods/incline/run.sh                      # INCLINE (FFN), INCLINE (hidden), every setting
bash experiments/1_in_domain/run.sh              # base models + checkpoints; prints Tables 3, 19, 20
python methods/calm/table4.py                    # Table 4 (needs the training-split rankings of methods/predict.py)
bash experiments/1_in_domain/incline_reproduction/run.sh   # Table 17: INCLINE on XCOPA with BLOOMZ-7B1-MT
```

The two inference-time launchers also cover the transfer settings of steps 2 and 3. `train.sh` runs
`methods/predict.py`; without training, run `python methods/predict.py --dataset <dataset> --model <model>` before
`table4.py`. Method details: `methods/README.md` and the method folders.

**Step 2: cross-domain generalization (Sec. 4.2).** `bash experiments/2_cross_domain/run.sh` scores the BMLAMA- and
XCSQA-trained models on MMMLU with letter and option-text answers and prints Tables 21, 18 and 5 and the values of
Figure 1, which it draws to `figures/1_cross_domain.pdf`.

**Step 3: GEOMLAMA (Sec. 5.1).** `bash experiments/3_geomlama/run.sh` scores the models on GEOMLAMA and on its
language x country grid and prints the values of Figure 2 (with significance marks), Tables 7, 6 and 22 and the grid
averages of Sec. 5.1; Figure 2 goes to `figures/2_geomlama-cross.pdf`.

**Step 4: separability probes (Sec. 5.2).** `bash experiments/4_separability/run.sh` extracts the hidden states (GPU,
minutes per model) and lexical features, runs the topic-level permutation test (CPU, about 1 hour on 16 cores) and
prints Table 8, its p-values and the numbers of the Sec. 5.2 text; Figure 3 goes to
`results/separability/figure3.pdf`. Without a GPU, download the paper's features from
[`JRQi/clc-separability-features`](https://huggingface.co/datasets/JRQi/clc-separability-features) and run
`MODELS="" bash experiments/4_separability/run.sh` (`experiments/4_separability/README.md`).

**Step 5: BLEnD (Sec. 5.3).** `bash experiments/5_blend/run.sh` generates the responses of the
base models and the bilingual DCO models (GPU), scores them with BLEnD's soft exact match, computes BERTScore and
bge-m3 similarities and prints Tables 9 and 10, the numbers of the Sec. 5.3 text and the candidates of Table 14. The
country-free BLEnD files used for the paper are downloaded from
[`JRQi/BLEnD-no-country`](https://huggingface.co/datasets/JRQi/BLEnD-no-country) and checked against
`experiments/5_blend/blend_data.sha256` by `prepare_data.py`.

## Paper tables and figures

| Paper | Script | Step |
|---|---|---|
| Table 3: in-domain CLC and accuracy | `experiments/1_in_domain/tables.py` | 1 |
| Table 4: correctness of CALM's chosen completions | `methods/calm/table4.py` | 1 |
| Figure 1: cross-domain transfer to MMMLU | `experiments/2_cross_domain/figure1.py` (values: Table 21, Avg.) | 2 |
| Figure 2: GEOMLAMA | `experiments/3_geomlama/figure2.py` (values with †: `tables.py --tables 2`) | 3 |
| Table 5: answer format (letter vs. text), averaged over models | `experiments/2_cross_domain/tables.py` | 2 |
| Table 6: GEOMLAMA answer-divergent questions | `experiments/3_geomlama/tables.py` | 3 |
| Table 7: GEOMLAMA subset sizes | `experiments/3_geomlama/tables.py` | 3 |
| Table 8: probe ROC-AUC; Sec. 5.2 numbers | `experiments/4_separability/tables.py` | 4 |
| Figure 3: probe scores | `experiments/4_separability/plot_figure3.py` | 4 |
| Tables 9, 10: BLEnD consistency and accuracy; Sec. 5.3 numbers | `experiments/5_blend/tables.py` | 5 |
| Table 14: BLEnD examples (chosen from the printed candidates) | `experiments/5_blend/tables.py --tables 14` | 5 |
| Table 15: training settings | documented in `methods/README.md` (values in `methods/*/train.py`, `clc/training.py`) | 1 |
| Table 16: RTV configurations | `methods/rtv/table16.py` | 1 |
| Table 17: INCLINE reproduced on XCOPA | `experiments/1_in_domain/incline_reproduction/xcopa_bloomz.py --table` | 1 |
| Table 18: answer format per model | `experiments/2_cross_domain/tables.py` | 2 |
| Tables 19, 20: MMMLU culture subsets; joint-language results per language | `experiments/1_in_domain/tables.py` | 1 |
| Table 21: cross-domain results per language | `experiments/2_cross_domain/tables.py` | 2 |
| Table 22: GEOMLAMA with the country named; Sec. 5.1 grid averages | `experiments/3_geomlama/tables.py` | 3 |

Tables 1, 2 and 11-13 are descriptive (datasets, method families, languages, examples); their facts come from
`clc/config.py`, the data of step 0 and the GEOMLAMA subsets (`clc.geomlama.subset_items`).

## Default and legacy mode

The defaults correct three behaviours of the inference-time runs behind the submitted paper. `LEGACY=1` (launchers)
or `--legacy` (scripts) reproduces the submitted numbers exactly:

| Behaviour | Default | Legacy (submitted paper) | Affects |
|---|---|---|---|
| BMLAMA texts of INCLINE, RTV and `base_hf` | cloze texts, as for all other methods (`Koke plays in forward position.`) | prompt + answer texts (`Koke plays in forwardposition.`) | INCLINE in-domain on BMLAMA; RTV trained on BMLAMA (fit, configuration, every setting) |
| INCLINE (FFN) compared with | its own run at sigma 0 (same fp32 scorer and texts), everywhere | the vLLM base model in-domain and on MMMLU; sigma 0 on GEOMLAMA | Tables 3, 19, 21; Figure 1 |
| GEOMLAMA prompts that start with the mask (38 of 625): no token precedes the answer | no intervention by INCLINE (FFN), INCLINE (hidden) or RTV | INCLINE replaces, RTV adds its vectors at the first token | Figure 2 (INCLINE and RTV bars) |

Legacy runs need their own results directory. The vLLM results do not depend on the mode and can be copied first:

```bash
rsync -a --exclude 'base_hf' --exclude 'incline_*' --exclude 'rtv_joint' results/ results_legacy/
LEGACY=1 RESULTS_DIR=results_legacy bash methods/rtv/run.sh
LEGACY=1 RESULTS_DIR=results_legacy bash methods/incline/run.sh
LEGACY=1 RESULTS_DIR=results_legacy bash experiments/1_in_domain/run.sh      # likewise steps 2 and 3
```

The training data and checkpoints are the same in both modes (the BMLAMA DCO pairs keep the prompt + answer texts
the paper's checkpoints were trained on). Details: `methods/incline/README.md`, `methods/rtv/README.md`.

## Compute

| Step | Hardware | Cost (approximate) |
|---|---|---|
| Training (`train.sh`) | A100/H100 80 GB; DCO of the 7-8B models needs two | a few hundred GPU-hours for the 441 checkpoints (about 6 TB on disk); the longest runs, joint LIDR on BMLAMA or MMMLU, take about 6 A100-hours (Qwen2.5 MMMLU: 11) |
| vLLM scoring (steps 1-3) | one 80 GB GPU (tensor-parallel over all visible GPUs) | minutes per checkpoint and dataset |
| INCLINE (FFN) | one GPU, fp32, unbatched | about 2 A100-hours per MMMLU language, model and strength (default: two strengths); minutes on the other datasets |
| INCLINE (hidden), RTV | one GPU, bf16, batched | a few GPU-hours per model and training dataset |
| Table 17 | one GPU, fp32 | about 1 A100-hour |
| Step 4 | GPU for the hidden states; 16 CPU cores | minutes; about 1 hour for the permutation test |
| Step 5 | GPU (generation, similarity); CPU + Java (scoring) | a few CPU-hours for scoring |
| Tables and figures | CPU, up to 6 GB of memory | seconds to about 5 minutes per script |

## Known differences from the paper

- **0.01 differences.** The paper's older rows were computed by scripts that rounded each language's score to two
  decimals before averaging; the release averages unrounded values. This changes Table 3 in 5 cells, Table 20 in 113
  cells (CALM and MAPO rows), Table 21 in 68 cells (MAPO, DCO and INCLINE (FFN) rows; hence 4 labels of Figure 1 and
  "2.27" in Sec. 4.2, which prints as 2.28), Table 9 in 4 cells and Table 10 in 1 cell. All significance marks agree.
- **scikit-learn version.** Table 8 and the Sec. 5.2 numbers need scikit-learn 1.9.0 (pinned). The submitted
  Figure 3 was drawn with the folds of scikit-learn 1.7.2, whose `StratifiedGroupKFold(shuffle=True)` did not
  stratify the folds (fixed in 1.8.0); with `pip install scikit-learn==1.7.2`, `plot_figure3.py` redraws it exactly.
- **Bootstrap.** Every confidence interval draws from a fresh generator (seed 0), so a result no longer depends on
  which intervals were computed before it; the significance marks are unchanged.
- **Non-determinism.** Rescoring on GPUs matches the saved outputs up to bf16 numerical noise (rare rank flips
  between near-tied candidates), retraining up to non-deterministic kernels; greedy BLEnD generation also differs
  slightly between vLLM runs.

Every table and figure script was checked against the paper's original outputs, mapped into the release layout; the
GPU code was checked by reading and by CPU runs with tiny models against the research code.

## Repository layout

```
clc/            shared library: config (models, datasets, settings, checkpoint names), data, scoring (vLLM),
                textscoring (option texts), hfscoring (Hugging Face scorer of the inference-time methods), metrics,
                bootstrap, geomlama, report (tables, figures), preference and training (post-training methods)
methods/        incline/ rtv/ mapo/ lidr/ calm/ dco/, predict.py (training-split rankings)
experiments/    0_data/ 1_in_domain/ 2_cross_domain/ 3_geomlama/ 4_separability/ 5_blend/
tests/          unit tests (CPU; torch-dependent parts are skipped without torch)
```

## Citation

```bibtex
@misc{qi2026systematicevaluationcrosslingualconsistency,
      title={A Systematic Evaluation of Cross-Lingual Consistency Enhancement Methods in Multilingual Language Models},
      author={Jirui Qi and Mingyang Wang and Hinrich Schütze and Raquel Fernández and Arianna Bisazza},
      year={2026},
      eprint={2609.04409},
      archivePrefix={arXiv},
      primaryClass={cs.CL},
      url={https://arxiv.org/abs/2609.04409},
}
```

## License

The code is released under the Apache License 2.0 (`LICENSE`). The datasets and models keep their own licenses; the
country-free BLEnD files, derived from BLEnD, are under CC BY-SA 4.0.
