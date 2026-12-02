# Sec. 5.2: separability of answer-convergent and answer-divergent questions

Linear probes that tell answer-convergent from answer-divergent GEOMLAMA questions on held-out topics: Table 8,
Figure 3 and App. A (Significance testing, separability probes).

```bash
pip install -r experiments/4_separability/requirements.txt   # CPU and GPU environment (Python >= 3.11)
bash experiments/4_separability/run.sh                       # all steps; MODELS="qwen" for one model
```

| Step | Script | Runs on | Writes |
|---|---|---|---|
| 1 | `prepare_data.py` | CPU, seconds | `data/separability/en-<x>.json` (questions, topics, labels) |
| 2 | `extract_features.py --model <qwen\|gemma\|aya>` | GPU, minutes | `results/separability/<model>/en-<x>.npz` |
| 3 | `lexical_features.py` | CPU, seconds | `results/separability/{tfidf,word2vec}/en-<x>.npz` |
| 4 | `permutation_test.py` | CPU, about 1 h on 16 cores | `results/separability/probe_auc.json` |
| 5 | `tables.py` | CPU, instant | Table 8, its p-values and the numbers of the Sec. 5.2 text (stdout) |
| 6 | `plot_figure3.py` | CPU, seconds | `results/separability/figure3.{pdf,png,csv}` |

`separability.py` holds the shared code (subsets, features I/O, probe, folds, permutation test).

Without a GPU, download the features used for the paper from the Hugging Face dataset
[`JRQi/clc-separability-features`](https://huggingface.co/datasets/JRQi/clc-separability-features) (1.2 GB) and skip
step 2. With them, Table 8 comes out exactly as in the paper, independent of GPU numerics:

```bash
hf download JRQi/clc-separability-features --repo-type dataset --revision 3c3e92db44fe246d3c2ac6bcc842d55e6337cc61 --include "separability/*" --local-dir results
MODELS="" bash experiments/4_separability/run.sh
```

## What is computed

- **Questions** (`prepare_data.py`): for each en-X pair (X = zh, hi, fa, sw), a GEOMLAMA question is
  answer-divergent if its English and X gold answers differ after aligning the candidate lists
  (`clc.geomlama.subset_items`, as in Sec. 5.1 and Table 6), otherwise answer-convergent. The broken Hindi topics are excluded. Sizes
  (convergent/divergent questions, topics): en-zh 30/95 (6/19), en-hi 25/80 (5/16), en-fa 80/45 (16/9),
  en-sw 65/60 (13/12). A topic is a question and its paraphrases (5 per topic); they share their label.
- **Features**: per prompt (with its `<mask>` slot), the base model's final-token hidden state after every layer
  (bf16 forward pass, fp32 storage), or TF-IDF / Word2Vec vectors fitted on the pair's prompts. English and X
  vectors are concatenated; `--combination mean|absdiff|mean_absdiff` gives the other combinations of the paper's
  text (the reported results use concatenation).
- **Probe**: standardisation + logistic regression (liblinear, balanced class weights). Five folds split by topic
  (`StratifiedGroupKFold`, shuffled, `random_state` 13 + r); every question is scored by the probe trained on the
  other folds; ROC-AUC of these pooled scores, averaged over the fold assignments r = 0..9. Mid = layer N // 2 + 1
  of N (Qwen2.5 15/28, Gemma3 18/34, Aya 17/32).
- **Significance**: the labels are reassigned at random between topics (the number of answer-divergent topics fixed)
  and the full evaluation is rerun 200 times; p = (1 + k) / 201, where k runs reach at least the observed ROC-AUC;
  † if p < 0.05.
- **Figure 3**: the scores (logits) of one fold assignment (r = 0) for en-sw, Word2Vec and Qwen2.5's last layer.

## scikit-learn version

The fold assignment, and with it every ROC-AUC, depends on the scikit-learn version. Before 1.8.0,
`StratifiedGroupKFold(shuffle=True)` shuffled the per-topic class counts without the topics, so its folds were split
by topic (no leakage) but not stratified; 1.8.0 fixed this.

- Table 8 and the numbers in the Sec. 5.2 text were computed with scikit-learn 1.9.0, the pinned version. It
  reproduces every cell and significance mark.
- The submitted Figure 3 was drawn from the folds of scikit-learn 1.7.2. With `pip install scikit-learn==1.7.2`,
  `plot_figure3.py` redraws it exactly. With 1.9.0 the histograms differ (same features, other folds).

The features themselves do not depend on the version. The CPU results were verified with Python 3.12, numpy 2.5.2,
scipy 1.18.1, joblib 1.6.0 and gensim 4.4.0.

## Differences from the research code

- `extract_features.py` takes all layers from one forward pass per batch; the research code ran one pass per layer
  (same batches, same computation; bit-identical on CPU with small models of the three architectures).
- Only the concatenated features are stored; the other combinations are derived from its two halves (same values).
- Not ported (not in the paper): per-fold accuracy/ROC-AUC tables, probe weight plots, the single-draw shuffled-label
  controls and the item-level cross-validation.
