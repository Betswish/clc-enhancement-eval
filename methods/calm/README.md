# CALM

CALM-style multilingual self-alignment (Wang et al., 2025; Sec. 3.2; App. A, Training details and Table 15), trained
joint-language only. For every training question, the majority top-1 answer over all languages (English included) is
preferred over the answer of each language that disagrees with it. DPO with learning rate 1e-6 and beta 0.1
(`clc/training.py`; shared code, settings and environment: `methods/README.md`).

```bash
python methods/predict.py --dataset bmlama --model qwen          # GPU (vLLM), once per dataset and model
python methods/calm/train.py --dataset bmlama --model qwen
python methods/calm/train.py --dataset bmlama --model qwen --pairs_only   # CPU: write the pairs only
python methods/calm/table4.py                                    # CPU: Table 4
```

Pairs go to `data/preference/<dataset>/<model>/calm/<lang>.json`; the model trains on all languages' files,
concatenated in language order (English first).

Ties: when several answers are equally frequent, the majority is the one given first in `TIE_ORDER`. This is the
order in which the paper's code read the prediction files (`os.listdir` of its prediction folder); about 3-13% of the
training questions have a tied vote, and this order reproduces the paper's training data exactly.

`table4.py` prints Table 4 (Sec. 4.1) from the same rankings of the training split: the share of each language's CALM
pairs whose chosen (majority) answer is the gold answer, averaged over all languages; `--per_language` also prints
the languages.
