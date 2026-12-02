# MAPO

MAPO (She et al., 2024) adapted to candidate ranking (Sec. 3.2; App. A, Training details and Table 15). For every
training question whose top-1 answers in English and in language X differ, DPO prefers the X candidate of the English
answer over X's own answer. Learning rate 5e-6, beta 0.1. The shared training code, settings and environment are
described in `methods/README.md`.

```bash
python methods/predict.py --dataset bmlama --model qwen          # GPU (vLLM): the base model's rankings of the training split
python methods/mapo/train.py --setup bilingual --dataset bmlama --model qwen --target fr
python methods/mapo/train.py --setup joint --dataset bmlama --model qwen
python methods/mapo/train.py --setup joint --dataset bmlama --model qwen --pairs_only   # CPU: write the pairs only
```

Pairs go to `data/preference/<dataset>/<model>/mapo/en-<x>.json` (`clc.preference.mapo_pairs`); the bilingual model
of en-X trains on its file, the joint model on all of them, concatenated in language order. Candidate lists are
parallel across languages, so the X candidate at the position of the English answer is that answer in X; it takes the
place of MAPO's translation of the English response.
