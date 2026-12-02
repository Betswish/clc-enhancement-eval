# Reproducing INCLINE on XCOPA (Table 17)

Sanity check of our INCLINE implementation (Sec. 4.1, Finding 1; App. A.4, "Reproducing INCLINE"; Table 17): the
original result of Wang et al. (ACL 2025, their Table 7: XCOPA, BLOOMZ-7B1-MT), reproduced with a port of the official
code (github.com/weixuan-wang123/INCLINE, `intervention.py`).

```bash
bash experiments/1_in_domain/incline_reproduction/run.sh            # GPU, fp32, about 1 A100-hour; prints Table 17
python experiments/1_in_domain/incline_reproduction/xcopa_bloomz.py --table   # Table 17 from results.json
```

As in the official code: 500 News Commentary v16 en-X sentence pairs for fitting (the official sample is not released;
we draw one with seed 0), odd-indexed pairs encoded as "X en" / "en en", pairs with more than 500 X tokens skipped; each
layer's `mlp` output (in BLOOM it includes the residual stream) averaged over the tokens; one least-squares matrix per
layer; the last question token's `mlp` output replaced by h + sigma * h W at every layer; the official answer
extraction (teacher-forced argmax over " {answer}</s>", punctuation stripped, exact match); full precision. The
languages are the XCOPA languages covered by News Commentary v16: Indonesian, Italian, Chinese. sigma runs over
-1.0, -0.9, ..., 1.0 (the official grid misses -0.3 and -0.2 because of a missing comma) and is chosen on the test set,
as in the official code, or on the XCOPA validation split.

Downloads (`--data_dir`, default `data/incline_reproduction`): XCOPA from GitHub (cambridgeltl/xcopa) and News
Commentary v16 from statmt.org. Outputs (`--out_dir`, default `results/incline_reproduction`): the token-averaged
activations (`acts_<lang>.npz`, 0.5 GB each), the accuracy per sigma and split (`acc_<lang>_<split>.json`) and
`results.json`. Expected (paper): base 69.40 / 58.80 / 77.40 (reported 69.60 / 58.60 / 77.40); best sigma on test
73.20 / 60.60 / 80.00 (reported 73.40 / 62.80 / 80.00); sigma chosen on validation 71.60 / 58.80 / 79.20.
