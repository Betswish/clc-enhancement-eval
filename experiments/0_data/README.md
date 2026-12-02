# Step 0: data (Sec. 3.1; App. A)

```bash
bash experiments/0_data/run.sh   # CPU, a few minutes; writes data/ (DATA_DIR=... for another folder)
```

| Script | Writes |
|---|---|
| `download.py` | the cloze items of BMLAMA, MMMLU and XCSQA at the pinned revisions |
| `make_splits.py` | the seed-0 test split and the dev and fit splits (prompt + answer format) |
| `make_pairs.py` | the DCO training pairs, bilingual and joint-language |
| `make_geomlama.py` | the two GEOMLAMA versions; checks the candidate alignment of `clc/geomlama.py` |
| `make_global_mmlu_labels.py` | Global-MMLU's cultural-sensitivity labels (Table 19) |

| Dataset | Source (`clc/config.py`) | Languages | Questions | Train / test |
|---|---|---|---|---|
| BMLAMA | `JRQi/BMLAMA17` | 17 | 6,792 | 5,000 / 1,792 |
| MMMLU | `JRQi/MMMLU` | 15 | 13,942 | 5,000 / 8,942 |
| XCSQA | `JRQi/XCSQA` | 16 | 1,000 | 800 / 200 |
| GEOMLAMA | `JRQi/geomlama` | 5 | 125 per language | test only |

```
data/BMLAMA17/, data/MMMLU/, data/XCSQA/   cloze items (downloaded)
data/GEOMLAMA/<lang>.tsv          each language's own country, country mention removed (US, China, India, Iran, Kenya)
data/GEOMLAMA_grid/<lang>.tsv     country named in the prompt, all five countries (language x country grid)
data/splits/<dataset>/{test,dev,fit}/<lang>.json   test split; dev = last 200 and fit = first 300 training questions
data/splits/<dataset>/ids.json    item ids of every split (and the training ids), in file order
data/pairs/<dataset>/en-<x>.json  DCO training pairs, bilingual (5,000 per pair; XCSQA 5,600)
data/pairs/<dataset>/joint.json   DCO training pairs, joint-language over all language pairs (30,000; XCSQA 24,000)
data/global_mmlu_labels.json      Global-MMLU cultural-sensitivity labels (CA / CS)
```

Later steps add `data/train_predictions/`, `data/preference/` and the DCO reference log-probabilities
(`methods/`), `data/separability/` (step 4) and `data/BLEND/` (step 5).

The split is drawn once with seed 0 over parallel questions, so all language versions of a question fall into the same
split. Items are identified by their row index (`id`), which is shared across languages. Each benchmark is read in
two formats that hold the same items in the same row order:

- **cloze format** (`data/<BMLAMA17|MMMLU|XCSQA>/<lang>.tsv`): prompts with a `<mask>` slot. This is what the vLLM
  scorer ranks candidates on.
- **prompt + answer format** (read through `datasets`): the format of the split files and of the DCO training pairs.
  For BMLAMA, this format joins the text after the answer slot without a space (`Koke plays in` +
  ` forwardposition.` for the cloze `Koke plays in <mask> position.`); for MMMLU and XCSQA both formats give the same
  texts. The submitted paper's INCLINE, RTV and `base_hf` runs read BMLAMA in this format; the release scores the
  cloze texts by default (`--legacy` restores the old texts; see the top-level README). The DCO training pairs keep
  the format the paper's checkpoints were trained on.

The rebuilt files are byte-identical to the ones used for the paper (rebuilt with `datasets` 5.2.0; the paper's
were built with 3.6.0).
