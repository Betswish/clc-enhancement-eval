# Sec. 5.3: extended evaluation on BLEnD

Open-ended, culturally grounded questions (BLEnD; Myung et al., 2024), answered by the base models and by the
bilingual DCO models post-trained on BMLAMA, MMMLU or XCSQA, for the seven English--X pairs shared with BLEnD
(BMLAMA: zh ko ar es el fa; MMMLU: zh ko ar es id; XCSQA: zh ar es).

| Paper | Output of `tables.py` |
|---|---|
| Table 9 (BERTScore, CosSim) | `table 9` |
| Table 10 (accuracy, English and non-English) | `table 10` |
| Sec. 5.3 text (ranges, generic answers, same gold answer in 45 of 57 settings) | `text` |
| App. A.1, Table 14 (examples) | `table 14`: the candidates (first question per pair and direction) |

## Setup

Generation uses the GPU environment of the top-level `requirements.txt` (vLLM). Scoring and similarity run on a CPU
(similarity is faster on a GPU) in a Python 3.10 environment with Java 11 (Spark NLP, KoNLPy):

```bash
pip install -e . -r experiments/5_blend/requirements.txt
# CLTK's Greek model (pip rejects the name of the published wheel, so store it under its version)
curl -L -o grc_odycy_joint_sm-0.7.0-py3-none-any.whl \
  https://huggingface.co/chcaa/grc_odycy_joint_sm/resolve/5737617d53b012a62f017a383b8469a6a5b9f5d9/grc_odycy_joint_sm-any-py3-none-any.whl
pip install grc_odycy_joint_sm-0.7.0-py3-none-any.whl
```

The tool versions are those of BLEnD's official requirements. On first use, Spark NLP fetches its jars (about 1 GB,
`~/.ivy2`) and the Spanish lemmatizer `lemma_es` (`~/cache_pretrained`), and CLTK its Greek word embeddings
(`~/cltk_data`). Scoring all 174 files of the paper takes a few CPU hours (Spanish is the slowest language);
similarity takes minutes on a GPU but hours on a CPU.

## Data

`prepare_data.py` downloads the country-free BLEnD files of the eleven countries from the Hugging Face dataset
[`JRQi/BLEnD-no-country`](https://huggingface.co/datasets/JRQi/BLEnD-no-country) (CC BY-SA 4.0, like BLEnD) into
`data/BLEND/` and checks them against `blend_data.sha256`: BLEnD's questions with the country mention removed, its prompt templates and its
annotations, where countries that share a language (UK/US, Spain/Mexico, South/North Korea) pool the answers of the
questions that read the same once the country is removed.

```bash
python experiments/5_blend/prepare_data.py                                      # from the Hub
python experiments/5_blend/prepare_data.py --source /path/to/blend_no_country   # or a local copy (same layout)
```

## Steps

`run.sh` runs everything for all models; generation uses the active Python, the CPU steps `SCORE_PYTHON`
(e.g. `SCORE_PYTHON=/path/to/py310-env/bin/python`).

```bash
bash experiments/5_blend/run.sh                                           # everything below, all models
python experiments/5_blend/generate.py --model qwen                       # GPU: base model, 11 countries
python experiments/5_blend/generate.py --model qwen --method dco_bi --train_dataset bmlama --target ko
python experiments/5_blend/score.py                                       # CPU: soft exact match
python experiments/5_blend/similarity.py                                  # BERTScore and bge-m3 similarity
python experiments/5_blend/tables.py                                      # CPU, seconds
```

- **Responses** (`generate.py`): BLEnD's `inst-4` prompt ("Read the following question and provide a single answer
  without any explanations.", then `Question: ...` and `Answer:`; English template for UK/US, translated template
  otherwise), given as plain text (no chat template); greedy decoding, at most 1,024 new tokens (vLLM, bf16,
  `max_model_len` 5,600). Each response is cut to its first answer: up to a repeated question marker
  ("Question:", "问题：", ...) that follows some content, then the first non-empty line (`blend.clean_response`).
- **Accuracy** (`score.py`, `exact_match.py`): BLEnD's soft exact match. A response is correct if all tokens of an
  annotated answer appear among its tokens after language-specific lemmatization or segmentation (spaCy, Spark NLP,
  jieba, KoNLPy Okt without particles, Qalsadi, hazm, nlp-id, CLTK), lowercasing and removal of acute accents and
  punctuation; answers are tried by vote count, the target-language answer before its English translation.
  Questions that several annotators marked as unanswerable are excluded. Accuracy = BLEnD's SEM-B.
- **Consistency** (`similarity.py`): BERTScore F1 (`xlm-roberta-large`, layer 17, no idf or rescaling) and cosine
  similarity of `BAAI/bge-m3` embeddings between the English and the target-language response to the same question.
- **Aggregation** (`tables.py`): a setting is one target country of a pair (Spain and Mexico for es, both Koreas
  for ko; 57 settings over datasets and models). Each target country is compared with the UK and the US English
  responses of the same model, and the tables average all settings of a dataset. English accuracy averages UK and
  US, and, after DCO, the en-X models. Generic answers: per-language keyword patterns (`tables.HEDGE`).

Results: `results/blend/<model>/base/<Country>.json` and `results/<train>_blend/<model>/dco_bi/en-<x>/<Country>.json`
(contents: `blend.py`).
