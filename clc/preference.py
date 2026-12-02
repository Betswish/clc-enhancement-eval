"""Preference data from a model's answers on the training split, shared by MAPO, LIDR and CALM (Sec. 3.2; App. A,
Training details and Table 15).

methods/predict.py ranks the candidates of every training question in every language with the evaluation scorer
(clc.scoring). The methods compare the top-1 answers across languages and write DPO rows built from the cloze items
(data/<folder>/<lang>.tsv):

    {"prompt": text before the <mask> slot, "chosen": candidate + text after the slot, "rejected": ...}

A space before the slot moves into both candidates ("Rome was the capital of" + " Italy."). Candidate lists are
parallel across languages, so the candidate at the position of the English answer is that answer in the target
language; it takes the place of MAPO's translation of the English response.

    data/train_predictions/<dataset>/<model>/<name>[/en-<x>]/<lang>.json   rankings (clc.scoring.LangResult)
    data/preference/<dataset>/<model>/<name>/<file>.json                  DPO rows

<name> is "base" for the base model's rankings and names a method (and iteration) otherwise; see the methods.
"""
import json
from pathlib import Path

from .config import DATASETS
from .data import MASK, Example, read_examples, split_ids
from .scoring import load_result, result_dir


def train_ids(n_items: int, dataset: str) -> list[int]:
    """Ids of the training questions in ascending order, the order in which they are ranked (methods/predict.py)."""
    return sorted(split_ids(n_items, DATASETS[dataset].n_train)["train"])


def train_items(data_dir: str | Path, dataset: str, lang: str) -> tuple[list[int], list[Example]]:
    """Ids and cloze items of the training questions in one language, in ascending id order."""
    examples = read_examples(data_dir, dataset, lang)
    ids = train_ids(len(examples), dataset)
    return ids, [examples[i] for i in ids]


def predictions_dir(data_dir: str | Path, dataset: str, model: str, name: str = "base",
                    target: str | None = None) -> Path:
    """Folder of one model's rankings of the training split (one file per language)."""
    return result_dir(Path(data_dir) / "train_predictions", dataset, model, name, target)


def top_answers(data_dir: str | Path, dataset: str, model: str, langs: list[str], name: str = "base",
                target: str | None = None) -> dict[str, list[int]]:
    """{lang: candidate position of the top-1 answer of every training question}, in ascending id order."""
    ids = train_ids(len(read_examples(data_dir, dataset, "en")), dataset)
    top = {}
    for lang in langs:
        result = load_result(predictions_dir(data_dir, dataset, model, name, target) / f"{lang}.json")
        if result.ids != ids:
            raise ValueError(f"{dataset}/{model}/{name}/{lang}: predictions do not cover the training split in order")
        top[lang] = [ranked[0] for ranked in result.ranked]
    return top


def dpo_row(example: Example, chosen: int, rejected: int) -> dict[str, str]:
    """DPO row comparing two candidates (positions in the candidate list) of one cloze item."""
    prefix, suffix = example.prompt.split(MASK)
    chosen_text = example.candidates[chosen] + suffix
    rejected_text = example.candidates[rejected] + suffix
    if prefix.endswith(" "):
        prefix = prefix.rstrip(" ")
        chosen_text, rejected_text = " " + chosen_text, " " + rejected_text
    return {"prompt": prefix, "chosen": chosen_text, "rejected": rejected_text}


def mapo_pairs(en_top: list[int], x_top: list[int], x_examples: list[Example]) -> list[dict[str, str]]:
    """MAPO pairs of one target language X: for every question whose top-1 answers in English and X differ, the X
    candidate of the English answer (chosen) over X's own answer (rejected), in question order."""
    return [dpo_row(ex, en, x) for en, x, ex in zip(en_top, x_top, x_examples, strict=True) if en != x]


def preference_path(data_dir: str | Path, dataset: str, model: str, name: str, file: str) -> Path:
    return Path(data_dir) / "preference" / dataset / model / name / f"{file}.json"


def write_rows(path: str | Path, rows: list[dict]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(rows, f)  # ASCII-escaped, as the paper's files


def read_rows(path: str | Path) -> list[dict]:
    with open(path) as f:
        return json.load(f)
