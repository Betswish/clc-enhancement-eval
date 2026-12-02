"""Datasets, the seed-0 train/test split, the dev and fit splits, DCO training pairs and Global-MMLU labels.

Items are identified by their row index in the dataset files ("id"); parallel questions share the id in every
language. Layout of the data directory (written by experiments/0_data):

    data/<folder>/<lang>.tsv              cloze-format items scored for every result (folder: BMLAMA17, MMMLU, XCSQA,
                                          GEOMLAMA; GEOMLAMA_grid holds the country-explicit prompts)
    data/splits/<dataset>/<split>/<lang>.json   test, dev and fit rows in the prompt + answer format
    data/splits/<dataset>/ids.json        item ids of every split, in file order (plus the training ids)
    data/pairs/<dataset>/en-<x>.json      DCO training pairs, bilingual
    data/pairs/<dataset>/joint.json       DCO training pairs, joint-language (drawn over all language pairs)
    data/global_mmlu_labels.json          Global-MMLU cultural-sensitivity labels
"""
import ast
import csv
import json
import random
import re
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path

from .config import DATASETS, DEV_SIZE, FIT_SIZE, SEED

MASK = "<mask>"


@dataclass(frozen=True)
class Example:
    """One question in one language: a prompt (with a <mask> slot in the cloze format; a prompt + answer prompt has
    none and is followed by the candidate), its gold answer(s) and the candidate answers."""

    prompt: str
    gold_answers: list[str]
    candidates: list[str]


def read_examples(data_dir: str | Path, dataset: str, lang: str) -> list[Example]:
    """All items of data/<folder>/<lang>.tsv in file order, parsed exactly as for the paper's results.

    BMLAMA stores gold answer and candidates as ", "-separated text; MMMLU and XCSQA one gold option letter and a list
    literal of letters; GEOMLAMA list literals of the gold answers (possibly several) and of the candidates.
    """
    d = DATASETS[dataset]
    examples = []
    with open(Path(data_dir) / d.folder / f"{lang}.tsv", newline="", encoding="utf-8") as f:
        for row in csv.reader(f, delimiter="\t"):
            if len(row) <= 1 or row[0] == "Prompt":  # header (BMLAMA zh has a malformed one)
                continue
            if d.parse == "text":
                gold, candidates = row[1].split(", "), row[2].split(", ")
            elif d.parse == "lists":
                gold, candidates = ast.literal_eval(row[1]), ast.literal_eval(row[2])
            else:
                gold, candidates = [row[1]], ast.literal_eval(row[2])
            examples.append(Example(row[0], gold, candidates))
    return examples


def _draw_train(rng: random.Random, n_items: int, n_train: int) -> list[int]:
    return rng.sample(list(range(n_items)), n_train)


def split_ids(n_items: int, n_train: int, seed: int = SEED) -> dict[str, list[int]]:
    """The seed-0 split over parallel questions, shared by all languages (the paper's data/sampling.py).

    train: the training questions in sampling order; test: the rest, in the order of the split files (CPython set
    order, which is ascending except for XCSQA); dev: the last DEV_SIZE and fit: the first FIT_SIZE training questions.
    """
    train = _draw_train(random.Random(seed), n_items, n_train)
    test = list(set(range(n_items)) - set(train))
    return {"train": train, "test": test, "dev": train[-DEV_SIZE:], "fit": train[:FIT_SIZE]}


def eval_items(data_dir: str | Path, dataset: str, lang: str) -> tuple[list[int], list[Example]]:
    """Ids and items of the test split in ascending id order, the order scored for the paper (GEOMLAMA: all items)."""
    examples = read_examples(data_dir, dataset, lang)
    n_train = DATASETS[dataset].n_train
    ids = sorted(split_ids(len(examples), n_train)["test"]) if n_train else list(range(len(examples)))
    return ids, [examples[i] for i in ids]


def load_rows(dataset: str, lang: str) -> list[dict]:
    """Rows of the prompt + answer format (Prompt, Ans, Candidate Ans, ...) through `datasets`, as for the paper."""
    import datasets

    d = DATASETS[dataset]
    return datasets.load_dataset(d.hf_name, lang, split="test", revision=d.sampling_revision).to_list()


def sample_pairs(rows: dict[str, list[dict]], langs: list[str], n_train: int, n_pairs: int,
                 seed: int = SEED) -> list[dict]:
    """DCO training pairs, as drawn by the paper's data/sampling.py.

    Every training question is visited n_pairs / n_train times. Each visit takes the language pair (fixed for two
    languages; otherwise drawn uniformly from all pairs) and two distinct candidate positions; the candidates at these
    positions form the pair in both languages ("chosen" / "rejected" are only names: DCO labels the pair with the
    reference model's probabilities). Questions with fewer than two candidates are skipped.
    """
    if n_pairs % n_train:
        raise ValueError("n_pairs must be a multiple of n_train")
    rng = random.Random(seed)
    train = _draw_train(rng, len(rows[langs[0]]), n_train)
    pair_rng = random.Random(seed)
    lang_pairs = list(combinations(langs, 2))
    out = []
    for _ in range(n_pairs // n_train):
        for i in train:
            l1, l2 = langs if len(langs) == 2 else pair_rng.choice(lang_pairs)
            r1, r2 = rows[l1][i], rows[l2][i]
            c1, c2 = ast.literal_eval(r1["Candidate Ans"]), ast.literal_eval(r2["Candidate Ans"])
            if len(c1) < 2 or len(c2) < 2:
                continue
            a, b = rng.sample(list(range(len(c1))), 2)
            out.append({"prompt_1": r1["Prompt"].strip(), "chosen_1": c1[a], "rejected_1": c1[b],
                        "prompt_2": r2["Prompt"].strip(), "chosen_2": c2[a], "rejected_2": c2[b]})
    return out


def split_path(data_dir: str | Path, dataset: str, split: str, lang: str) -> Path:
    return Path(data_dir) / "splits" / dataset / split / f"{lang}.json"


def ids_path(data_dir: str | Path, dataset: str) -> Path:
    return Path(data_dir) / "splits" / dataset / "ids.json"


def pairs_path(data_dir: str | Path, dataset: str, name: str) -> Path:
    """name: 'en-<x>' (bilingual) or 'joint'."""
    return Path(data_dir) / "pairs" / dataset / f"{name}.json"


def read_split(data_dir: str | Path, dataset: str, split: str, lang: str) -> tuple[list[int], list[dict]]:
    """Ids and prompt + answer rows of a test, dev or fit split, in file order."""
    ids = json.loads(ids_path(data_dir, dataset).read_text())[split]
    return ids, json.loads(split_path(data_dir, dataset, split, lang).read_text(encoding="utf-8"))


def split_items(data_dir: str | Path, dataset: str, split: str, lang: str,
                legacy_bmlama_format: bool = False) -> tuple[list[int], list[Example]]:
    """Ids and items of a test, dev or fit split as the inference-time methods score them (clc.hfscoring), in the
    order of the split files (GEOMLAMA: all items in file order).

    GEOMLAMA and, by default, BMLAMA are read as cloze items (data/<folder>/<lang>.tsv, the mask in the prompt), the
    texts the vLLM scorer ranks. MMMLU, XCSQA and, with legacy_bmlama_format, BMLAMA are read from the prompt + answer
    split files (no mask; the candidate follows the prompt), as for the submitted paper. Both formats give the same
    MMMLU and XCSQA texts; for BMLAMA the prompt + answer rows join the text after the answer slot without the space
    (prompt "Koke plays in", candidate " forwardposition." for the cloze "Koke plays in <mask> position.").
    """
    if not DATASETS[dataset].n_train:
        examples = read_examples(data_dir, dataset, lang)
        return list(range(len(examples))), examples
    if dataset == "bmlama" and not legacy_bmlama_format:
        ids = json.loads(ids_path(data_dir, dataset).read_text())[split]
        examples = read_examples(data_dir, dataset, lang)
        return ids, [examples[i] for i in ids]
    ids, rows = read_split(data_dir, dataset, split, lang)
    return ids, [Example(r["Prompt"], [r["Ans"]], ast.literal_eval(r["Candidate Ans"])) for r in rows]


def global_mmlu_key(question: str, options: list[str]) -> str:
    """Key matching an MMLU question across sources: whitespace-normalised question and options."""
    norm = lambda t: re.sub(r"\s+", " ", t).strip()  # noqa: E731
    return norm(question) + " || " + " | ".join(norm(o) for o in options)


def mmmlu_culture_labels(data_dir: str | Path) -> dict[int, str]:
    """Global-MMLU label ('CA' culturally agnostic, 'CS' culturally sensitive) of every labelled MMMLU item, by id."""
    labels = json.loads((Path(data_dir) / "global_mmlu_labels.json").read_text(encoding="utf-8"))
    out = {}
    for i, ex in enumerate(read_examples(data_dir, "mmmlu", "en")):
        body = ex.prompt.replace(MASK, "").strip().removeprefix("Question: ").rsplit("\nAnswer:", 1)[0].split("\n")
        label = labels.get(global_mmlu_key("\n".join(body[:-4]), [line[3:] for line in body[-4:]]))
        if label is not None:
            out[i] = label
    return out
