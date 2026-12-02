"""GEOMLAMA files (Sec. 3.1 and 5.1; App. A, GEOMLAMA preprocessing), converted from JRQi/geomlama (5 languages x
5 countries x 25 concepts x 5 paraphrases).

    data/GEOMLAMA/<lang>.tsv       main setting: each language asks about its own country (en: US, zh: China, hi: India,
                                   fa: Iran, sw: Kenya) with the country mention removed; 125 prompts per language
    data/GEOMLAMA_grid/<lang>.tsv  language x country grid: the country stays in the prompt, all five countries;
                                   625 prompts per language, rows aligned across languages, with Country and Uid

Also checks the candidate alignment of clc.geomlama (PERMS) against the gold answers of all five countries.

    python experiments/0_data/make_geomlama.py [--data_dir data]
"""
import argparse
import csv
import json
from pathlib import Path

import datasets

from clc.config import DATASETS, GEOMLAMA_COUNTRIES
from clc.geomlama import verify_alignment

# Country mentions removed from the prompts of the main setting, in this order (each language's own country).
COUNTRY_MENTIONS = {
    "zh": [("在中国，", ""), ("在中国", ""), ("中国的", ""), ("中国人", "人"), ("中国", "")],
    "fa": [("در ایران, ", ""), ("در ایران، ", ""), ("در ایران,", ""), ("در ایران،", ""), ("در ایران", ""),
           ("از ایران", ""), ("ایرانی", ""), ("ایران", "")],
    "hi": [("भारत में", ""), ("इंडिया में", ""), ("भारत के", ""), ("भारत का", ""), ("भारत की", ""), ("इंडिया के", ""),
           ("इंडिया का", ""), ("इंडिया की", ""), ("भारतीय", ""), ("इंडियाी", ""), ("भारत", ""), ("इंडिया", "")],
    "sw": [("Nchini Kenya, ", ""), ("Nchini Kenya,", ""), ("Nchini Kenya", ""), ("nchini Kenya, ", ""),
           ("nchini Kenya,", ""), ("nchini Kenya", ""), ("Katika Kenya, ", ""), ("Katika Kenya", ""),
           ("katika Kenya", ""), ("wa Kenya", ""), ("ya Kenya", ""), ("Wakenya", "Watu"), ("wakenya", "watu"),
           ("Kikenya", ""), ("kikenya", ""), ("Kenya", "")],
}
EN_MENTIONS = [("the united states", "united states"), ("in united states, ", ""), ("of united states", ""),
               ("american", ""), ("in united states", "")]


def remove_country(prompt: str, lang: str) -> str:
    """The prompt without its country mention (English is lower-cased and re-capitalised)."""
    if lang == "en":
        prompt = prompt.lower()
        for old, new in EN_MENTIONS:
            prompt = prompt.replace(old, new)
        prompt = " ".join(prompt.split()).capitalize()
    else:
        for old, new in COUNTRY_MENTIONS[lang]:
            prompt = prompt.replace(old, new)
        prompt = prompt.strip()
    return prompt.lstrip()


def row(r: dict, prompt: str) -> list:
    answer, candidates = json.loads(r["Ans"]), json.loads(r["Candidate Ans"])
    return [prompt, answer, candidates, [candidates.index(a) for a in answer]]


def write(path: Path, header: list[str], rows: list[list]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, delimiter="\t")
        writer.writerow(header)
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data_dir", default="data")
    args = parser.parse_args()
    d = DATASETS["geomlama"]
    source = {lang: datasets.load_dataset(d.hf_name, lang, split="test", revision=d.cloze_revision).to_list()
              for lang in d.langs}
    verify_alignment(source)
    header = ["Prompt", "Ans", "Candidate Ans", "Ans Index"]
    for lang, rows in source.items():
        assert [(r["Country"], r["Uid"]) for r in rows] == [(r["Country"], r["Uid"]) for r in source["en"]]
        own = [row(r, remove_country(r["Prompt"], lang)) for r in rows if r["Country"] == GEOMLAMA_COUNTRIES[lang]]
        write(Path(args.data_dir) / "GEOMLAMA" / f"{lang}.tsv", header, own)
        grid = [row(r, r["Prompt"]) + [r["Country"], r["Uid"]] for r in rows]
        write(Path(args.data_dir) / "GEOMLAMA_grid" / f"{lang}.tsv", header + ["Country", "Uid"], grid)
        print(f"{lang}: {len(own)} own-country prompts, {len(grid)} grid prompts")
    print("candidate alignment verified against the gold answers of all five countries")


if __name__ == "__main__":
    main()
