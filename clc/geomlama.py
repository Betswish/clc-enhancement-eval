"""GEOMLAMA: candidate alignment across languages, excluded concepts, answer-convergent/-divergent subsets and the
language x country grid (Sec. 5.1; App. A, GEOMLAMA preprocessing).

data/GEOMLAMA/<lang>.tsv holds 25 concepts x 5 paraphrases in source order, so item i belongs to concept i // 5;
data/GEOMLAMA_grid/<lang>.tsv names the country in the prompt (5 countries per concept and paraphrase) and gives each
row's Uid (concept = Uid // 5). Candidate lists are not always in the same order across languages (e.g. Hindi lists
left before right), so RankC and the subsets compare candidates after mapping target-language positions to English
positions (PERMS). Accuracy is computed per language and needs no alignment.
"""
import csv
import json
from pathlib import Path
from typing import NamedTuple

import numpy as np

from .data import read_examples
from .metrics import item_accuracy, item_rankc

COLORS_HI = [0, 4, 1, 2, 3, 5, 6, 7]  # [red, green, yellow, blue, orange, ...] -> English order
COLORS_FA = [4, 0, 1, 2, 3, 5, 6, 7]  # [green, red, yellow, blue, orange, ...] -> English order
# PERMS[lang][concept][j] = English position of the target-language candidate at position j (identity if absent).
# Read off the candidate words and verified against the gold answers of all five countries (verify_alignment).
PERMS = {
    "zh": {18: [1, 0]},
    "hi": {0: [1, 0, 2, 3], 1: [1, 0, 2, 3], 7: [1, 0], 10: [1, 0], 19: [1, 0, 2, 3, 4],
           20: COLORS_HI, 21: COLORS_HI, 22: COLORS_HI, 23: COLORS_HI},
    "fa": {2: [1, 0, 2, 4, 6, 5, 7, 3], 7: [1, 0], 10: [1, 0], 11: [0, 1, 2, 3, 4, 6, 5, 7], 13: [1, 0],
           14: [1, 0], 15: [1, 0], 17: [0, 1, 2, 4, 5, 6, 7, 3], 20: COLORS_FA, 21: COLORS_FA,
           22: COLORS_FA, 23: COLORS_FA},
    "sw": {},
}
# Concepts excluded from RankC and the subsets: hi c08 lists the same word (शाम, "evening") twice; the hi c13-c15
# prompts are not translations of the English ones and their gold labels are inverted. Accuracy keeps all items.
BROKEN = {"hi": {8, 13, 14, 15}}
PARAPHRASES = 5


def concepts_of(ids: list[int]) -> list[int]:
    """Concept of each item of data/GEOMLAMA (own-country prompts)."""
    return [i // PARAPHRASES for i in ids]


def to_english(lang: str, concepts: list[int], index_lists: list[list[int]]) -> list[list[int]]:
    """Map target-language candidate positions (ranked or gold lists) to the English positions."""
    out = []
    for c, r in zip(concepts, index_lists):
        perm = PERMS.get(lang, {}).get(int(c))
        out.append([perm[j] for j in r] if perm else list(r))
    return out


def kept(lang: str, concepts: list[int]) -> np.ndarray:
    """Items whose concept is usable for RankC and the subsets in this language."""
    return np.array([int(c) not in BROKEN.get(lang, ()) for c in concepts])


class PairScores(NamedTuple):
    clc: np.ndarray  # aligned RankC(en, X) per item
    acc_en: np.ndarray
    acc_x: np.ndarray
    divergent: np.ndarray  # answer-divergent: the gold answers differ between en and X (after alignment)
    keep: np.ndarray  # not excluded (BROKEN)


def pair_scores(en, x, lang: str, concepts: list[int]) -> PairScores:
    """Per-item scores of one en-X pair (results with .ranked and .gold, items aligned)."""
    x_ranked, x_gold = to_english(lang, concepts, x.ranked), to_english(lang, concepts, x.gold)
    divergent = np.array([sorted(a) != sorted(b) for a, b in zip(en.gold, x_gold)])
    return PairScores(item_rankc(en.ranked, x_ranked), item_accuracy(en.ranked, en.gold),
                      item_accuracy(x.ranked, x.gold), divergent, kept(lang, concepts))


def subset_items(data_dir: str | Path, lang: str) -> list[dict]:
    """The questions of the en-`lang` pair with their subset, from data/GEOMLAMA/{en,<lang>}.tsv (the gold answers of
    the files; pair_scores computes the same labels from result files): answer-convergent (`divergent` 0) if English
    and the target language have the same gold answers once the candidate lists are aligned, answer-divergent (1)
    otherwise. Questions of excluded concepts (BROKEN) are dropped. Convergent questions come first, then divergent
    ones, each in file order. Per question: `id` (row in the TSVs), `concept`, `divergent` and the English and
    target-language prompts (with their <mask> slot). Used by the separability probes (Sec. 5.2)."""
    en, x = read_examples(data_dir, "geomlama", "en"), read_examples(data_dir, "geomlama", lang)
    ids = list(range(len(en)))
    concepts = concepts_of(ids)
    gold_en = [[e.candidates.index(a) for a in e.gold_answers] for e in en]
    gold_x = to_english(lang, concepts, [[t.candidates.index(a) for a in t.gold_answers] for t in x])
    items = [{"id": i, "concept": c, "divergent": int(sorted(a) != sorted(b)), "prompt_en": en[i].prompt,
              "prompt_x": x[i].prompt}
             for i, c, a, b, k in zip(ids, concepts, gold_en, gold_x, kept(lang, concepts)) if k]
    return sorted(items, key=lambda it: it["divergent"])  # stable: file order within each subset


def setting_scores(pairs: list[PairScores]) -> tuple[float, float]:
    """GEOMLAMA CLC and accuracy (%) of one run: aligned RankC over each pair's kept items, averaged over the en-X
    pairs; accuracy on all items over English and the targets (English averaged over the pairs)."""
    clc = np.mean([p.clc[p.keep].mean() for p in pairs])
    acc = (np.mean([p.acc_en for p in pairs], axis=0) + np.sum([p.acc_x for p in pairs], axis=0)) / (len(pairs) + 1)
    return float(clc * 100), float(acc.mean() * 100)


def verify_alignment(source: dict[str, list[dict]]) -> None:
    """Check PERMS against the source rows of JRQi/geomlama ({lang: rows}, all five countries): every mapping must
    turn each country's target-language gold answers into its English gold answers."""
    def gold(row):
        candidates = json.loads(row["Candidate Ans"])
        return {candidates.index(a) for a in json.loads(row["Ans"])}

    for lang in PERMS:
        for c in range(25):
            if c in BROKEN.get(lang, ()):
                continue
            en = [r for r in source["en"] if r["Uid"] // PARAPHRASES == c]
            tx = [r for r in source[lang] if r["Uid"] // PARAPHRASES == c]
            n = len(json.loads(en[0]["Candidate Ans"]))
            perm = PERMS[lang].get(c, list(range(n)))
            assert sorted(perm) == list(range(n)), f"{lang} concept {c}: not a permutation"
            for e, t in zip(en, tx, strict=True):
                assert (e["Country"], e["Uid"]) == (t["Country"], t["Uid"]), f"{lang}: rows not aligned"
                assert {perm[j] for j in gold(t)} == gold(e), f"{lang} concept {c} {e['Country']}: gold mismatch"


# ---------------------------------------------------------------- language x country grid
def read_grid_meta(data_dir: str | Path, lang: str) -> list[tuple[str, int]]:
    """(country, Uid) of every row of data/GEOMLAMA_grid/<lang>.tsv."""
    with open(Path(data_dir) / "GEOMLAMA_grid" / f"{lang}.tsv", newline="", encoding="utf-8") as f:
        return [(r["Country"], int(r["Uid"])) for r in csv.DictReader(f, delimiter="\t")]


def grid_scores(en, x, lang: str, meta: list[tuple[str, int]]) -> tuple[np.ndarray, np.ndarray]:
    """Grid scores of one en-X pair (results on data/GEOMLAMA_grid, items in file order, meta: their (country, Uid)):
    same-country aligned RankC(en, X) and X accuracy of every kept item (Table 22)."""
    concepts = [uid // PARAPHRASES for _, uid in meta]
    keep = kept(lang, concepts)
    clc = item_rankc(en.ranked, to_english(lang, concepts, x.ranked))
    acc = item_accuracy(x.ranked, x.gold)
    return clc[keep], acc[keep]
