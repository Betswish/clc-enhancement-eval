import csv
import json
from pathlib import Path

import numpy as np
import pytest

from clc.geomlama import (BROKEN, PERMS, concepts_of, grid_scores, kept, pair_scores, setting_scores, subset_items,
                          to_english, verify_alignment)
from clc.metrics import item_rankc
from clc.scoring import LangResult


def result(ranked, gold, ids=None):
    return LangResult(ids or list(range(len(ranked))), gold, ranked, [[0.0] * len(r) for r in ranked], 0.0)


def test_perms_are_permutations():
    for lang, perms in PERMS.items():
        for c, perm in perms.items():
            assert sorted(perm) == list(range(len(perm))), (lang, c)


def test_concepts_and_kept():
    assert concepts_of([0, 4, 5, 124]) == [0, 0, 1, 24]
    concepts = concepts_of(list(range(125)))
    assert kept("hi", concepts).sum() == 125 - 5 * len(BROKEN["hi"])
    assert kept("zh", concepts).all()


def test_to_english_maps_hindi_left_right():
    # hi concept 0 lists [left, right, ...] where English lists [right, left, ...]
    assert to_english("hi", [0, 2], [[0, 1, 2, 3], [0, 1, 2, 3]]) == [[1, 0, 2, 3], [0, 1, 2, 3]]


def test_pair_scores_alignment_and_subsets():
    # item 0 (concept 0): Hindi ranks its own position 1 first = English position 0 -> same answer after alignment
    en = result([[0, 1, 2, 3], [0, 1, 2, 3]], [[0], [0]], ids=[0, 40])
    hi = result([[1, 0, 2, 3], [1, 0, 2, 3]], [[1], [1]], ids=[0, 40])
    s = pair_scores(en, hi, "hi", concepts_of(en.ids))
    assert s.clc[0] == pytest.approx(1.0)  # aligned rankings agree completely
    assert s.clc[1] == pytest.approx(item_rankc([[0, 1, 2, 3]], [[1, 0, 2, 3]])[0])  # concept 8: no mapping
    assert list(s.divergent) == [False, True]
    assert list(s.keep) == [True, False]  # concept 8 is excluded for Hindi
    assert list(s.acc_x) == [1.0, 1.0]  # accuracy needs no alignment


def test_setting_scores_average_kept_rankc_and_all_accuracy():
    en = result([[0, 1], [0, 1]], [[0], [1]], ids=[0, 40])
    zh = result([[0, 1], [1, 0]], [[0], [0]], ids=[0, 40])
    hi = result([[1, 0], [1, 0]], [[0], [0]], ids=[0, 40])
    pairs = [pair_scores(en, zh, "zh", [0, 8]), pair_scores(en, hi, "hi", [5, 8])]
    clc, acc = setting_scores(pairs)
    w2 = np.exp([2, 1]) / np.exp([2, 1]).sum()
    assert clc == pytest.approx(100 * ((1 + w2[1]) / 2 + w2[1]) / 2)  # hi: only its kept item 0
    assert acc == pytest.approx(100 * np.mean([(1 + 1 + 0) / 3, (0 + 0 + 0) / 3]))


def synthetic_source():
    """Source rows consistent with PERMS: target candidate j translates English candidate PERMS[lang][c][j]."""
    countries = ["us", "china", "india", "iran", "kenya"]
    size = {c: max([len(p[c]) for p in PERMS.values() if c in p] or [2]) for c in range(25)}
    source = {lang: [] for lang in ["en", *PERMS]}
    for c in range(25):
        n = size[c]
        for k, country in enumerate(countries):
            gold_en = [k % n]
            for _ in range(5):
                for lang in source:
                    perm = PERMS.get(lang, {}).get(c, list(range(n)))
                    cands = [f"{lang}:{c}:{perm[j]}" for j in range(n)]
                    gold = [cands[j] for j in range(n) if perm[j] in gold_en]
                    source[lang].append({"Uid": 5 * c + k, "Country": country, "Ans": json.dumps(gold),
                                         "Candidate Ans": json.dumps(cands)})
    return source


def test_verify_alignment():
    source = synthetic_source()
    verify_alignment(source)
    for r in source["zh"]:  # zh concept 3 lists its candidates in reverse without a mapping
        if r["Uid"] // 5 == 3:
            r["Candidate Ans"] = json.dumps(json.loads(r["Candidate Ans"])[::-1])
    with pytest.raises(AssertionError):
        verify_alignment(source)


def test_grid_scores_align_and_drop_broken_concepts():
    # Uids 10-12 (concept 2, same candidate order), 40 (concept 8, BROKEN for hi), 35 (concept 7, swapped in hi)
    meta = [("us", 10), ("china", 11), ("india", 12), ("us", 40), ("us", 35)]
    en = result([[0, 1], [0, 1], [1, 0], [0, 1], [0, 1]], [[0], [0], [1], [0], [0]])
    hi = result([[0, 1], [0, 1], [0, 1], [0, 1], [1, 0]], [[0], [0], [1], [0], [1]])
    clc, acc = grid_scores(en, hi, "hi", meta)
    assert list(acc) == [1.0, 1.0, 0.0, 1.0]  # Uid 40 dropped
    assert clc[:2].tolist() == [1.0, 1.0] and clc[3] == 1.0  # Uid 35: hi [1, 0] = en [0, 1] after alignment
    assert clc[2] == pytest.approx(item_rankc([[1, 0]], [[0, 1]])[0])


def write_geomlama(data_dir: Path, lang: str, rows: list[tuple[str, list[str], list[str]]]) -> None:
    path = data_dir / "GEOMLAMA" / f"{lang}.tsv"
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, delimiter="\t")
        writer.writerow(["Prompt", "Ans", "Candidate Ans", "Ans Index"])
        for prompt, gold, cands in rows:
            writer.writerow([prompt, gold, cands, [cands.index(a) for a in gold]])


def test_subset_items_align_candidates_exclude_broken_concepts_and_order(tmp_path):
    # 9 Hindi concepts x 5 paraphrases; concepts 0 and 1 list left before right (PERMS), concept 8 is excluded
    words = ["right", "left", "middle", "anywhere"]
    hi_answer = {1: 1, 3: 2}  # English position of the Hindi gold answer (default 0: the English answer, "right")
    en_rows, hi_rows = [], []
    for i in range(45):
        c = i // 5
        perm = PERMS["hi"].get(c, list(range(4)))  # Hindi position j holds English candidate perm[j]
        en_cands = words[:len(perm)]
        hi_cands = [f"hi-{en_cands[p]}" for p in perm]
        en_rows.append((f"en {i} <mask>", ["right"], en_cands))
        hi_rows.append((f"hi {i} <mask>", [f"hi-{en_cands[hi_answer.get(c, 0)]}"], hi_cands))
    write_geomlama(tmp_path, "en", en_rows)
    write_geomlama(tmp_path, "hi", hi_rows)
    items = subset_items(tmp_path, "hi")
    # concept 0: Hindi position 1 = English position 0 (convergent although the raw positions differ);
    # concept 1: Hindi position 0 = English "left" (divergent although the raw positions agree); concept 3: divergent
    divergent = {it["concept"] for it in items if it["divergent"]}
    assert divergent == {1, 3}
    assert {it["concept"] for it in items} == set(range(8))  # concept 8 (BROKEN for Hindi) is dropped
    assert [it["id"] for it in items] == [i for c in (0, 2, 4, 5, 6, 7, 1, 3) for i in range(5 * c, 5 * c + 5)]
    assert items[0] == {"id": 0, "concept": 0, "divergent": 0, "prompt_en": "en 0 <mask>", "prompt_x": "hi 0 <mask>"}
