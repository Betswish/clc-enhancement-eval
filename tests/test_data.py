import dataclasses
import json
import random

import pytest

from clc.config import DATASETS, DEV_SIZE, FIT_SIZE
from clc.data import eval_items, global_mmlu_key, mmmlu_culture_labels, read_examples, sample_pairs, split_ids


def test_split_sizes_and_disjointness():
    ids = split_ids(1000, 800)
    assert len(ids["train"]) == 800 and len(ids["test"]) == 200
    assert set(ids["train"]).isdisjoint(ids["test"]) and set(ids["train"]) | set(ids["test"]) == set(range(1000))
    assert ids["dev"] == ids["train"][-DEV_SIZE:] and ids["fit"] == ids["train"][:FIT_SIZE]
    assert set(ids["dev"]).isdisjoint(ids["fit"])
    assert split_ids(1000, 800) == ids  # deterministic


def test_split_is_the_original_draw():
    """Same calls as data/sampling.py (random.seed(0); random.sample(list(range(n)), k)) and the scorer."""
    random.seed(0)
    train = random.sample(list(range(6792)), 5000)
    test = list(set(range(6792)) - set(train))
    ids = split_ids(6792, 5000)
    assert ids["train"] == train and ids["test"] == test
    scorer = set(random.Random(0).sample(range(6792), 5000))  # probe_*_optimized.build_test_split
    assert sorted(ids["test"]) == [i for i in range(6792) if i not in scorer]
    assert sorted(ids["test"])[:3] == [7, 10, 14]  # BMLAMA: the first test questions


def write_tsv(path, header, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(["\t".join(header)] + ["\t".join(r) for r in rows]) + "\n", encoding="utf-8")


def test_read_examples_formats(tmp_path):
    write_tsv(tmp_path / "BMLAMA17" / "en.tsv", ["Prompt", "Ans", "Candidate Ans", "Subject"],
              [["X was born in <mask>.", "Madrid", "Rome, Madrid", "X"]])
    write_tsv(tmp_path / "BMLAMA17" / "zh.tsv", ["Prompt", "Ans", "Candidate", "Ans", "Subject"],  # malformed header
              [["X出生于<mask>。", "马德里", "罗马, 马德里", "X"]])
    write_tsv(tmp_path / "MMMLU" / "en.tsv", ["Prompt", "Ans", "Candidate Ans"],
              [["Question: q\nA. a\nB. b\nAnswer:<mask>".replace("\n", " "), " B", "[' A', ' B']"]])
    write_tsv(tmp_path / "GEOMLAMA" / "en.tsv", ["Prompt", "Ans", "Candidate Ans", "Ans Index"],
              [["Eat with <mask>.", "['knife', 'fork']", "['knife', 'fork', 'chopsticks']", "[0, 1]"]])
    (b,) = read_examples(tmp_path, "bmlama", "en")
    assert b.gold_answers == ["Madrid"] and b.candidates == ["Rome", "Madrid"]
    assert read_examples(tmp_path, "bmlama", "zh")[0].candidates == ["罗马", "马德里"]
    (m,) = read_examples(tmp_path, "mmmlu", "en")
    assert m.gold_answers == [" B"] and m.candidates == [" A", " B"]
    (g,) = read_examples(tmp_path, "geomlama", "en")
    assert g.gold_answers == ["knife", "fork"] and len(g.candidates) == 3


def test_eval_items_ascending(tmp_path, monkeypatch):
    rows = [[f"q{i} <mask>", "a", "a, b"] for i in range(30)]
    write_tsv(tmp_path / "BMLAMA17" / "en.tsv", ["Prompt", "Ans", "Candidate Ans"], rows)
    monkeypatch.setitem(DATASETS, "bmlama", dataclasses.replace(DATASETS["bmlama"], n_train=20))
    ids, examples = eval_items(tmp_path, "bmlama", "en")
    assert ids == sorted(split_ids(30, 20)["test"]) and len(ids) == 10
    assert [e.prompt for e in examples] == [f"q{i} <mask>" for i in ids]
    # GEOMLAMA has no split: every item, in file order
    write_tsv(tmp_path / "GEOMLAMA" / "en.tsv", ["Prompt", "Ans", "Candidate Ans"],
              [[f"g{i} <mask>", "['a']", "['a', 'b']"] for i in range(7)])
    assert eval_items(tmp_path, "geomlama", "en")[0] == list(range(7))


def rows_for(langs, n, n_cands=3):
    def row(lang, i):
        candidates = [f"{lang}{i}c{j}" for j in range(n_cands)]
        return {"Prompt": f" {lang} q{i} ", "Ans": candidates[0], "Candidate Ans": repr(candidates)}
    return {lang: [row(lang, i) for i in range(n)] for lang in langs}


def test_sample_pairs_bilingual():
    rows = rows_for(["en", "fr"], 50)
    pairs = sample_pairs(rows, ["en", "fr"], n_train=10, n_pairs=30)
    assert len(pairs) == 30 and pairs == sample_pairs(rows, ["en", "fr"], 10, 30)
    train = split_ids(50, 10)["train"]
    assert [p["prompt_1"] for p in pairs[:10]] == [f"en q{i}" for i in train]  # stripped, training order
    for p in pairs:  # the same candidate positions in both languages
        i = int(p["prompt_1"].split("q")[1])
        a, b = p["chosen_1"].split("c")[-1], p["rejected_1"].split("c")[-1]
        assert a != b and p["chosen_2"] == f"fr{i}c{a}" and p["rejected_2"] == f"fr{i}c{b}"


def test_sample_pairs_joint_covers_all_language_pairs():
    langs = ["en", "fr", "de", "zh"]
    pairs = sample_pairs(rows_for(langs, 40), langs, n_train=20, n_pairs=200)
    seen = {(p["prompt_1"].split()[0], p["prompt_2"].split()[0]) for p in pairs}
    assert seen == {(a, b) for k, a in enumerate(langs) for b in langs[k + 1:]}


def test_sample_pairs_skips_items_with_one_candidate():
    rows = rows_for(["en", "fr"], 10)
    rows["fr"][3]["Candidate Ans"] = "['only']"
    assert len(sample_pairs(rows, ["en", "fr"], 10, 10)) == 9
    with pytest.raises(ValueError):
        sample_pairs(rows, ["en", "fr"], 10, 15)


def test_mmmlu_culture_labels(tmp_path):
    prompt = "Question: What is  2+2?\nA. 3\nB. 4\nC. 5\nD. 6\nAnswer:<mask>"
    other = "Question: Unlabelled?\nA. a\nB. b\nC. c\nD. d\nAnswer:<mask>"
    path = tmp_path / "MMMLU" / "en.tsv"
    path.parent.mkdir()
    import csv
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, delimiter="\t")
        w.writerows([["Prompt", "Ans", "Candidate Ans"], [prompt, " B", "[' A', ' B', ' C', ' D']"],
                     [other, " A", "[' A', ' B', ' C', ' D']"]])
    key = global_mmlu_key("What is 2+2?", ["3", "4", "5", "6"])
    (tmp_path / "global_mmlu_labels.json").write_text(json.dumps({key: "CS"}))
    assert mmmlu_culture_labels(tmp_path) == {0: "CS"}
