import numpy as np
import pytest

from clc.metrics import accuracy, item_accuracy, item_rankc, language_scores, rankc, rankc_weights, setting_scores
from clc.scoring import LangResult


def result(ranked, gold):
    return LangResult(list(range(len(ranked))), gold, ranked, [[0.0] * len(r) for r in ranked], 0.0)


def test_rankc_weights_decay_and_sum_to_one():
    w = rankc_weights(4)
    assert w.sum() == pytest.approx(1.0)
    assert np.all(np.diff(w) < 0)
    assert w[0] / w[1] == pytest.approx(np.e)


def test_rankc_identical_rankings_is_one():
    assert item_rankc([[2, 0, 1, 3]], [[2, 0, 1, 3]])[0] == pytest.approx(1.0)


def test_rankc_hand_computed():
    # top-1 differ, top-2 agree as sets, top-3 differ by one: P@1 = 0, P@2 = 1, P@3 = 2/3, P@4 = 1
    w = rankc_weights(4)
    expected = w[0] * 0 + w[1] * 1 + w[2] * 2 / 3 + w[3] * 1
    assert item_rankc([[0, 1, 2, 3]], [[1, 0, 3, 2]])[0] == pytest.approx(expected)


def test_rankc_formula_of_the_paper_scripts():
    """Same value as the original consistency_*.py loop (softmax weights, overlap / len(set1))."""
    rng = np.random.default_rng(1)
    a = [list(rng.permutation(5)) for _ in range(20)]
    b = [list(rng.permutation(5)) for _ in range(20)]
    total = 0.0
    for x, y in zip(a, b):
        weight = np.exp([len(x) - k for k in range(len(x))]) / np.sum(np.exp([len(x) - k for k in range(len(x))]))
        for j in range(len(x)):
            s1, s2 = set(x[:j + 1]), set(y[:j + 1])
            total += weight[j] * len(s1 & s2) / len(s1)
    assert rankc(a, b) == pytest.approx(total / len(a))


def test_rankc_uses_length_of_first_ranking():
    # a target list with a dropped duplicate candidate (shorter) is compared up to the English length: P@4 = 3/4
    w = rankc_weights(4)
    assert item_rankc([[0, 1, 2, 3]], [[0, 1, 2]])[0] == pytest.approx(w[:3].sum() + w[3] * 3 / 4)


def test_rankc_rejects_different_item_counts():
    with pytest.raises(ValueError):
        item_rankc([[0, 1]], [[0, 1], [1, 0]])


def test_accuracy_single_and_multi_gold():
    ranked = [[2, 0, 1], [0, 1, 2], [1, 2, 0], [2, 1, 0]]
    gold = [[2], [1], [1, 2], [0, 1]]
    # top-1 hit, miss, both golds in top-2, one of two golds in top-2
    assert list(item_accuracy(ranked, gold)) == [1.0, 0.0, 1.0, 0.5]
    assert accuracy(ranked, gold) == pytest.approx(0.625)


def test_setting_scores_joint_and_bilingual():
    en = result([[0, 1], [1, 0]], [[0], [0]])  # accuracy 1, 0
    fr = result([[0, 1], [0, 1]], [[0], [0]])  # accuracy 1, 1
    de = result([[1, 0], [1, 0]], [[0], [0]])  # accuracy 0, 0
    acc, clc = setting_scores({"fr": (en, fr), "de": (en, de)})
    assert list(acc) == pytest.approx([2 / 3, 1 / 3])  # mean over en, fr, de
    w = rankc_weights(2)
    assert list(clc) == pytest.approx([(1 + w[1]) / 2, (w[1] + 1) / 2])
    # bilingual: English averaged over the pairs first, then over [en] + targets
    en_de = result([[0, 1], [0, 1]], [[0], [0]])  # accuracy 1, 1
    acc, _ = setting_scores({"fr": (en, fr), "de": (en_de, de)})
    assert list(acc) == pytest.approx([(1 + 1 + 0) / 3, (0.5 + 1 + 0) / 3])


def test_language_scores():
    en = result([[0, 1], [1, 0]], [[0], [0]])
    fr = result([[0, 1], [0, 1]], [[0], [0]])
    scores = language_scores({"fr": (en, fr)})
    assert scores["en"] == (0.5, None)
    assert scores["fr"][0] == 1.0 and scores["fr"][1] == pytest.approx(rankc(en.ranked, fr.ranked))
