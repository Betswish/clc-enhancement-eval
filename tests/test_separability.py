"""Unit tests of the separability probes (experiments/4_separability: Sec. 5.2, Table 8, Figure 3)."""
import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("sklearn")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments" / "4_separability"))
import lexical_features as lex  # noqa: E402
import separability as sep  # noqa: E402


def topics_and_labels(n_topics=25, divergent=12, seed=0):
    """5 paraphrases per topic, one label per topic."""
    concepts = np.repeat(np.arange(n_topics), 5)
    label = np.random.default_rng(seed).permutation([1] * divergent + [0] * (n_topics - divergent))
    return label[concepts], concepts


def test_text_keeps_the_mask_and_collapses_double_spaces():
    assert sep.text("  People  keep <mask> when driving .  ") == "People keep <mask> when driving ."


def test_combine():
    h_en, h_x = np.array([[1.0, 2.0]]), np.array([[3.0, 6.0]])
    assert sep.combine(h_en, h_x).tolist() == [[1, 2, 3, 6]]
    assert sep.combine(h_en, h_x, "mean").tolist() == [[2, 4]]
    assert sep.combine(h_en, h_x, "absdiff").tolist() == [[2, 4]]
    assert sep.combine(h_en, h_x, "mean_absdiff").tolist() == [[2, 4, 2, 4]]
    with pytest.raises(ValueError):
        sep.combine(h_en, h_x, "sum")


def test_features_roundtrip_and_derived_combinations(tmp_path):
    rng = np.random.default_rng(0)
    items = [{"id": i, "concept": i // 5, "divergent": int(i >= 5)} for i in range(10)]
    h_en, h_x = rng.normal(size=(10, 3)).astype(np.float32), rng.normal(size=(10, 3)).astype(np.float32)
    path = tmp_path / "f.npz"
    sep.save_features(path, items, {2: sep.combine(h_en, h_x), 1: sep.combine(h_x, h_en)})
    y, concepts, layers = sep.load_features(path)
    assert y.tolist() == [0] * 5 + [1] * 5 and concepts.tolist() == [0] * 5 + [1] * 5
    assert list(layers) == [1, 2] and layers[2].dtype == np.float32
    assert np.array_equal(layers[2], np.concatenate([h_en, h_x], axis=1))
    _, _, mean = sep.load_features(path, "mean_absdiff")
    assert np.array_equal(mean[2], sep.combine(h_en, h_x, "mean_absdiff"))


def test_table_layers_middle_and_last():
    assert sep.table_layers(list(range(1, 29))) == {"mid": 15, "last": 28}  # Qwen2.5
    assert sep.table_layers(list(range(1, 35))) == {"mid": 18, "last": 34}  # Gemma3
    assert sep.table_layers(list(range(32, 0, -1))) == {"mid": 17, "last": 32}  # Aya
    assert sep.table_layers([0]) == {"lexical": 0}


def test_concept_folds_never_split_a_topic():
    y, concepts = topics_and_labels()
    for seed in range(sep.SEED, sep.SEED + sep.REPEATS):
        folds = sep.concept_folds(y, concepts, seed)
        assert len(folds) == sep.FOLDS
        assert sorted(np.concatenate([test for _, test in folds]).tolist()) == list(range(len(y)))
        for train, test in folds:
            assert not set(concepts[train]) & set(concepts[test])


def test_probe_finds_label_signal_but_not_topic_identity():
    y, concepts = topics_and_labels()
    rng = np.random.default_rng(1)
    signal = 2.0 * y[:, None] + rng.normal(size=(len(y), 8))
    assert sep.oof_auc(signal, y, concepts, repeats=2) > 0.95
    # features that only identify the topic: item-level folds would leak the label, topic-level folds do not
    identity = rng.normal(size=(25, 64))[concepts] + 0.1 * rng.normal(size=(len(y), 64))
    assert sep.oof_auc(identity, y, concepts, repeats=2) < 0.75
    scores = sep.oof_scores(signal, y, concepts)
    assert scores.shape == y.shape and np.array_equal(scores, sep.oof_scores(signal, y, concepts))


def test_permuted_labels_move_whole_topics():
    y, concepts = topics_and_labels()
    for i in range(20):
        perm = sep.permuted_labels(y, concepts, np.random.default_rng([0, i]))
        per_topic = {c: set(perm[concepts == c]) for c in np.unique(concepts)}
        assert all(len(s) == 1 for s in per_topic.values())
        assert sum(perm) == sum(y)  # the number of answer-divergent topics is kept
    # the topics are visited in sorted order: the paper's null distribution depends on it
    rng = np.random.default_rng([3, 7])
    expected = np.random.default_rng([3, 7]).permutation(y[::5])[concepts]
    assert np.array_equal(sep.permuted_labels(y, concepts, rng), expected)


def test_p_value():
    assert sep.p_value(0.8, np.array([0.5] * 190 + [0.9] * 10)) == pytest.approx(11 / 201)
    assert sep.p_value(0.8, np.array([0.8, 0.1])) == pytest.approx(2 / 3)  # ties count against the probe
    assert sep.p_value(0.8, np.array([0.5] * 191 + [0.9] * 9)) < 0.05  # 10/201: significant (Gemma3 en-zh Last)


def test_permutation_test_on_a_clear_signal():
    y, concepts = topics_and_labels()
    X = 3.0 * y[:, None] + np.random.default_rng(2).normal(size=(len(y), 4))
    observed, null, p = sep.permutation_test(X, y, concepts, n_perm=20, seed=0, repeats=1, n_jobs=1)
    assert observed > 0.95 and null.shape == (20,) and null.max() < observed and p == pytest.approx(1 / 21)


def test_lexical_tokens():
    assert lex.tokens("Watu  hula <mask> Kenya.") == ["watu", "hula", "<mask>", "kenya"]
    assert lex.tokens("人们一般会靠<mask>行驶。") == ["人们一般会靠", "<mask>", "行驶"]


def test_tfidf_vectors_share_one_vocabulary():
    en, x = ["the rice is <mask>", "people eat <mask>"], ["the rice is <mask>", "watu hula <mask>"]
    h_en, h_x = lex.tfidf_vectors(en, x)
    assert h_en.shape == h_x.shape and h_en.dtype == np.float32
    assert np.array_equal(h_en[0], h_x[0])
    assert np.allclose(np.linalg.norm(h_en, axis=1), 1.0)


def test_mean_vectors():
    class Vectors(dict):
        vector_size = 2

    wv = Vectors(a=np.array([1.0, 2.0]), b=np.array([3.0, 4.0]))
    out = lex.mean_vectors([["a", "b", "zz"], ["zz"]], wv)
    assert out.dtype == np.float32 and out.tolist() == [[2.0, 3.0], [0.0, 0.0]]


def test_word2vec_is_deterministic():
    pytest.importorskip("gensim")
    en, x = ["people keep <mask> when driving"] * 3, ["watu huendesha <mask>"] * 3
    a, b = lex.word2vec_vectors(en, x), lex.word2vec_vectors(en, x)
    assert a[0].shape == (3, 300) and all(np.array_equal(u, v) for u, v in zip(a, b))
