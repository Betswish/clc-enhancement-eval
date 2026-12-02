"""Shared code of the separability probes (Sec. 5.2: Table 8 and Figure 3; App. A, Significance testing).

For each en-X pair, the GEOMLAMA questions are split into answer-convergent (label 0: English and X have the same
gold answers once the candidate lists are aligned) and answer-divergent (label 1) questions, as in Sec. 5.1
(clc.geomlama.subset_items, written by prepare_data.py). Each
question is represented by features of its English and its X prompt (final-token hidden states of a model, or
TF-IDF / Word2Vec vectors), combined by concatenation (or mean, absolute difference, mean + difference), and a
logistic-regression probe predicts its label.

A topic (`concept`, as in clc.geomlama) is one question with its 5 paraphrases; its paraphrases share their gold
answers and hence their label. Folds are therefore split by topic, so the paraphrases of a test question are never
seen in training, and the permutation test reassigns the labels between topics.

Fold assignments come from scikit-learn's StratifiedGroupKFold(shuffle=True). Versions before 1.8 shuffle the
per-topic class counts without the topics, so their folds are split by topic but not stratified, and assign topics
to folds differently. Table 8 of the paper was computed with scikit-learn 1.9.0 (the pinned version), the submitted
Figure 3 with 1.7.2 (see README.md).
"""
import json
from pathlib import Path

import numpy as np
from joblib import Parallel, delayed
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from clc.config import DATASETS

PAIRS = DATASETS["geomlama"].langs[1:]  # target languages of the en-X pairs: zh hi fa sw
LEXICAL = ("tfidf", "word2vec")  # lexical representations (lexical_features.py)
COMBINATIONS = ("concat", "mean", "absdiff", "mean_absdiff")  # English + target features -> one vector
SEED = 13  # fold assignment r uses random_state SEED + r; also the Word2Vec seed
FOLDS = 5
REPEATS = 10  # fold assignments averaged for the ROC-AUC of Table 8
N_PERM = 200  # topic-level label permutations of the significance test


# ---------------------------------------------------------------- data
def items_path(data_dir: str | Path, lang: str) -> Path:
    return Path(data_dir) / "separability" / f"en-{lang}.json"


def read_items(data_dir: str | Path, lang: str) -> list[dict]:
    """The questions written by prepare_data.py for the en-`lang` pair (clc.geomlama.subset_items)."""
    return json.loads(items_path(data_dir, lang).read_text(encoding="utf-8"))


def text(prompt: str) -> str:
    """The text that is encoded: the prompt with its <mask> slot, double spaces collapsed, stripped."""
    return prompt.replace("  ", " ").strip()


# ---------------------------------------------------------------- features
def combine(h_en: np.ndarray, h_x: np.ndarray, combination: str = "concat") -> np.ndarray:
    """Features of a question from its English and target-language vectors (one row per question)."""
    if combination == "concat":
        return np.concatenate([h_en, h_x], axis=1)
    if combination == "mean":
        return (h_en + h_x) / 2.0
    if combination == "absdiff":
        return np.abs(h_en - h_x)
    if combination == "mean_absdiff":
        return np.concatenate([(h_en + h_x) / 2.0, np.abs(h_en - h_x)], axis=1)
    raise ValueError(f"unknown combination: {combination}")


def features_path(results_dir: str | Path, representation: str, lang: str) -> Path:
    """results/separability/<representation>/en-<lang>.npz (representation: model key, 'tfidf' or 'word2vec')."""
    return Path(results_dir) / "separability" / representation / f"en-{lang}.npz"


def save_features(path: Path, items: list[dict], layers: dict[int, np.ndarray]) -> None:
    """Labels, topics, ids and the concatenated [English; target] features of every layer (layer 0: lexical)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, y=np.array([it["divergent"] for it in items]), concepts=np.array([it["concept"] for it in items]),
             ids=np.array([it["id"] for it in items]),
             **{f"layer{k}": np.asarray(v, dtype=np.float32) for k, v in layers.items()})


def load_features(path: Path, combination: str = "concat") -> tuple[np.ndarray, np.ndarray, dict[int, np.ndarray]]:
    """(labels, topics, {layer: features}) of a features file; other combinations are derived from the halves."""
    d = np.load(path)
    layers = {}
    for key in sorted((k for k in d.files if k.startswith("layer")), key=lambda k: int(k[5:])):
        X = d[key].astype(np.float32)
        half = X.shape[1] // 2
        layers[int(key[5:])] = X if combination == "concat" else combine(X[:, :half], X[:, half:], combination)
    return d["y"], d["concepts"], layers


def table_layers(layers: list[int]) -> dict[str, int]:
    """Layers of Table 8: the middle (number N // 2 + 1 of N) and the last layer; lexical features have layer 0."""
    layers = sorted(layers)
    return {"lexical": layers[0]} if layers == [0] else {"mid": layers[len(layers) // 2], "last": layers[-1]}


# ---------------------------------------------------------------- probes
def make_probe():
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced",
                                                              solver="liblinear"))


def concept_folds(y: np.ndarray, concepts: np.ndarray, seed: int = SEED) -> list[tuple[np.ndarray, np.ndarray]]:
    """(train, test) indices of the FOLDS folds of one fold assignment; a topic is never split across folds."""
    cv = StratifiedGroupKFold(n_splits=FOLDS, shuffle=True, random_state=seed)
    return list(cv.split(np.zeros(len(y)), y, concepts))


def oof_scores(X: np.ndarray, y: np.ndarray, concepts: np.ndarray, seed: int = SEED) -> np.ndarray:
    """Out-of-fold probe scores (decision function = logit): each question is scored by the probe trained on the
    other folds."""
    scores = np.zeros(len(y))
    for train, test in concept_folds(y, concepts, seed):
        scores[test] = make_probe().fit(X[train], y[train]).decision_function(X[test])
    return scores


def oof_auc(X: np.ndarray, y: np.ndarray, concepts: np.ndarray, repeats: int = REPEATS, seed: int = SEED) -> float:
    """ROC-AUC of the pooled out-of-fold scores, averaged over `repeats` fold assignments."""
    return float(np.mean([roc_auc_score(y, oof_scores(X, y, concepts, seed + r)) for r in range(repeats)]))


def permuted_labels(y: np.ndarray, concepts: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """The labels reassigned at random between topics (the number of answer-divergent topics stays the same)."""
    topics = np.unique(concepts)
    label = {c: y[concepts == c][0] for c in topics}
    shuffled = dict(zip(topics, rng.permutation([label[c] for c in topics])))
    return np.array([shuffled[c] for c in concepts])


def p_value(observed: float, null: np.ndarray) -> float:
    """p = (1 + k) / (1 + n): k of the n permuted runs reach at least the observed ROC-AUC."""
    return float((1 + (np.asarray(null) >= observed).sum()) / (1 + len(null)))


def permutation_test(X: np.ndarray, y: np.ndarray, concepts: np.ndarray, n_perm: int = N_PERM, seed: int = 0,
                     repeats: int = REPEATS, n_jobs: int = -1) -> tuple[float, np.ndarray, float]:
    """Observed ROC-AUC, the ROC-AUCs of the full evaluation rerun with permuted labels, and the p-value.
    Permutation i draws from np.random.default_rng([seed, i]) (the paper: seed = layer number)."""
    observed = oof_auc(X, y, concepts, repeats)
    rngs = [np.random.default_rng([seed, i]) for i in range(n_perm)]
    null = np.array(Parallel(n_jobs=n_jobs)(delayed(oof_auc)(X, permuted_labels(y, concepts, rng), concepts, repeats)
                                            for rng in rngs))
    return observed, null, p_value(observed, null)
