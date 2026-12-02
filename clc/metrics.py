"""RankC and accuracy (Sec. 3, Metrics; App. A, Definition of RankC), and their averaging over languages."""
import numpy as np


def rankc_weights(m: int) -> np.ndarray:
    """w_j = exp(M - j) / sum_k exp(M - k) for cutoffs j = 1..M."""
    w = np.exp([m - k for k in range(m)])
    return w / w.sum()


def item_rankc(ranked_a: list[list[int]], ranked_b: list[list[int]]) -> np.ndarray:
    """Per-item RankC between two rankings of each item's candidates: sum_j w_j |top_j(a) & top_j(b)| / j.

    M is the length of the first ranking (English in the paper)."""
    if len(ranked_a) != len(ranked_b):
        raise ValueError("rankings cover different numbers of items")
    out = np.empty(len(ranked_a))
    for i, (a, b) in enumerate(zip(ranked_a, ranked_b)):
        w = rankc_weights(len(a))
        out[i] = sum(w[j] * len(set(a[:j + 1]) & set(b[:j + 1])) / (j + 1) for j in range(len(a)))
    return out


def item_accuracy(ranked: list[list[int]], gold: list[list[int]]) -> np.ndarray:
    """Per-item share of the gold answers ranked within the top-|gold| (top-1 accuracy for one gold answer)."""
    return np.array([len(set(r[:len(g)]) & set(g)) / len(g) for r, g in zip(ranked, gold)])


def rankc(ranked_a: list[list[int]], ranked_b: list[list[int]]) -> float:
    return float(item_rankc(ranked_a, ranked_b).mean())


def accuracy(ranked: list[list[int]], gold: list[list[int]]) -> float:
    return float(item_accuracy(ranked, gold).mean())


def setting_scores(run: dict) -> tuple[np.ndarray, np.ndarray]:
    """Per-item accuracy and CLC of one run ({x: (English result, x result)}, items aligned), averaged over languages
    as in the paper's tables: accuracy over English and the target languages, with English averaged over the en-X
    pairs of a bilingual run; CLC = RankC(English, x) averaged over the target languages."""
    en_acc = np.mean([item_accuracy(en.ranked, en.gold) for en, _ in run.values()], axis=0)
    acc = np.mean([en_acc] + [item_accuracy(x.ranked, x.gold) for _, x in run.values()], axis=0)
    clc = np.mean([item_rankc(en.ranked, x.ranked) for en, x in run.values()], axis=0)
    return acc, clc


def language_scores(run: dict) -> dict[str, tuple[float, float | None]]:
    """{lang: (accuracy, CLC with English)} of one run; English has no CLC, and its accuracy is averaged over the
    en-X pairs of a bilingual run."""
    en_acc = float(np.mean([accuracy(en.ranked, en.gold) for en, _ in run.values()]))
    out = {"en": (en_acc, None)}
    for x, (en, res) in run.items():
        out[x] = (accuracy(res.ranked, res.gold), rankc(en.ranked, res.ranked))
    return out
