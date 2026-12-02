"""95% paired bootstrap confidence intervals for method-induced changes (App. A, Significance testing).

Per-question differences (method - base) are resampled with replacement, keeping a question's language versions
together (each question's score is already averaged over languages); the CI is the 2.5th-97.5th percentile of the
resampled mean difference. A change is significant if the CI excludes zero. Every CI draws its own resamples from a
fresh generator (seed 0), so a result does not depend on which other CIs were computed before it.
"""
import numpy as np

from .config import BOOTSTRAP_RESAMPLES

PERCENTILES = (2.5, 97.5)


def paired_bootstrap_ci(deltas, n_resamples: int = BOOTSTRAP_RESAMPLES, seed: int = 0) -> tuple[float, float, float]:
    """(mean difference, CI low, CI high) for per-question differences `deltas`, in the units of `deltas`."""
    deltas = np.asarray(deltas, dtype=float)
    idx = np.random.default_rng(seed).integers(0, len(deltas), size=(n_resamples, len(deltas)))
    lo, hi = np.percentile(deltas[idx].mean(axis=1), PERCENTILES)
    return float(deltas.mean()), float(lo), float(hi)


def paired_bootstrap_ci_kept(deltas, keep, n_resamples: int = BOOTSTRAP_RESAMPLES,
                             seed: int = 0) -> tuple[float, float, float]:
    """Like paired_bootstrap_ci for the mean over language pairs of each pair's mean difference over its kept
    questions. deltas, keep: [pairs, questions]; questions are resampled jointly for all pairs (GEOMLAMA RankC, where
    defective concepts are excluded for some languages)."""
    d, k = np.asarray(deltas, dtype=float), np.asarray(keep, dtype=float)
    idx = np.random.default_rng(seed).integers(0, d.shape[1], size=(n_resamples, d.shape[1]))
    boot = ((d[:, idx] * k[:, idx]).sum(2) / k[:, idx].sum(2)).mean(0)
    lo, hi = np.percentile(boot, PERCENTILES)
    return float(((d * k).sum(1) / k.sum(1)).mean()), float(lo), float(hi)


def significant(lo: float, hi: float) -> bool:
    """A significant improvement (lo > 0) or drop (hi < 0)."""
    return lo > 0 or hi < 0
