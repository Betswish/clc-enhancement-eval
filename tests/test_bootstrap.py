import numpy as np
import pytest

from clc.bootstrap import paired_bootstrap_ci, paired_bootstrap_ci_kept, significant


def test_deterministic_and_brackets_the_mean():
    d = np.random.default_rng(3).normal(0.02, 0.1, size=500)
    a, b = paired_bootstrap_ci(d, n_resamples=2000), paired_bootstrap_ci(d, n_resamples=2000)
    assert a == b
    mean, lo, hi = a
    assert mean == pytest.approx(d.mean())
    assert lo < mean < hi


def test_same_draws_as_the_original_script():
    """The first CI of analysis/bootstrap_ci.py (global default_rng(0)) used exactly these resamples."""
    d = np.random.default_rng(5).normal(size=300)
    idx = np.random.default_rng(0).integers(0, len(d), size=(10_000, len(d)))
    lo, hi = np.percentile(d[idx].mean(axis=1) * 100, [2.5, 97.5])
    mean, lo2, hi2 = paired_bootstrap_ci(d)
    assert (100 * lo2, 100 * hi2) == pytest.approx((lo, hi))


def test_significance():
    assert significant(0.1, 0.5) and significant(-0.5, -0.1)
    assert not significant(-0.1, 0.2)
    _, lo, hi = paired_bootstrap_ci(np.full(50, 0.3) + np.linspace(-0.01, 0.01, 50), n_resamples=500)
    assert significant(lo, hi)
    _, lo, hi = paired_bootstrap_ci(np.linspace(-1, 1, 51), n_resamples=500)
    assert not significant(lo, hi)


def test_constant_deltas_have_a_degenerate_interval():
    mean, lo, hi = paired_bootstrap_ci(np.full(20, 0.25), n_resamples=100)
    assert mean == lo == hi == pytest.approx(0.25)


def test_kept_version_reduces_to_the_plain_one():
    d = np.random.default_rng(7).normal(size=(3, 40))
    keep = np.ones_like(d, dtype=bool)
    mean, lo, hi = paired_bootstrap_ci_kept(d, keep, n_resamples=1000)
    mean2, lo2, hi2 = paired_bootstrap_ci(d.mean(axis=0), n_resamples=1000)
    assert (mean, lo, hi) == pytest.approx((mean2, lo2, hi2))


def test_kept_version_ignores_excluded_items():
    d = np.zeros((2, 40))
    d[1, :20] = 100.0  # excluded items of pair 1 must not count
    keep = np.ones((2, 40), dtype=bool)
    keep[1, :20] = False
    mean, lo, hi = paired_bootstrap_ci_kept(d, keep, n_resamples=200)
    assert mean == lo == hi == 0.0
