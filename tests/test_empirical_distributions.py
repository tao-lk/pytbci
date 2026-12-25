"""Distribution functions must agree with SciPy without importing it at runtime."""

from __future__ import annotations

import math

import numpy as np
import pytest

from tbci.empirical import _distributions as dist


def test_normal_distribution_matches_scipy():
    scipy_stats = pytest.importorskip("scipy.stats")
    xs = [-8.0, -3.0, -1.0, 0.0, 0.5, 2.0, 6.0]
    for x in xs:
        assert dist.normal_cdf(x) == pytest.approx(scipy_stats.norm.cdf(x), abs=1e-14)
        assert dist.normal_sf(x) == pytest.approx(scipy_stats.norm.sf(x), abs=1e-14)
    for p in [1e-8, 1e-4, 0.01, 0.05, 0.5, 0.95, 0.99, 1 - 1e-4]:
        assert dist.normal_ppf(p) == pytest.approx(scipy_stats.norm.ppf(p), rel=1e-10, abs=1e-12)


@pytest.mark.parametrize("df", [1, 2, 3, 5, 10, 30, 100])
def test_t_distribution_matches_scipy(df):
    scipy_stats = pytest.importorskip("scipy.stats")
    for x in [-10.0, -3.0, -1.0, 0.0, 0.5, 2.0, 10.0]:
        assert dist.t_cdf(x, df) == pytest.approx(scipy_stats.t.cdf(x, df), abs=1e-11)
        assert dist.t_sf(x, df) == pytest.approx(scipy_stats.t.sf(x, df), abs=1e-11)
    for p in [1e-6, 0.001, 0.025, 0.5, 0.975, 0.999]:
        expected = scipy_stats.t.ppf(p, df)
        got = dist.t_ppf(p, df)
        assert got == pytest.approx(expected, rel=1e-7, abs=1e-8)


@pytest.mark.parametrize("df", [1, 2, 5, 10, 50])
def test_chi2_distribution_matches_scipy(df):
    scipy_stats = pytest.importorskip("scipy.stats")
    for x in [0.0, 0.1, 1.0, 3.0, 10.0, 30.0, 80.0]:
        assert dist.chi2_cdf(x, df) == pytest.approx(scipy_stats.chi2.cdf(x, df), abs=1e-11)
        assert dist.chi2_sf(x, df) == pytest.approx(scipy_stats.chi2.sf(x, df), abs=1e-11)
    for p in [1e-5, 0.001, 0.025, 0.5, 0.95, 0.975]:
        expected = scipy_stats.chi2.ppf(p, df)
        assert dist.chi2_ppf(p, df) == pytest.approx(expected, rel=1e-7, abs=1e-8)


@pytest.mark.parametrize("df1,df2", [(1, 1), (1, 20), (3, 40), (5, 100), (10, 200)])
def test_f_distribution_matches_scipy(df1, df2):
    scipy_stats = pytest.importorskip("scipy.stats")
    for x in [0.01, 0.1, 0.5, 1.0, 3.0, 10.0, 50.0]:
        assert dist.f_cdf(x, df1, df2) == pytest.approx(scipy_stats.f.cdf(x, df1, df2), abs=1e-10)
        assert dist.f_sf(x, df1, df2) == pytest.approx(scipy_stats.f.sf(x, df1, df2), abs=1e-10)
    for p in [0.001, 0.025, 0.5, 0.95, 0.975, 0.999]:
        expected = scipy_stats.f.ppf(p, df1, df2)
        assert dist.f_ppf(p, df1, df2) == pytest.approx(expected, rel=1e-7, abs=1e-8)


def test_tail_and_boundary_behavior():
    assert dist.normal_cdf(0.0) == 0.5
    assert dist.normal_sf(0.0) == 0.5
    assert dist.t_cdf(0.0, 5) == pytest.approx(0.5, abs=1e-15)
    assert dist.t_two_sided_pvalue(0.0, 5) == pytest.approx(1.0)
    assert dist.chi2_cdf(0.0, 4) == 0.0
    assert dist.f_cdf(0.0, 2, 10) == 0.0
    assert math.isnan(dist.t_two_sided_pvalue(float("nan"), 5))
    assert dist.normal_ppf(0.5) == pytest.approx(0.0, abs=1e-15)
    with pytest.raises(ValueError):
        dist.normal_ppf(1.5)
    with pytest.raises(ValueError):
        dist.t_cdf(1.0, 0)