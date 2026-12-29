import math

import numpy as np
import pytest

from tbci import empirical as emp


def test_permutation_pvalue_variants():
    dist = np.array([-2.0, -0.5, 0.1, 0.5, 2.5])
    assert emp.permutation_pvalue(2.0, dist, "two-sided") == pytest.approx(3.0 / 6.0)
    assert emp.permutation_pvalue(2.5, dist, "greater") == pytest.approx(2.0 / 6.0)
    assert emp.permutation_pvalue(2.5, dist, "less") == pytest.approx(6.0 / 6.0)
    assert emp.permutation_pvalue(2.5, dist, "greater", add_one=False) == pytest.approx(1.0 / 5.0)
    with pytest.raises(ValueError):
        emp.permutation_pvalue(1.0, [], "two-sided")
    with pytest.raises(ValueError):
        emp.permutation_pvalue(1.0, dist, "central")


def test_placebo_exact_matches_manual_enumeration():
    y = np.array([0.3, 1.1, 0.9, 2.2, 2.8, 3.0])
    treat = np.array([0.0, 0.0, 1.0, 0.0, 1.0, 1.0])
    res = emp.placebo_test(y, treat, n_rep=999, scheme="permutation", exact=True)
    assert res.exact is True
    assert res.n_success == math.comb(6, 3) - 1
    assert res.n_fail == 0
    manual = []
    for i, j, k in __import__("itertools").combinations(range(6), 3):
        if (i, j, k) == (2, 4, 5):
            continue
        fake = np.zeros(6)
        fake[[i, j, k]] = 1.0
        manual.append(y[fake == 1].mean() - y[fake == 0].mean())
    manual_arr = np.asarray(manual)
    observed = y[treat == 1].mean() - y[treat == 0].mean()
    assert res.observed == pytest.approx(observed)
    assert np.allclose(np.sort(res.placebo), np.sort(manual_arr))
    expected_two = (1.0 + np.sum(np.abs(manual_arr) >= abs(observed))) / (len(manual_arr) + 1.0)
    expected_greater = (1.0 + np.sum(manual_arr >= observed)) / (len(manual_arr) + 1.0)
    assert res.pvalue_two_sided == pytest.approx(expected_two)
    assert res.pvalue_greater == pytest.approx(expected_greater)
    assert res.pvalue == pytest.approx(expected_two)


def test_placebo_ols_with_covariates_and_reproducibility():
    rng = np.random.default_rng(5)
    n = 40
    x = rng.normal(size=(n, 2))
    treat = (rng.uniform(size=n) < 0.5).astype(float)
    y = 1.0 + 0.8 * treat + x @ np.array([0.5, -0.3]) + rng.normal(scale=0.2, size=n)
    a = emp.placebo_test(y, treat, covariates=x, n_rep=99, seed=11)
    b = emp.placebo_test(y, treat, covariates=x, n_rep=99, seed=11)
    c = emp.placebo_test(y, treat, covariates=x, n_rep=99, seed=12)
    assert np.allclose(a.placebo, b.placebo)
    assert a.pvalue == pytest.approx(b.pvalue)
    assert not np.allclose(a.placebo, c.placebo)
    assert a.n_success == 99 and a.n_fail == 0
    assert 0.0 < a.pvalue <= 1.0


def test_placebo_cluster_permutation_requires_constant_treatment():
    y = np.arange(12, dtype=float)
    clusters = np.repeat([0, 1, 2, 3], 3)
    treat = np.repeat([0.0, 1.0, 0.0, 1.0], 3)
    res = emp.placebo_test(y, treat, clusters=clusters, scheme="cluster", n_rep=30, seed=3)
    assert res.n_success == 30
    assert res.placebo.size == 30
    bad_treat = treat.copy()
    bad_treat[0] = 1.0
    with pytest.raises(ValueError):
        emp.placebo_test(y, bad_treat, clusters=clusters, scheme="cluster", n_rep=5, seed=3)
    with pytest.raises(ValueError):
        emp.placebo_test(y, treat, scheme="cluster", n_rep=5)


def test_placebo_pseudo_time_and_unit():
    rng = np.random.default_rng(7)
    entity = np.repeat(np.arange(6), 4)
    time = np.tile(np.arange(4), 6)
    treat = rng.integers(0, 2, size=24).astype(float)
    y = 1.0 + 0.5 * treat + rng.normal(size=24)
    pt = emp.placebo_test(y, treat, entity=entity, time=time, scheme="pseudo_time",
                          n_rep=20, seed=4)
    assert pt.n_success == 20
    assert pt.scheme == "pseudo_time"
    pu = emp.placebo_test(y, treat, entity=entity, scheme="pseudo_unit",
                          n_rep=20, seed=4)
    assert pu.n_success == 20
    assert pu.scheme == "pseudo_unit"
    unbalanced_entity = np.array([0, 0, 0, 1, 1])
    with pytest.raises(ValueError):
        emp.placebo_test(np.array([1.0, 2.0, 3.0, 4.0, 5.0]),
                         np.array([0.0, 1.0, 0.0, 1.0, 0.0]),
                         entity=unbalanced_entity,
                         scheme="pseudo_unit", n_rep=5, seed=4)
    with pytest.raises(ValueError):
        emp.placebo_test(y, treat, entity=entity, scheme="pseudo_time", n_rep=5)


def test_placebo_counts_estimator_failures():
    y = np.array([0.2, 1.0, 1.5, 2.4, 3.1, 3.8])
    treat = np.array([0.0, 0.0, 1.0, 0.0, 1.0, 1.0])

    def flaky(yy, tt):
        if tt[0] == 1.0:
            raise RuntimeError("forced failure")
        return float(yy[tt == 1].mean() - yy[tt == 0].mean())

    res = emp.placebo_test(y, treat, estimator=flaky, n_rep=20, seed=2)
    assert res.n_success > 0
    assert res.n_fail > 0
    assert res.n_success + res.n_fail == 20
    assert res.failures


def test_placebo_alternative_and_result_dict():
    y = np.array([0.1, 0.3, 1.0, 2.0, 2.4, 2.8, 3.0])
    treat = np.array([0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 0.0])
    res = emp.placebo_test(y, treat, n_rep=50, seed=9, alternative="greater")
    assert res.alternative == "greater"
    assert res.pvalue == pytest.approx(res.pvalue_greater)
    payload = res.as_dict()
    assert payload["observed"] == pytest.approx(res.observed)
    assert payload["n_success"] == 50
    assert "Placebo test" in res.summary()
    with pytest.raises(ValueError):
        emp.placebo_test(y, treat, n_rep=10, alternative="upper")


def test_negative_control_test_matches_ols_hc1():
    rng = np.random.default_rng(21)
    n = 80
    x = rng.normal(size=n)
    treat = (rng.uniform(size=n) < 0.5).astype(float)
    y = 0.2 + 0.05 * treat + 0.4 * x + rng.normal(scale=0.5, size=n)
    res = emp.negative_control_test(y, treat, x, cov_type="HC1", alpha=0.1)
    fit = emp.OLS(y, np.column_stack([treat, x]), add_constant=True,
                  columns=["treat", "x"]).fit(cov_type="HC1", use_t=True)
    assert res.estimate == pytest.approx(fit.params[1])
    assert res.std_error == pytest.approx(fit.bse[1])
    assert res.t_stat == pytest.approx(fit.tvalues[1])
    assert res.p_value == pytest.approx(fit.pvalues[1])
    assert res.rejects_null is (res.p_value < 0.1)
    payload = res.as_dict()
    assert set(payload) >= {"estimate", "std_error", "p_value", "rejects_null"}
    with pytest.raises(ValueError):
        emp.negative_control_test(y, treat + 0.1)


def test_placebo_validation_errors():
    y = np.array([1.0, 2.0, 3.0, 4.0])
    treat = np.array([0.0, 1.0, 0.0, 1.0])
    with pytest.raises(ValueError):
        emp.placebo_test(y, treat[:3])
    with pytest.raises(ValueError):
        emp.placebo_test(y, treat, scheme="bad")
    with pytest.raises(TypeError):
        emp.placebo_test(y, treat, estimator="ols")
    with pytest.raises(ValueError):
        emp.placebo_test(y, treat, n_rep=0)
    with pytest.raises(ValueError):
        emp.placebo_test(y, [0.0, 1.0, 2.0, 1.0], exact=True)