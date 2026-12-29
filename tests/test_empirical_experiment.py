import itertools
import math

import numpy as np
import pytest

from tbci import empirical as emp


def test_simple_and_complete_randomization_reproducible_and_valid():
    a = emp.simple_randomization(50, n_arms=3, prob=[0.2, 0.3, 0.5], seed=7)
    b = emp.simple_randomization(50, n_arms=3, prob=[0.2, 0.3, 0.5], seed=7)
    assert np.array_equal(a.assignment, b.assignment)
    assert a.arm_counts == [int(v) for v in np.bincount(a.assignment, minlength=3)]
    assert sum(a.arm_counts) == 50
    assert a.n_treated is None and a.n_control is None

    fixed = emp.complete_randomization(37, n_treated=15, seed=11)
    assert fixed.method == "complete"
    assert fixed.n_treated == 15 and fixed.n_control == 22
    assert fixed.arm_counts == [22, 15]
    assert np.array_equal(fixed.assignment, emp.complete_randomization(37, n_treated=15, seed=11).assignment)
    assert not np.array_equal(fixed.assignment, emp.complete_randomization(37, n_treated=15, seed=12).assignment)

    multi = emp.complete_randomization(17, n_arms=3, prob=[0.2, 0.3, 0.5], seed=5)
    assert sum(multi.arm_counts) == 17
    assert all(count in (math.floor(17 * p), math.ceil(17 * p)) for count, p in zip(multi.arm_counts, [0.2, 0.3, 0.5]))

    with pytest.raises(ValueError):
        emp.complete_randomization(10, n_arms=3, n_treated=4)
    with pytest.raises(ValueError):
        emp.complete_randomization(10, n_treated=3, prob=0.3)
    with pytest.raises(ValueError):
        emp.simple_randomization(10, n_arms=3, prob=[0.2, 0.2, 0.2])
    with pytest.raises(ValueError):
        emp.complete_randomization(0)


def test_stratified_and_block_randomization_respect_allocation():
    strata = np.repeat([0, 1, 2], 11)
    res = emp.stratified_randomization(strata, n_treated=4, seed=9)
    for group in range(3):
        assert int(res.assignment[strata == group].sum()) == 4
    assert res.strata_labels == [0, 1, 2]
    assert res.n_treated == 12 and res.n_control == 21
    with pytest.raises(ValueError):
        emp.stratified_randomization(strata, n_treated=12, seed=9)
    with pytest.raises(ValueError):
        emp.stratified_randomization([0, 1, 2], n_treated=-1, seed=9)
    with pytest.raises(ValueError):
        emp.stratified_randomization([0, None, 1], seed=9)
    with pytest.raises(ValueError):
        emp.stratified_randomization([0, float("nan"), 1], seed=9)

    blocks = np.repeat(np.arange(8), 5)
    out = emp.block_randomization(blocks, n_treated=2, seed=13)
    assert out.block_labels == list(range(8))
    for block in range(8):
        assert int(out.assignment[blocks == block].sum()) == 2
    assert np.array_equal(out.assignment, emp.block_randomization(blocks, n_treated=2, seed=13).assignment)
    multi = emp.block_randomization(blocks, n_arms=3, prob=[0.25, 0.25, 0.5], seed=14)
    assert sum(multi.arm_counts) == blocks.size
    assert multi.block_labels == list(range(8))


def test_cluster_randomization_assigns_whole_clusters_and_nests_in_strata():
    cluster_ids = np.repeat([0, 1, 2, 3, 4, 5, 6, 7], [3, 4, 2, 5, 3, 4, 2, 3])
    res = emp.cluster_randomization(cluster_ids, n_clusters_treated=5, seed=17)
    assert res.method == "cluster"
    assert res.cluster_arm_counts == [3, 5]
    for cluster in range(8):
        values = res.assignment[cluster_ids == cluster]
        assert np.all(values == values[0])
    assert res.cluster_sizes == [3, 4, 2, 5, 3, 4, 2, 3]
    assert res.assignment.shape[0] == 26

    strata = np.repeat([0, 0, 0, 0, 1, 1, 1, 1], [3, 4, 2, 5, 3, 4, 2, 3])
    grouped = emp.cluster_randomization(
        cluster_ids, n_arms=2, prob=[0.5, 0.5], strata=strata, seed=21
    )
    assert grouped.method == "stratified_cluster"
    assert grouped.strata_labels == [0, 1]
    for cluster in range(8):
        values = grouped.assignment[cluster_ids == cluster]
        assert np.all(values == values[0])
    for group in range(2):
        cluster_rows = strata == group
        unique_clusters = np.unique(cluster_ids[cluster_rows])
        cluster_values = np.array([
            grouped.assignment[cluster_ids == c][0] for c in unique_clusters
        ])
        assert int(cluster_values.sum()) == len(unique_clusters) // 2

    bad_strata = np.zeros(26, dtype=int)
    bad_strata[1] = 1
    with pytest.raises(ValueError):
        emp.cluster_randomization(cluster_ids, prob=0.5, strata=bad_strata, seed=2)
    with pytest.raises(ValueError):
        emp.cluster_randomization(cluster_ids, n_clusters_treated=2,
                                  prob=0.5, seed=2)
    with pytest.raises(ValueError):
        emp.cluster_randomization([0, 0, 0], seed=2)


def test_randomization_balance_matches_manual_formulas():
    rng = np.random.default_rng(31)
    n = 60
    treat = np.array([1.0] * 25 + [0.0] * 35)
    rng.shuffle(treat)
    cov = rng.normal(size=(n, 3))
    res = emp.randomization_balance(treat, cov, columns=["a", "b", "c"])
    assert res.n_treat == 25 and res.n_control == 35
    treated = treat == 1.0
    for j, row in enumerate(res.table):
        xt = cov[treated, j]
        xc = cov[~treated, j]
        diff = xt.mean() - xc.mean()
        pooled = math.sqrt(0.5 * (xt.var(ddof=1) + xc.var(ddof=1)))
        assert row["mean_treat"] == pytest.approx(xt.mean())
        assert row["mean_control"] == pytest.approx(xc.mean())
        assert row["diff"] == pytest.approx(diff)
        assert row["norm_diff"] == pytest.approx(diff / pooled)
        v1 = xt.var(ddof=1) / len(xt)
        v0 = xc.var(ddof=1) / len(xc)
        se = math.sqrt(v1 + v0)
        df = (v1 + v0) ** 2 / (v1 ** 2 / (len(xt) - 1) + v0 ** 2 / (len(xc) - 1))
        assert row["t_stat"] == pytest.approx(diff / se)
        assert row["p_value"] == pytest.approx(2.0 * float(emp.t_sf(abs(diff / se), df)), rel=1e-12)
        assert res.normalized_diffs[row["variable"]] == pytest.approx(row["norm_diff"])
    x = np.column_stack([np.ones(n), cov])
    beta = np.linalg.lstsq(x, treat, rcond=None)[0]
    resid = treat - x @ beta
    rss = float(resid @ resid)
    tss = float(np.sum((treat - treat.mean()) ** 2))
    f_manual = ((tss - rss) / 3.0) / (rss / (n - 4.0))
    assert res.omnibus_f == pytest.approx(f_manual)
    assert res.omnibus_p == pytest.approx(float(emp.f_sf(f_manual, 3.0, n - 4.0)))

    pooled = emp.randomization_balance(treat, cov, equal_var=True)
    xt = cov[treated, 0]
    xc = cov[~treated, 0]
    sp2 = ((len(xt) - 1) * xt.var(ddof=1) + (len(xc) - 1) * xc.var(ddof=1)) / (len(xt) + len(xc) - 2)
    se = math.sqrt(sp2 * (1.0 / len(xt) + 1.0 / len(xc)))
    t_value = (xt.mean() - xc.mean()) / se
    assert pooled.table[0]["t_stat"] == pytest.approx(t_value)
    assert pooled.table[0]["p_value"] == pytest.approx(
        2.0 * float(emp.t_sf(abs(t_value), len(xt) + len(xc) - 2)), rel=1e-12
    )

    with pytest.raises(ValueError):
        emp.randomization_balance([1, 1, 1, 0], cov[:4, :1])
    with pytest.raises(ValueError):
        emp.randomization_balance([0, 1, 2, 1], cov[:4, :1])
    with pytest.raises(ValueError):
        emp.randomization_balance(treat, np.ones((n, 1)), columns=["const"])


def test_randomization_test_exact_manual_and_stratified_cluster_draws():
    y = np.array([0.4, 1.2, 0.8, 2.5, 3.0, 2.2, 1.7, 2.9, 3.4, 0.9])
    treat = np.array([0, 0, 0, 1, 1, 1, 1, 1, 0, 0], dtype=float)
    res = emp.randomization_test(y, treat, exact=True, alternative="greater")
    assert res.exact is True
    assert res.design == "complete"
    assert res.n_success == math.comb(10, 5) - 1
    assert res.n_fail == 0
    manual = []
    for combo in itertools.combinations(range(10), 5):
        candidate = np.zeros(10)
        candidate[list(combo)] = 1.0
        if np.array_equal(candidate, treat):
            continue
        manual.append(y[candidate == 1].mean() - y[candidate == 0].mean())
    manual = np.asarray(manual)
    observed = y[treat == 1].mean() - y[treat == 0].mean()
    assert res.observed == pytest.approx(observed)
    assert np.allclose(np.sort(res.permutation_distribution), np.sort(manual))
    assert res.pvalue == pytest.approx((1.0 + np.sum(manual >= observed)) / (len(manual) + 1.0))
    assert res.pvalue_two_sided == pytest.approx(
        (1.0 + np.sum(np.abs(manual) >= abs(observed))) / (len(manual) + 1.0)
    )
    with pytest.raises(ValueError):
        emp.randomization_test(y, treat, exact=True, strata=np.repeat([0, 1], 5))

    rng = np.random.default_rng(44)
    n = 48
    strata = np.repeat([0, 1, 2], 16)
    assignment = emp.stratified_randomization(strata, n_treated=8, seed=44).assignment
    outcome = 1.0 + 1.2 * assignment + rng.normal(scale=0.4, size=n)
    out = emp.randomization_test(
        outcome, assignment, strata=strata, n_rep=60, seed=9
    )
    assert out.design == "stratified"
    assert out.n_success == 60 and out.n_fail == 0
    assert 0.0 < out.pvalue <= 1.0
    assert np.array_equal(
        out.permutation_distribution,
        emp.randomization_test(outcome, assignment, strata=strata, n_rep=60, seed=9).permutation_distribution,
    )
    with pytest.raises(ValueError):
        emp.randomization_test([1, 2, 3], [0, 1, 2])

    clusters = np.repeat([0, 1, 2, 3, 4, 5], 4)
    cluster_assign = emp.cluster_randomization(clusters, n_clusters_treated=3, seed=3).assignment
    cluster_y = 2.0 + 0.7 * cluster_assign + rng.normal(scale=0.3, size=24)
    clustered = emp.randomization_test(
        cluster_y, cluster_assign, clusters=clusters, n_rep=40, seed=6
    )
    assert clustered.design == "cluster"
    assert clustered.n_success == 40
    bad = cluster_assign.copy()
    bad[0] = 1.0 - bad[0]
    with pytest.raises(ValueError):
        emp.randomization_test(cluster_y, bad, clusters=clusters, n_rep=10, seed=6)

    clustered_strata = np.repeat([0, 0, 0, 1, 1, 1], 4)
    stratified_cluster = emp.randomization_test(
        cluster_y, cluster_assign, clusters=clusters,
        strata=clustered_strata, n_rep=20, seed=5,
    )
    assert stratified_cluster.design == "stratified_cluster"
    assert stratified_cluster.n_success == 20
    custom = emp.randomization_test(
        np.arange(12, dtype=float), np.array([0] * 6 + [1] * 6),
        n_rep=10, seed=2, statistic=lambda yy, tt: yy[tt == 1].mean() - yy[tt == 0].mean(),
    )
    assert custom.n_success == 10
    with pytest.raises(ValueError):
        emp.randomization_test([1, 2, 3, 4], [0, 1, 0, 1], statistic="median")


def test_experiment_effect_matches_welch_formulas():
    rng = np.random.default_rng(8)
    treat = np.array([1.0] * 18 + [0.0] * 22)
    rng.shuffle(treat)
    y = 1.0 + 0.9 * treat + rng.normal(scale=0.7, size=40)
    res = emp.experiment_effect(y, treat, alpha=0.1)
    yt = y[treat == 1.0]
    yc = y[treat == 0.0]
    est = yt.mean() - yc.mean()
    vt = yt.var(ddof=1) / yt.size
    vc = yc.var(ddof=1) / yc.size
    se = math.sqrt(vt + vc)
    df = (vt + vc) ** 2 / (vt ** 2 / (yt.size - 1) + vc ** 2 / (yc.size - 1))
    t_stat = est / se
    critical = float(emp.t_ppf(0.95, df))
    assert res.estimate == pytest.approx(est)
    assert res.std_error == pytest.approx(se)
    assert res.df == pytest.approx(df)
    assert res.t_stat == pytest.approx(t_stat)
    assert res.pvalue == pytest.approx(2.0 * float(emp.t_sf(abs(t_stat), df)), rel=1e-12)
    assert res.ci_lower == pytest.approx(est - critical * se)
    assert res.ci_upper == pytest.approx(est + critical * se)
    assert res.n_treated == 18 and res.n_control == 22

    with pytest.raises(ValueError):
        emp.experiment_effect([1.0, 1.0, 3.0, 3.0], [1.0, 1.0, 0.0, 0.0])
    with pytest.raises(ValueError):
        emp.experiment_effect([1.0, 1.0, 2.0, 3.0], [1.0, 0.0, 0.0, 0.0])
    with pytest.raises(ValueError):
        emp.experiment_effect(y, treat, alpha=1.0)


def test_experiment_capability_registered():
    cap = emp.get_capability("experiment")
    assert cap["module"] == "tbci.empirical.experiment"
    for name in (
        "simple_randomization", "complete_randomization",
        "stratified_randomization", "block_randomization",
        "cluster_randomization", "randomization_balance",
        "randomization_test", "experiment_effect",
    ):
        assert name in cap["entry_points"]
        assert hasattr(emp, name)