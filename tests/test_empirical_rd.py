import numpy as np
import pytest

from tbci.empirical.rd import BandwidthResult, RDResult, rdbwselect, rdrobust


def _rd_data(seed=7, n=420):
    rng = np.random.default_rng(seed)
    x = rng.uniform(-2.0, 2.0, n)
    z1 = rng.normal(size=n)
    z2 = rng.uniform(size=n)
    y = 2.0 * (x >= 0.0) + 0.7 * x + 0.25 * x ** 2 + 0.4 * z1 + rng.normal(0.0, 0.5, n)
    treat = ((x >= 0.0) * 0.7 + 0.3 * rng.uniform(size=n) > 0.25).astype(float)
    cluster = np.repeat(np.arange((n + 11) // 12), 12)[:n]
    weights = rng.uniform(0.5, 2.0, n)
    return dict(y=y, x=x, z1=z1, z2=z2, treat=treat, cluster=cluster, weights=weights)


def _wls_side(xc, y, h, order, x0=0.0):
    mask = np.abs(xc) <= h
    x = xc[mask]
    design = np.vander(x, order + 1, increasing=True)
    w = np.maximum(1.0 - np.abs(x) / h, 0.0) / h
    active = w > 0
    design = design[active]
    w = w[active]
    yy = y[mask][active]
    gram = (design * w[:, None]).T @ design
    ginv = np.linalg.inv(gram)
    coef = ginv @ ((design * w[:, None]).T @ yy)
    resid = yy - design @ coef
    if order == 0:
        value = coef[0]
        score = ginv[0] @ design.T * w
    else:
        value = coef[0]
        score = (design @ ginv[0]) * w
    return value, score, resid, design.shape[0], design.shape[1]


def test_manual_bandwidth_matches_direct_local_linear_wls():
    data = _rd_data()
    y = data["y"]
    x = data["x"]
    cutoff = 0.25
    h = 0.55
    xc = x - cutoff
    left = xc < 0
    value_l, score_l, resid_l, n_l, k_l = _wls_side(xc[left], y[left], h, 1)
    value_r, score_r, resid_r, n_r, k_r = _wls_side(xc[~left], y[~left], h, 1)
    tau = value_r - value_l
    # HC1 sandwich for each side, intercept row.
    cov = 0.0
    for score, resid, n_side, k_side in (
        (score_l, resid_l, n_l, k_l),
        (score_r, resid_r, n_r, k_r),
    ):
        scaled = score * np.sqrt((n_side / (n_side - k_side))) * resid
        cov += float(scaled @ scaled)
    se = np.sqrt(cov)

    res = rdrobust(y, x, cutoff=cutoff, p=1, q=2, deriv=0, h=h, b=h, vce="hc1")
    assert isinstance(res, RDResult)
    assert res.conventional_estimate == pytest.approx(tau, rel=1e-10, abs=1e-12)
    assert res.conventional_se == pytest.approx(se, rel=1e-10, abs=1e-12)
    assert res.bwselect == "manual"
    assert res.n_effective_left == n_l
    assert res.n_effective_right == n_r


def test_default_cct_bandwidth_matches_selector_and_conventional():
    data = _rd_data(seed=11)
    y, x = data["y"], data["x"]
    sel = rdbwselect(y, x)
    assert isinstance(sel, BandwidthResult)
    assert sel.bwselect == "mserd"
    res = rdrobust(y, x)
    assert res.h_left == pytest.approx(sel.h_left, rel=1e-12)
    assert res.h_right == pytest.approx(sel.h_right, rel=1e-12)
    assert res.b_left == pytest.approx(sel.b_left, rel=1e-12)
    assert res.b_right == pytest.approx(sel.b_right, rel=1e-12)
    manual = rdrobust(
        y, x, h=(sel.h_left, sel.h_right), b=(sel.b_left, sel.b_right),
        warn_weak_first_stage=False,
    )
    assert res.h_left == pytest.approx(manual.h_left, rel=1e-12)
    assert res.b_left == pytest.approx(manual.b_left, rel=1e-12)
    assert res.estimate == pytest.approx(manual.estimate, rel=1e-8, abs=1e-10)
    assert res.se == pytest.approx(manual.se, rel=1e-8, abs=1e-10)
    assert res.conventional_estimate == pytest.approx(
        manual.conventional_estimate, rel=1e-8, abs=1e-10
    )


def test_cutoff_and_donut_and_manual_b_convention():
    data = _rd_data(seed=3)
    y, x = data["y"], data["x"]
    cutoff = 0.4
    res = rdrobust(y, x, cutoff=cutoff, h=0.6)
    assert res.bwselect == "manual"
    assert res.h_left == pytest.approx(0.6)
    assert res.b_left == pytest.approx(0.6)
    assert res.cutoff == pytest.approx(cutoff)
    donut = rdrobust(y, x, cutoff=cutoff, h=0.6, donut=0.15)
    expected = int(np.sum(np.isfinite(y) & np.isfinite(x) & (np.abs(x - cutoff) > 0.15)))
    assert donut.n_obs == expected
    assert donut.n_obs < res.n_obs


def test_fuzzy_conventional_ratio_and_weak_stage_warning():
    data = _rd_data(seed=19)
    y, x, d = data["y"], data["x"], data["treat"]
    itt = rdrobust(y, x, h=0.6, p=1, q=2)
    fs = rdrobust(d, x, h=0.6, p=1, q=2)
    fuzzy = rdrobust(y, x, fuzzy=d, h=0.6, p=1, q=2)
    assert fuzzy.conventional_estimate == pytest.approx(
        itt.conventional_estimate / fs.conventional_estimate, rel=1e-10, abs=1e-12
    )
    assert fuzzy.first_stage_F == pytest.approx(
        (fs.conventional_estimate / fs.conventional_se) ** 2, rel=1e-8, abs=1e-8
    )
    assert fuzzy.fuzzy is True


def test_robust_and_cluster_and_covariate_arguments_run():
    data = _rd_data(seed=23)
    y, x = data["y"], data["x"]
    z = np.column_stack([data["z1"], data["z2"]])
    res = rdrobust(
        y, x, covariates=z, covariate_names=["z1", "z2"],
        cluster=data["cluster"], vce="cr1", weights=data["weights"],
        h=0.7, b=0.9,
    )
    assert res.covariates == ["z1", "z2"]
    assert res.cluster and res.weighted
    assert res.vce == "cr1"
    assert np.isfinite(res.estimate) and res.se > 0
    assert res.ci[0] < res.estimate < res.ci[1]
    info = res.model_info
    assert info["robust"]["estimate"] == res.estimate
    assert info["conventional"]["se"] == res.conventional_se
    assert len(res.detail["estimate"]) == 2


def test_rd_validation_errors():
    data = _rd_data(seed=29)
    y, x = data["y"], data["x"]
    with pytest.raises(ValueError):
        rdrobust(y, x, deriv=2, p=1)
    with pytest.raises(ValueError):
        rdrobust(y, x, p=2, q=1)
    with pytest.raises(ValueError):
        rdrobust(y, x, h=0.5, b=0.5, rho=0.5)
    with pytest.raises(ValueError):
        rdrobust(y, x, h=-0.5)
    with pytest.raises(ValueError):
        rdrobust(y, x, vce="not-a-vce")
    with pytest.raises(ValueError):
        rdrobust(y, x, alpha=1.5)
    with pytest.raises(ValueError):
        rdrobust(y, x, scalepar=0.0)
    with pytest.raises(ValueError):
        rdrobust(y[:-1], x)


_RD_REFERENCE = [
    ({}, 1.974288322717805, 0.33139128343273955, 0.52513098226383614),
    ({"c": 0.3}, -0.5638546777973108, 0.36631127328502278, 0.43869017694592877),
    ({"covs": ["z1", "z2"]}, 1.9916443563955477, 0.25065365464757294, 0.53417810551781808),
    ({"cluster": "cluster"}, 1.9773317738580316, 0.35704917763103622, 0.55340397097188643),
    ({"weights": "weights"}, 2.2445897170777775, 0.39382439341095599, 0.50844654473408901),
    ({"fuzzy": "treat"}, 1.9789111017319632, 0.34831789542474734, 0.52513098226383614),
    ({"h": 0.5, "b": 0.8}, 1.9743667008830301, 0.33529137287267136, 0.5),
    ({"h": 0.5, "rho": 0.7}, 1.9675989620113445, 0.35447133319867846, 0.5),
    ({"p": 2, "deriv": 1}, -5.445331013423024, 3.0344822953092065, 0.76168527815858622),
    ({"vce": "hc1"}, 1.9720715308827024, 0.35153989111011563, 0.53480718940246641),
    ({"bwselect": "msetwo"}, 1.8126346710475687, 0.29891970101473714, 0.37864464565125527),
    ({"donut": 0.1}, 2.0611152405997859, 0.4678193845846505, 0.69974804908405153),
    ({"kernel": "uniform"}, 2.0037633771652823, 0.27072102917662094, 0.5519847188878535),
    ({"bwselect": "cerrd"}, 1.9571552701136627, 0.3601438917873086, 0.38487450364040432),
]


def test_rd_matches_statspai_reference():
    # Reference values come from StatsPAI 1.43.1. Older StatsPAI builds lack
    # rdrobust, so every Python version falls back to the same frozen values.
    pandas = pytest.importorskip("pandas")
    statspai = pytest.importorskip("statspai")
    data = _rd_data(seed=123, n=500)
    df = pandas.DataFrame(
        dict(
            y=data["y"], x=data["x"], z1=data["z1"], z2=data["z2"],
            treat=data["treat"], cluster=data["cluster"], weights=data["weights"],
        )
    )
    has_rdrobust = hasattr(statspai, "rdrobust")
    for kw, ref_estimate, ref_se, ref_h_left in _RD_REFERENCE:
        ours_kw = {}
        if "c" in kw:
            ours_kw["cutoff"] = kw["c"]
        if "covs" in kw:
            ours_kw["covariates"] = df[kw["covs"]].to_numpy()
        if "cluster" in kw:
            ours_kw["cluster"] = df[kw["cluster"]].to_numpy()
        if "weights" in kw:
            ours_kw["weights"] = df[kw["weights"]].to_numpy()
        if "fuzzy" in kw:
            ours_kw["fuzzy"] = df[kw["fuzzy"]].to_numpy()
        for key in ("h", "b", "rho", "p", "deriv", "bwselect", "vce", "kernel", "donut"):
            if key in kw:
                ours_kw[key] = kw[key]
        if has_rdrobust:
            try:
                ref = statspai.rdrobust(
                    df, y="y", x="x", manipulation_test=False,
                    warn_mass_points=False, warn_weak_first_stage=False, **kw,
                )
            except TypeError:
                has_rdrobust = False
            else:
                ref_estimate = float(ref.estimate)
                ref_se = float(ref.se)
                ref_h = ref.model_info["bandwidth_h"]
                ref_h_left = float(ref_h[0] if isinstance(ref_h, (tuple, list)) else ref_h)
        ours = rdrobust(data["y"], data["x"], warn_weak_first_stage=False, **ours_kw)
        assert ours.estimate == pytest.approx(ref_estimate, rel=1e-8, abs=1e-10)
        assert ours.se == pytest.approx(ref_se, rel=1e-8, abs=1e-10)
        assert ours.h_left == pytest.approx(ref_h_left, rel=1e-8, abs=1e-10)