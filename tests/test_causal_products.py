"""Contracts of the five-role causal layer (tbci.causal)."""

from __future__ import annotations

import numpy as np
import pytest

import tbci
import tbci.causal as causal
from tbci.causal import (
    TopicMeasurement,
    blind_topics,
    content_divergence,
    content_trajectory,
    cross_fit_folds,
    extract,
    require_draws,
    sentiment_profile,
    time_trajectory,
    topic_exposure,
    topic_mediator,
    topic_outcome,
    uncertainty_level,
    wording_contrast,
)

A = ["alpha", "beta", "gamma", "delta"]
B = ["epsilon", "zeta", "eta", "theta"]


def _docs(n=24, seed=0):
    rng = np.random.default_rng(seed)
    out = []
    for i in range(n):
        pool = A if i % 2 == 0 else B
        out.append([pool[int(rng.integers(len(pool)))] for _ in range(8)])
    return out


def _theta(d=12, k=2):
    arr = np.zeros((d, k), dtype=np.float64)
    for i in range(d):
        arr[i, i % k] = 0.8
        arr[i, (i + 1) % k] = 0.2
    return arr


def _stub(name, d=12, k=2):
    cls = type(name, (), {"doc_topic": _theta(d, k), "topic_names": ["t0", "t1"]})
    return cls()


@pytest.fixture(scope="module")
def docs():
    return _docs()


@pytest.fixture(scope="module")
def models(docs):
    n = len(docs)
    prev = np.array([[0.0] if i % 2 == 0 else [1.0] for i in range(n)])
    group = np.column_stack([np.ones(n), np.array([float(i % 2) for i in range(n)])])

    stm = tbci.STM(num_topics=2, seed=1)
    stm.fit(docs, prevalence=group, iters=8)

    lda = tbci.LDA(num_topics=2, seed=1)
    lda.fit(docs, iters=20)

    dmr = tbci.DMR(num_topics=2, seed=1, optimize_interval=50, burn_in=5)
    dmr.fit(docs, group, feature_names=["intercept", "grp"], iters=12,
            num_samples=2, sample_interval=10)

    keyatm = tbci.KeyATM({"anchor": ["alpha", "beta"], "other": ["epsilon", "zeta"]},
                         num_topics=2, seed=1)
    keyatm.fit(docs, iters=15)

    slda = tbci.SupervisedLDA(num_topics=2, seed=1)
    slda.fit(docs, prev[:, 0], iters=8, var_iters=8)

    sent_seed = [float(i % 2) for i in range(n)]
    sts = tbci.STS(num_topics=2, seed=1)
    sts.fit(docs, sentiment_seed=sent_seed, prevalence=prev, iters=8,
            keep_eta_cov=True)

    return {"stm": stm, "lda": lda, "dmr": dmr, "keyatm": keyatm,
            "slda": slda, "sts": sts}


def test_extract_stm_is_logistic_normal_posterior(docs, models):
    meas = extract(models["stm"], nsims=5, seed=0)
    assert isinstance(meas, TopicMeasurement)
    assert meas.family == "logistic_normal"
    assert meas.uncertainty == "posterior"
    assert meas.theta_draws.shape == (5, len(docs), 2)
    assert meas.theta.shape == (len(docs), 2)
    np.testing.assert_allclose(meas.theta.sum(axis=1), 1.0, atol=1e-10)
    assert len(meas.topic_names) == 2
    assert uncertainty_level(models["stm"]) == "posterior"


@pytest.mark.parametrize("key", ["lda", "dmr", "keyatm", "slda"])
def test_extract_dirichlet_models(docs, models, key):
    meas = extract(models[key], corpus=docs, nsims=5, seed=0)
    assert meas.family == "dirichlet"
    assert meas.uncertainty == "posterior"
    assert meas.theta_draws.shape == (5, len(docs), 2)
    np.testing.assert_allclose(meas.theta_draws.sum(axis=2), 1.0, atol=1e-8)
    assert uncertainty_level(models[key]) == "posterior"


@pytest.mark.parametrize("name", ["DTM", "DETM", "TopicsOverTime", "Scholar"])
def test_extract_no_posterior_models_and_external_draws(name):
    stub = _stub(name)
    meas = extract(stub, nsims=5, seed=0)
    assert meas.family == "none"
    assert meas.uncertainty == "none"
    assert meas.theta_draws is None
    assert meas.notes
    assert uncertainty_level(stub) == "none"
    with pytest.raises(ValueError, match="external_draws"):
        require_draws(meas, purpose="test exposure")

    d, k = stub.doc_topic.shape
    ext = np.full((4, d, k), 1.0 / k)
    mee = extract(stub, nsims=4, seed=0, external_draws=ext)
    assert mee.uncertainty == "external_bootstrap"
    assert mee.theta_draws.shape == (4, d, k)
    np.testing.assert_allclose(mee.theta_draws, ext)

    with pytest.raises(ValueError):
        extract(stub, nsims=4, seed=0, external_draws=np.full((4, d, k + 1), 0.5))
    bad_sum = np.full((4, d, k), 0.25)
    with pytest.raises(ValueError):
        extract(stub, nsims=4, seed=0, external_draws=bad_sum)
    negative = ext.copy()
    negative[0, 0, 0] = -0.1
    with pytest.raises(ValueError):
        extract(stub, nsims=4, seed=0, external_draws=negative)


def test_topic_outcome_omits_interval_columns_without_posterior():
    stub = _stub("TopicsOverTime", d=12)
    plain = topic_outcome(stub, nsims=5, seed=0).to_frame()
    assert "ci_low" not in plain.columns
    assert "ci_high" not in plain.columns
    assert set(["topic", "mean"]).issubset(plain.columns)

    d = stub.doc_topic.shape[0]
    X = np.column_stack([np.ones(d), np.array([float(i % 2) for i in range(d)])])
    result = topic_outcome(stub, X=X, feature_names=["intercept", "grp"],
                           nsims=5, seed=0)
    assert result.effects is not None
    frame = result.to_frame()
    assert "ci_low" not in frame.columns
    assert "ci_high" not in frame.columns
    assert "coef" in frame.columns


def test_topic_exposure_requires_draws_and_accepts_external_draws():
    stub = _stub("DTM", d=12)
    with pytest.raises(ValueError, match="multiple imputation|external_draws"):
        topic_exposure(stub, nsims=5, seed=0)

    d, k = stub.doc_topic.shape
    ext = np.full((3, d, k), 0.5)
    outcome = np.arange(d, dtype=np.float64)
    covariates = {"age": np.linspace(0.0, 1.0, d),
                  "grp": ["a", "b"] * (d // 2)}
    result = topic_exposure(stub, outcome=outcome, covariates=covariates,
                            external_draws=ext, nsims=3, seed=0)
    assert result.measurement.uncertainty == "external_bootstrap"
    assert result.measurement.theta_draws.shape == (3, d, k)
    assert result.outcome is outcome
    assert result.design.shape[0] == d
    assert result.design_names[0] == "intercept"
    assert np.all(result.design[:, 0] == 1.0)


def test_blind_topics_rejects_stm_and_accepts_lda(docs, models):
    with pytest.raises(ValueError, match="treatment-blind"):
        blind_topics(_stub("STM"), nsims=5)
    meas = blind_topics(models["lda"], corpus=docs, nsims=5, seed=0)
    assert isinstance(meas, TopicMeasurement)
    assert meas.theta_draws.shape == (5, len(docs), 2)


def test_cross_fit_folds_cover_all_folds():
    folds = cross_fit_folds(23, k=5, seed=0)
    assert folds.shape == (23,)
    assert set(np.unique(folds).tolist()) == {0, 1, 2, 3, 4}
    counts = np.bincount(folds, minlength=5)
    assert counts.min() >= 1
    with pytest.raises(ValueError):
        cross_fit_folds(3, k=5, seed=0)


def test_adjusted_design_has_intercept_first():
    X, names = causal.adjusted_design({"x": [1.0, 2.0, 3.0],
                                      "g": ["a", "b", "a"]})
    assert X.shape[0] == 3
    assert names[0] == "intercept"
    assert np.all(X[:, 0] == 1.0)
    assert len(names) == X.shape[1]


def test_sentiment_profile_accepts_sts_rejects_lda(models):
    frame = sentiment_profile(models["sts"], nsims=5, seed=0).to_frame()
    for col in ("topic", "sentiment_mean", "ci_low", "ci_high"):
        assert col in frame.columns
    assert len(frame) == 2
    with pytest.raises(ValueError, match="STS"):
        sentiment_profile(models["lda"], nsims=5, seed=0)


def test_wording_contrast_only_accepts_sage(models):
    class SAGE:
        vocabulary = ["alpha", "beta", "gamma", "delta"]
        groups = ["g0", "g1"]
        topic_word = np.array([
            [[0.6, 0.2, 0.1, 0.1], [0.1, 0.2, 0.3, 0.4]],
            [[0.1, 0.1, 0.6, 0.2], [0.4, 0.3, 0.2, 0.1]],
        ])

    frame = wording_contrast(SAGE(), topic=0, n=3).to_frame()
    assert list(frame.columns) == ["topic", "word", "group", "weight"]
    assert len(frame) == 3 * 2
    with pytest.raises(ValueError, match="SAGE"):
        wording_contrast(_stub("LDA"), topic=0, n=3)


def test_time_trajectory_accepts_topics_over_time_and_rejects_lda(models):
    d = 12
    class TopicsOverTime:
        doc_topic = _theta(d)
        topic_names = ["t0", "t1"]

    times = np.array([0, 1] * (d // 2))
    frame = time_trajectory(TopicsOverTime(), times).to_frame()
    assert list(frame.columns) == ["time", "topic", "prevalence"]
    assert len(frame) == 2 * 2
    with pytest.raises(ValueError, match="time structure"):
        time_trajectory(models["lda"], times)


def test_topic_mediator_marks_blind_model_without_content_covariate(docs, models):
    result = topic_mediator(models["lda"], corpus=docs, nsims=5, seed=0)
    assert result.content_words is None
    assert result.word_contrast is None
    assert "no content covariate" in result.note


def test_content_helpers_are_forwarded_not_copied():
    assert content_trajectory is tbci.shared.content.content_trajectory
    assert content_divergence is tbci.shared.content.content_divergence