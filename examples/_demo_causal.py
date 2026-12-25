"""Shared causal-layer and empirical-estimator checks for the examples."""

from __future__ import annotations

import math
import time
import traceback
from collections import Counter

import numpy as np

import tbci
import tbci.empirical as emp
from tbci import causal

from _demo_data import int_column, numeric


_LAST_EFFECT_X = None


def _result_summary(result):
    if result is None:
        return {}
    if isinstance(result, dict):
        summary = {}
        for key in ("estimate", "coef", "att", "se", "pvalue", "n_obs", "nobs"):
            if key in result:
                value = result[key]
                try:
                    summary[key] = float(np.asarray(value).reshape(-1)[0])
                except Exception:
                    pass
        if summary:
            return summary
        return {"keys": sorted(str(key) for key in result.keys())[:10]}
    summary = {}
    for key in ("estimate", "coef", "att", "se", "pvalue", "n_obs", "nobs"):
        if hasattr(result, key):
            try:
                summary[key] = float(np.asarray(getattr(result, key)).reshape(-1)[0])
            except Exception:
                pass
    if hasattr(result, "edges"):
        summary["edges"] = len(result.edges)
    if hasattr(result, "effect"):
        try:
            summary["effect_mean"] = float(np.mean(result.effect(_LAST_EFFECT_X)))
        except Exception:
            pass
    if not summary:
        summary["type"] = type(result).__name__
    return summary


def run_causal_layer(data, fitted, language):
    checks = []

    def record(name, fn):
        started = time.time()
        try:
            result = fn()
            checks.append({
                "name": name,
                "status": "pass",
                "seconds": round(time.time() - started, 3),
                "result": _result_summary(result),
            })
            return result
        except Exception as exc:
            checks.append({
                "name": name,
                "status": "fail",
                "seconds": round(time.time() - started, 3),
                "error": "%s: %s" % (type(exc).__name__, exc),
                "traceback": traceback.format_exc(limit=4),
            })
            return None

    lda = fitted.get("LDA")
    if lda is not None:
        record("causal.topic_exposure", lambda: causal.topic_exposure(
            lda, corpus=data.docs, outcome=data.y, covariates=data.prev,
        ))
        record("causal.topic_outcome", lambda: causal.topic_outcome(
            lda, corpus=data.docs, X=data.prev, feature_names=["x1", "x2", "treatment"], nsims=4,
        ))
        record("causal.topic_mediator", lambda: causal.topic_mediator(
            lda, corpus=data.docs, anchor_words=sorted(set(data.docs[0]))[:3],
        ))
        record("causal.blind_topics", lambda: causal.blind_topics(
            lda, corpus=data.docs, nsims=4,
        ))
    sts = fitted.get("STS")
    if sts is not None:
        record("causal.sentiment_profile", lambda: causal.sentiment_profile(
            sts, corpus=data.docs, nsims=4,
        ))
    sage = fitted.get("SAGE")
    if sage is not None:
        record("causal.wording_contrast", lambda: causal.wording_contrast(
            sage, topic=0, n=3,
        ))
    if lda is not None:
        record("causal.stratified_effects", lambda: causal.stratified_effects(
            lda, data.groups, nsims=4,
        ))
        record("causal.cross_fit_folds", lambda: causal.cross_fit_folds(data.n, k=4, seed=0))
    tot = fitted.get("TopicsOverTime")
    if tot is not None:
        record("causal.time_trajectory", lambda: causal.time_trajectory(
            tot, data.timestamps,
        ))
    return checks


def run_empirical_suite(rows, language):
    checks = []
    n = len(rows)
    unit = int_column(rows, "unit_id")
    period = int_column(rows, "time")
    x1 = numeric(rows, "x1")
    x2 = numeric(rows, "x2")
    x3 = numeric(rows, "x3")
    score = numeric(rows, "text_score")
    x = np.column_stack([x1, x2, x3, score])
    y = numeric(rows, "y_continuous")
    y_binary = numeric(rows, "y_binary")
    y_panel = numeric(rows, "y_panel")
    y_rd = numeric(rows, "y_rd")
    y_scm = numeric(rows, "y_scm")
    treatment = numeric(rows, "treatment")
    instrument = numeric(rows, "instrument")
    did_treat = numeric(rows, "did_treat")
    cohort = int_column(rows, "first_treat")
    event_time = numeric(rows, "event_time")
    running = numeric(rows, "running")
    weights = numeric(rows, "weight")
    columns = ["x1", "x2", "x3", "text_score"]
    global _LAST_EFFECT_X

    def record(name, fn):
        started = time.time()
        try:
            result = fn()
            if isinstance(result, emp.UnsupportedOperation):
                raise AssertionError("unexpected refusal: %s" % result.reason)
            checks.append({
                "name": name,
                "status": "pass",
                "seconds": round(time.time() - started, 3),
                "result": _result_summary(result),
            })
            return result
        except Exception as exc:
            checks.append({
                "name": name,
                "status": "fail",
                "seconds": round(time.time() - started, 3),
                "error": "%s: %s" % (type(exc).__name__, exc),
                "traceback": traceback.format_exc(limit=4),
            })
            return None

    record("OLS", lambda: emp.OLS(y, x, add_constant=True, columns=columns).fit(cov_type="robust"))
    record("WLS", lambda: emp.WLS(
        y, x, weights=weights, add_constant=True, columns=columns,
    ).fit(cov_type="clustered", groups=unit))
    record("IV2SLS", lambda: emp.IV2SLS(
        y,
        exog=np.column_stack([np.ones(n), x[:, :3]]),
        endog=treatment.reshape(-1, 1),
        instruments=instrument.reshape(-1, 1),
        columns=["x1", "x2", "x3"],
    ).fit(cov_type="robust"))
    record("PanelOLS", lambda: emp.PanelOLS(
        y_panel, x[:, :2], unit, period, entity_effects=True, time_effects=True,
        columns=["x1", "x2"],
    ).fit(cov_type="clustered", cluster_entity=True))
    record("twfe_did", lambda: emp.twfe_did(
        y_panel, did_treat, unit, period, covariates=x[:, :2],
        covariate_names=["x1", "x2"],
    ))
    es = record("event_study", lambda: emp.event_study(
        y_panel, unit, period, event_time, window=(-3, 3),
    ))
    if es is not None:
        record("pretrend_test", lambda: emp.pretrend_test(es))
    record("callaway_santanna", lambda: emp.callaway_santanna(
        y_panel, unit, period, cohort, control_group="nevertreated",
    ))
    record("callaway_santanna_notyet", lambda: emp.callaway_santanna(
        y_panel, unit, period, cohort, control_group="notyettreated",
    ))
    record("sun_abraham", lambda: emp.sun_abraham(y_panel, unit, period, cohort))
    record("goodman_bacon", lambda: emp.goodman_bacon(y_panel, unit, period, did_treat))
    record("synthetic_control", lambda: emp.synthetic_control(
        y_scm, unit, period, treated_unit=0, treatment_time=3,
        placebo=True, random_state=42, max_iter=80,
    ))
    record("rdbwselect", lambda: emp.rdbwselect(y_rd, running, cutoff=0.0))
    record("rdrobust", lambda: emp.rdrobust(y_rd, running, cutoff=0.0))
    ps = record("propensity_score", lambda: emp.propensity_score(x, treatment, columns=columns))
    if ps is not None:
        score_ps = ps.scores
        record("ps_weights", lambda: emp.ps_weights(score_ps, treatment))
        record("ipw", lambda: emp.ipw(y, treatment, score_ps))
        record("nearest_neighbor_match", lambda: emp.nearest_neighbor_match(
            y, treatment, score_ps, covariates=x, columns=columns,
        ))
        record("overlap_diagnostics", lambda: emp.overlap_diagnostics(score_ps, treatment))
    record("aipw", lambda: emp.aipw(
        y, treatment, x, outcome_covariates=x, ps_covariates=x,
        cross_fit=True, n_folds=4, seed=42,
    ))
    record("balance_table", lambda: emp.balance_table(x, treatment, columns=columns))
    record("design_diagnostics", lambda: emp.design_diagnostics(x, columns=columns))
    record("vif", lambda: emp.vif(x, columns=columns))
    record("condition_number", lambda: emp.condition_number(x, columns=columns))
    record("DoubleMLPLR", lambda: emp.DoubleMLPLR(
        y, treatment, x, n_folds=4, random_state=7,
    ).fit())
    record("DoubleMLIRM", lambda: emp.DoubleMLIRM(
        y_binary, treatment, x, ml_g="logistic", ml_m="logistic",
        n_folds=4, random_state=7,
    ).fit())
    record("DoubleMLPLIV", lambda: emp.DoubleMLPLIV(
        y, treatment, x, instrument.reshape(-1, 1),
        ml_l="linear", ml_m="linear", ml_r="linear", n_folds=4, random_state=7,
    ).fit())
    record("DoubleMLIIVM", lambda: emp.DoubleMLIIVM(
        y_binary, treatment, x, instrument,
        ml_g="logistic", ml_m="logistic", ml_r="logistic",
        n_folds=4, random_state=7,
    ).fit())

    _LAST_EFFECT_X = x

    def _record_learner(name, model):
        fitted_model = model.fit(y, treatment, x)
        effect = np.asarray(fitted_model.effect(x), dtype=np.float64)
        return fitted_model

    record("TLearner", lambda: _record_learner("TLearner", emp.TLearner(models="linear")))
    record("SLearner", lambda: _record_learner("SLearner", emp.SLearner(overall_model="linear")))
    record("XLearner", lambda: _record_learner(
        "XLearner", emp.XLearner(models="linear", cate_models="linear", propensity_model="logistic"),
    ))
    record("DRLearner", lambda: _record_learner(
        "DRLearner",
        emp.DRLearner(
            model_propensity="logistic", model_regression="linear",
            model_final="linear", n_folds=3, random_state=7,
        ),
    ))
    record("CausalForest", lambda: _record_learner(
        "CausalForest",
        emp.CausalForest(n_estimators=20, min_samples_leaf=8, random_state=7),
    ))
    record("LinearMomentForest", lambda: _record_learner(
        "LinearMomentForest",
        emp.LinearMomentForest(n_estimators=20, min_samples_leaf=12, random_state=7),
    ))
    record("pc_algorithm", lambda: emp.pc_algorithm(
        np.column_stack([x1, x2, x3, score, y, treatment]),
        variables=["x1", "x2", "x3", "text_score", "y", "treatment"],
    ))

    def external_mean_diff(y_value, treat_value):
        y_value = np.asarray(y_value, dtype=np.float64)
        treat_value = np.asarray(treat_value, dtype=np.float64)
        treated = y_value[treat_value == 1.0]
        control = y_value[treat_value == 0.0]
        estimate = float(treated.mean() - control.mean())
        se = float(
            math.sqrt(treated.var(ddof=1) / treated.size + control.var(ddof=1) / control.size)
        )
        return {
            "estimate": estimate,
            "se": se,
            "pvalue": 0.0 if se == 0 else 2.0 * (1.0 - 0.5 * (1.0 + math.erf(abs(estimate / se) / math.sqrt(2.0)))),
            "ci": (estimate - 1.96 * se, estimate + 1.96 * se),
            "method": "external_mean_diff",
            "estimand": "ATE",
            "nobs": int(y_value.size),
        }

    record("external_callable_estimator", lambda: _run_external_estimator(
        external_mean_diff, y, treatment,
    ))
    return checks


def _run_external_estimator(fn, y, treatment):
    name = "demo_mean_difference"
    if name in emp.list_causal_estimators():
        emp.unregister_causal_estimator(name)
    emp.register_causal_estimator(
        name, fn, description="Plain Python difference-in-means adapter",
    )
    result = emp.fit_causal_estimator(name, y, treatment)
    if not hasattr(result, "estimate"):
        raise AssertionError("external estimator output was not normalized")
    return result


class _NumpyNMF:
    """Small deterministic NMF used as an sklearn-style third-party model."""

    def __init__(self, n_components, n_iter=80, seed=0):
        self.n_components = int(n_components)
        self.n_iter = int(n_iter)
        self.seed = int(seed)

    def fit(self, X, y=None):
        rng = np.random.default_rng(self.seed)
        X = np.asarray(X, dtype=np.float64)
        self.components_ = rng.uniform(0.1, 0.9, size=(self.n_components, X.shape[1]))
        self.components_ /= self.components_.sum(axis=1, keepdims=True)
        self._X = X
        self._W = rng.uniform(0.1, 0.9, size=(X.shape[0], self.n_components))
        self._W /= self._W.sum(axis=1, keepdims=True)
        for _ in range(self.n_iter):
            numerator = self._W.T @ X
            denominator = (self._W.T @ self._W) @ self.components_ + 1e-12
            self.components_ *= numerator / denominator
            self.components_ /= np.maximum(
                self.components_.sum(axis=1, keepdims=True), 1e-12
            )
            numerator = X @ self.components_.T
            denominator = self._W @ (self.components_ @ self.components_.T) + 1e-12
            self._W *= numerator / denominator
            self._W /= np.maximum(self._W.sum(axis=1, keepdims=True), 1e-12)
        return self

    def transform(self, X):
        X = np.asarray(X, dtype=np.float64)
        numerator = X @ self.components_.T
        denominator = self._W @ (self.components_ @ self.components_.T) + 1e-12
        W = self._W * numerator / denominator
        totals = W.sum(axis=1, keepdims=True)
        return W / np.where(totals > 0, totals, 1.0)


def run_external_topic_demo(data):
    from tbci.causal.adapters import ExternalTopicModel

    vocabulary = sorted(set(token for doc in data.docs for token in doc))
    counts = Counter(token for doc in data.docs for token in doc)
    vocabulary = [word for word, _ in counts.most_common(min(len(vocabulary), 120))]
    vocab_set = set(vocabulary)
    docs = [[token for token in doc if token in vocab_set] for doc in data.docs]
    docs = [doc for doc in docs if len(doc) >= 2]
    if len(docs) < 8:
        return {"status": "skip", "reason": "not enough documents for external NMF"}
    dim = min(120, len(vocabulary))
    X = np.zeros((len(docs), dim), dtype=np.float64)
    index = {word: i for i, word in enumerate(vocabulary[:dim])}
    for row, doc in enumerate(docs):
        for token in doc:
            col = index.get(token)
            if col is not None:
                X[row, col] += 1.0
    n_components = min(3, dim)
    nmf = _NumpyNMF(n_components=n_components, n_iter=60, seed=0).fit(X)
    lengths = np.array([len(doc) for doc in docs], dtype=np.float64)
    external = ExternalTopicModel.from_sklearn(
        nmf, X, vocabulary[:dim], doc_lengths=lengths,
        source={"kind": "numpy_nmf", "language": "external_demo"},
    )
    measurement = causal.extract(external, nsims=3, seed=0)
    return {
        "status": "pass",
        "model": measurement.model,
        "family": measurement.family,
        "uncertainty": measurement.uncertainty,
        "theta_shape": list(measurement.theta.shape),
        "source": measurement.source,
    }