"""End-to-end demo over the Chinese and English template datasets.

The script fits all 13 native tbci topic models, passes every fitted model
through ``tbci.causal.extract``, exercises the five-role causal helpers on
models that support them, wraps an external NMF-style topic model, runs every
native causal estimator on the template panel columns, and registers an
external callable estimator through ``tbci.empirical.adapters``.

Usage:
    python examples/run_template_demo.py --lang zh
    python examples/run_template_demo.py --lang en --topic-rows 96
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
import traceback
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "python") not in sys.path:
    sys.path.insert(0, str(ROOT / "python"))

import tbci
import tbci.empirical as emp
from tbci import causal
from tbci.causal.adapters import ExternalTopicModel

DOMAIN_KEYWORDS = {
    "zh": ["人工智能", "教育", "高校", "人才", "数字", "创新", "数据", "安全"],
    "en": ["polit", "polic", "govern", "educ", "econom", "health", "secur", "technolog"],
}


def load_rows(path):
    with Path(path).open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError("template dataset is empty: %s" % path)
    return rows


def numeric(rows, name):
    return np.array(
        [float(row[name]) if row[name] != "" else np.nan for row in rows],
        dtype=np.float64,
    )


def int_column(rows, name):
    return numeric(rows, name).astype(int)


def _subset_indices(n, k):
    if k >= n:
        return np.arange(n, dtype=int)
    return np.unique(np.linspace(0, n - 1, int(k)).round().astype(int))


class TopicData:
    def __init__(self, rows, rows_idx, docs):
        self.rows = [rows[int(i)] for i in rows_idx]
        self.docs = docs
        self.n = len(docs)
        self.y = numeric(self.rows, "y_continuous")
        self.y_binary = numeric(self.rows, "y_binary").astype(int)
        self.prev = np.column_stack([
            numeric(self.rows, "x1"),
            numeric(self.rows, "x2"),
            numeric(self.rows, "treatment"),
        ])
        self.groups = [row["group"] for row in self.rows]
        self.group_names = sorted(set(self.groups))
        self.content = np.column_stack([
            np.array([1.0 if row["group"] == name else 0.0 for row in self.rows])
            for name in self.group_names
        ])
        self.sentiment = numeric(self.rows, "sentiment_seed")
        raw_times = int_column(self.rows, "time")
        unique_times = sorted(set(int(value) for value in raw_times))
        self.times_int = np.array(
            [unique_times.index(int(value)) for value in raw_times], dtype=int
        )
        self.timestamps = numeric(self.rows, "time")
        self.metadata = numeric(self.rows, "x1").reshape(-1, 1)


def prepare_topic_data(rows, max_rows, max_vocab):
    indices = _subset_indices(len(rows), max_rows)
    raw_docs = [rows[int(i)]["tokens"].split() for i in indices]
    counts = Counter(token for doc in raw_docs for token in doc)
    vocab = [word for word, _ in counts.most_common(max_vocab)]
    vocab_set = set(vocab)
    kept_indices = []
    docs = []
    for index, doc in zip(indices, raw_docs):
        filtered = [token for token in doc if token in vocab_set]
        if len(filtered) >= 2:
            kept_indices.append(index)
            docs.append(filtered)
    if len(docs) < 24:
        raise ValueError("topic demo needs at least 24 non-empty documents")
    return TopicData(rows, kept_indices, docs)


def _keyatm_keywords(docs, language):
    counts = Counter(token for doc in docs for token in doc)
    ordered = [word for word, _ in counts.most_common()]
    present = [word for word in DOMAIN_KEYWORDS[language] if word in counts]
    chosen = []
    for word in present:
        if word not in chosen and counts[word] >= 2:
            chosen.append(word)
    for word in ordered:
        if len(chosen) >= 8:
            break
        if word not in chosen and len(word) >= 2:
            chosen.append(word)
    if len(chosen) < 4:
        raise ValueError("KeyATM needs at least four distinct keywords")
    return {"anchor_a": chosen[:3], "anchor_b": chosen[3:6]}


def _dmr_svd_embeddings(docs, vocabulary, n_components=16):
    vocab_index = {word: idx for idx, word in enumerate(vocabulary)}
    matrix = np.zeros((len(docs), len(vocabulary)), dtype=np.float64)
    for row, doc in enumerate(docs):
        for word in doc:
            col = vocab_index.get(word)
            if col is not None:
                matrix[row, col] += 1.0
    if matrix.shape[1] <= 1:
        return np.ones((matrix.shape[1], 2), dtype=np.float64)
    _, _, vt = np.linalg.svd(matrix, full_matrices=False)
    dims = min(n_components, vt.shape[0])
    embeddings = vt[:dims].T.copy()
    if embeddings.shape[1] < 2:
        embeddings = np.column_stack([embeddings, np.zeros(embeddings.shape[0])])
    return embeddings


class _NumpyNMF:
    """Small deterministic NMF used as a third-party sklearn-style model."""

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


def _fit_keyatm(data, language, quick):
    keywords = _keyatm_keywords(data.docs, language)
    model = tbci.KeyATM(keywords, num_topics=3, seed=13)
    model.fit(
        data.docs,
        covariates=data.prev[:, :2],
        feature_names=["x1", "x2"],
        burn_in=20,
        optimize_interval=20,
        iters=60 if quick else 150,
    )
    return model


def _fit_gdmr(data, quick):
    model = tbci.GDMR(3, degrees=[2], seed=13, optimize_interval=25, burn_in=25)
    model.fit(
        data.docs,
        data.metadata,
        metadata_names=["x1"],
        iters=60 if quick else 120,
        num_samples=2,
        sample_interval=10,
    )
    return model


def _fit_detm(data, quick):
    vocabulary = sorted(set(token for doc in data.docs for token in doc))
    if len(vocabulary) < 10:
        raise ValueError("DETM needs a vocabulary of at least ten words")
    embeddings = _dmr_svd_embeddings(data.docs, vocabulary)
    model = tbci.DETM(
        3,
        hidden_size=32,
        lr=0.02,
        seed=13,
    )
    model.fit(
        data.docs,
        embeddings,
        vocabulary,
        times=data.times_int,
        iters=5 if quick else 9,
    )
    return model


def fit_topic_models(data, language, quick):
    model_builders = [
        ("LDA", lambda: tbci.LDA(3, seed=13).fit(data.docs, iters=50 if quick else 120)),
        ("CTM", lambda: tbci.CTM(3, seed=13).fit(data.docs, iters=25 if quick else 60)),
        ("STM", lambda: tbci.STM(3, seed=13).fit(
            data.docs,
            prevalence=data.prev,
            prevalence_names=["x1", "x2", "treatment"],
            content=data.groups,
            content_names=data.group_names,
            iters=20 if quick else 40,
        )),
        ("KeyATM", lambda: _fit_keyatm(data, language, quick)),
        ("STS", lambda: tbci.STS(3, seed=13).fit(
            data.docs,
            sentiment_seed=data.sentiment,
            prevalence=data.prev,
            iters=3 if quick else 6,
        )),
        ("DMR", lambda: tbci.DMR(3, seed=13, optimize_interval=25, burn_in=30).fit(
            data.docs,
            data.prev,
            feature_names=["x1", "x2", "treatment"],
            iters=60 if quick else 120,
            num_samples=2,
            sample_interval=10,
        )),
        ("GDMR", lambda: _fit_gdmr(data, quick)),
        ("SAGE", lambda: tbci.SAGE(3, seed=13, optimize_interval=25, burn_in=30).fit(
            data.docs,
            data.groups,
            group_names=data.group_names,
            iters=60 if quick else 120,
            num_samples=2,
            sample_interval=10,
        )),
        ("DTM", lambda: tbci.DTM(3, chain_variance=0.2, seed=13).fit(
            data.docs,
            data.times_int,
            iters=8 if quick else 14,
        )),
        ("TopicsOverTime", lambda: tbci.TopicsOverTime(3, seed=13).fit(
            data.docs,
            times=data.timestamps,
            iters=50 if quick else 120,
        )),
        ("SupervisedLDA", lambda: tbci.SupervisedLDA(3, seed=13).fit(
            data.docs,
            data.y,
            iters=8 if quick else 15,
            var_iters=6,
        )),
        ("Scholar", lambda: tbci.Scholar(
            3,
            covariate_names=["x1", "x2", "treatment"],
            content_names=data.group_names,
            seed=13,
        ).fit(
            data.docs,
            covariates=data.prev,
            labels=data.y_binary,
            content=data.content,
            iters=20 if quick else 50,
        )),
        ("DETM", lambda: _fit_detm(data, quick)),
    ]
    fitted = {}
    checks = []
    for name, builder in model_builders:
        started = time.time()
        try:
            model = builder()
            theta = np.asarray(model.doc_topic, dtype=np.float64)
            raw_phi = model.topic_word
            phi = raw_phi(0) if callable(raw_phi) else raw_phi
            phi = np.asarray(phi, dtype=np.float64)
            if theta.ndim != 2 or phi.ndim not in (2, 3):
                raise AssertionError("unexpected parameter matrix dimensionality")
            if phi.shape[0] != theta.shape[1]:
                raise AssertionError("inconsistent doc_topic/topic_word shapes")
            if not np.all(np.isfinite(theta)) or not np.all(np.isfinite(phi)):
                raise AssertionError("non-finite parameter matrix")
            measurement = causal.extract(model, corpus=data.docs, nsims=5, seed=0)
            expected = "none" if name in ("DTM", "DETM", "TopicsOverTime", "Scholar") else "posterior"
            if measurement.uncertainty != expected:
                raise AssertionError(
                    "expected uncertainty %r, got %r" % (expected, measurement.uncertainty)
                )
            fitted[name] = model
            top_words = []
            try:
                top_words = model.top_words(3)
            except TypeError:
                top_words = []
            checks.append({
                "name": name,
                "status": "pass",
                "seconds": round(time.time() - started, 3),
                "shape": list(theta.shape),
                "uncertainty": measurement.uncertainty,
                "top_words": top_words,
            })
        except Exception as exc:
            checks.append({
                "name": name,
                "status": "fail",
                "seconds": round(time.time() - started, 3),
                "error": "%s: %s" % (type(exc).__name__, exc),
                "traceback": traceback.format_exc(limit=4),
            })
    return fitted, checks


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


_LAST_EFFECT_X = None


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


def run_external_topic_demo(data):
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


def _summarize(checks):
    return {
        "total": len(checks),
        "passed": sum(1 for check in checks if check["status"] == "pass"),
        "failed": sum(1 for check in checks if check["status"] == "fail"),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lang", choices=("zh", "en"), default="zh")
    parser.add_argument("--data-dir", default=str(ROOT / "examples" / "data"))
    parser.add_argument("--topic-rows", type=int, default=96)
    parser.add_argument("--max-vocab", type=int, default=500)
    parser.add_argument("--quick", action="store_true",
                        help="use fewer iterations for faster smoke runs")
    parser.add_argument("--json-out", default=None)
    args = parser.parse_args(argv)

    data_path = Path(args.data_dir) / ("%s_template.csv" % args.lang)
    rows = load_rows(data_path)
    topic_data = prepare_topic_data(rows, args.topic_rows, args.max_vocab)
    print(
        "loaded %d rows; topic subset %d documents, vocabulary capped at %d"
        % (len(rows), topic_data.n, args.max_vocab)
    )

    started = time.time()
    fitted, topic_checks = fit_topic_models(topic_data, args.lang, args.quick)
    causal_checks = run_causal_layer(topic_data, fitted, args.lang)
    empirical_checks = run_empirical_suite(rows, args.lang)
    external_topic = run_external_topic_demo(topic_data)

    report = {
        "language": args.lang,
        "rows": len(rows),
        "topic_rows": topic_data.n,
        "elapsed_seconds": round(time.time() - started, 3),
        "topic_models": topic_checks,
        "causal_layer": causal_checks,
        "empirical_models": empirical_checks,
        "external_topic_model": external_topic,
        "summary": {
            "topic_models": _summarize(topic_checks),
            "causal_layer": _summarize(causal_checks),
            "empirical_models": _summarize(empirical_checks),
        },
    }
    print("topic models: %d/%d" % (
        report["summary"]["topic_models"]["passed"], report["summary"]["topic_models"]["total"],
    ))
    print("causal layer: %d/%d" % (
        report["summary"]["causal_layer"]["passed"], report["summary"]["causal_layer"]["total"],
    ))
    print("empirical: %d/%d" % (
        report["summary"]["empirical_models"]["passed"], report["summary"]["empirical_models"]["total"],
    ))
    failures = [
        ("topic", check) for check in topic_checks if check["status"] == "fail"
    ] + [
        ("causal", check) for check in causal_checks if check["status"] == "fail"
    ] + [
        ("empirical", check) for check in empirical_checks if check["status"] == "fail"
    ]
    for group, check in failures:
        print("FAIL [%s] %s: %s" % (group, check["name"], check.get("error")))
    if args.json_out:
        out_path = Path(args.json_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print("wrote report to %s" % out_path)
    if failures:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
