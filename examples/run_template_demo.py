"""End-to-end demo over the Chinese and English template datasets.

The script fits all 13 native tbci topic models, passes every fitted model
through ``tbci.causal.extract``, exercises the five-role causal helpers on
models that support them, wraps an external NMF-style topic model, runs every
native causal estimator on the template panel columns, and registers an
external callable estimator through ``tbci.empirical.adapters``. It also renders
the native visualization panels, a K-selection curve, and topic plus supervised
cross-validation figures for both languages.

Usage:
    python examples/run_template_demo.py --lang zh
    python examples/run_template_demo.py --lang en --topic-rows 96
    python examples/run_template_demo.py --lang zh --no-viz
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


def _artifact_label(path):
    try:
        return str(Path(path).resolve().relative_to(ROOT))
    except ValueError:
        return str(path)


def _save_png(panel, path):
    import matplotlib.pyplot as plt

    fig = panel.to_png(str(path))
    plt.close(fig)
    return str(path)


def _save_html(panel, path):
    import matplotlib.pyplot as plt

    fig = panel.to_html(str(path))
    close = getattr(fig, "close", None)
    if close is not None:
        close()
    plt.close("all")
    return str(path)


def _holdout_split(docs):
    n = len(docs)
    holdout = max(4, n // 5)
    if n - holdout < 8:
        holdout = max(1, n // 4)
    return docs[:-holdout], docs[-holdout:]


def run_causal_visualizations(rows, language, out_dir):
    """Render one academic figure for every empirical result family."""
    import tbci.viz as viz

    viz.set_language(language)
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    prefix = language + "_"
    unit = int_column(rows, "unit_id")
    period = int_column(rows, "time")
    x1 = numeric(rows, "x1")
    x2 = numeric(rows, "x2")
    score = numeric(rows, "text_score")
    x = np.column_stack([x1, x2, score])
    columns = ["x1", "x2", "text_score"]
    y = numeric(rows, "y_continuous")
    y_binary = numeric(rows, "y_binary")
    y_panel = numeric(rows, "y_panel")
    y_rd = numeric(rows, "y_rd")
    y_scm = numeric(rows, "y_scm")
    treatment = numeric(rows, "treatment")
    event_time = numeric(rows, "event_time")
    running = numeric(rows, "running")
    checks = []

    def record(name, build):
        started = time.time()
        try:
            artifacts = build()
            checks.append({
                "name": name,
                "status": "pass",
                "seconds": round(time.time() - started, 3),
                "artifacts": [_artifact_label(path) for path in artifacts],
            })
        except Exception as exc:
            checks.append({
                "name": name,
                "status": "fail",
                "seconds": round(time.time() - started, 3),
                "error": "%s: %s" % (type(exc).__name__, exc),
                "traceback": traceback.format_exc(limit=4),
            })

    ols = emp.OLS(y, x, add_constant=True, columns=columns).fit(cov_type="robust")
    record("viz_coef_plot", lambda: [_save_png(
        viz.coef_plot(ols), out_path / (prefix + "coef_plot.png"),
    )])

    event = emp.event_study(y_panel, unit, period, event_time, window=(-3, 3))
    record("viz_event_study", lambda: [_save_png(
        viz.event_study_plot(event), out_path / (prefix + "event_study.png"),
    )])

    rd = emp.rdrobust(y_rd, running, cutoff=0.0)
    record("viz_rd_plot", lambda: [_save_png(
        viz.rd_plot(rd, y_rd, running), out_path / (prefix + "rd_plot.png"),
    )])

    propensity = emp.propensity_score(x, treatment, columns=columns)
    record("viz_propensity_overlap", lambda: [_save_png(
        viz.propensity_overlap_plot(propensity, treatment),
        out_path / (prefix + "propensity_overlap.png"),
    )])

    match = emp.nearest_neighbor_match(
        y, treatment, propensity.scores, covariates=x, columns=columns,
    )
    before = emp.standardized_mean_differences(x, treatment, columns=columns)
    record("viz_balance_plot", lambda: [_save_png(
        viz.balance_plot(match, before=before, names=columns),
        out_path / (prefix + "balance_plot.png"),
    )])

    learner = emp.DRLearner(
        model_propensity="logistic", model_regression="linear",
        model_final="linear", n_folds=3, random_state=7,
    ).fit(y, treatment, x)
    record("viz_cate_plot", lambda: [_save_png(
        viz.cate_plot(learner, X=x, covariate=x1, covariate_name="x1"),
        out_path / (prefix + "cate_plot.png"),
    )])

    scm = emp.synthetic_control(
        y_scm, unit, period, treated_unit=0, treatment_time=3,
        placebo=False, max_iter=80,
    )
    record("viz_synthetic_control", lambda: [_save_png(
        viz.synthetic_control_plot(scm),
        out_path / (prefix + "synthetic_control.png"),
    )])
    _ = y_binary
    return checks


def run_export_tests(topic_data, fitted, language, out_dir):
    """Export every fitted model's common and model-specific result tables."""
    import tbci.export as export

    out_path = Path(out_dir) / language
    out_path.mkdir(parents=True, exist_ok=True)
    checks = []
    meta = {
        "doc_id": [row.get("doc_id", "") for row in topic_data.rows],
        "source_doc": [row.get("source_doc", "") for row in topic_data.rows],
        "group": [row.get("group", "") for row in topic_data.rows],
        "time": [row.get("time", "") for row in topic_data.rows],
    }
    for name, model in fitted.items():
        started = time.time()
        try:
            files = export.export_model(
                model, out_path / name, topn=15, long=True,
                include_draws=False, doc_meta=meta,
            )
            missing = [key for key, path in files.items() if not Path(path).is_file()]
            if missing:
                raise RuntimeError("missing export artifacts: %s" % ", ".join(missing))
            checks.append({
                "name": "export_%s" % name,
                "status": "pass",
                "seconds": round(time.time() - started, 3),
                "artifacts": [_artifact_label(path) for path in files.values()],
                "files": len(files),
            })
        except Exception as exc:
            checks.append({
                "name": "export_%s" % name,
                "status": "fail",
                "seconds": round(time.time() - started, 3),
                "error": "%s: %s" % (type(exc).__name__, exc),
                "traceback": traceback.format_exc(limit=4),
            })
    lda = fitted.get("LDA")
    if lda is not None:
        started = time.time()
        try:
            import tbci.viz as viz
            panel_dir = out_path / "panels"
            artifacts = []
            for filename, panel in (
                ("term_barchart.csv", viz.term_barchart(lda, topic=0, n=8)),
                ("word_cloud.csv", viz.word_cloud(lda, topic=0, n=40)),
                ("topic_bubble.csv", viz.topic_bubble(lda)),
                ("document_topic_histogram.csv", viz.topic_document_histogram(lda)),
            ):
                target = panel_dir / filename
                artifacts.append(export.export_panel(panel, str(target)))
            checks.append({
                "name": "export_panel_tables",
                "status": "pass",
                "seconds": round(time.time() - started, 3),
                "artifacts": [_artifact_label(path) for path in artifacts],
            })
        except Exception as exc:
            checks.append({
                "name": "export_panel_tables",
                "status": "fail",
                "seconds": round(time.time() - started, 3),
                "error": "%s: %s" % (type(exc).__name__, exc),
                "traceback": traceback.format_exc(limit=4),
            })
    return checks


def run_visualizations(topic_data, fitted, language, out_dir, quick=False):
    """Render native topic, K-selection, and cross-validation panels."""
    import tbci.viz as viz
    from tbci.shared import permutation_test, predicted_prevalence

    viz.set_language(language)
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    checks = []

    def record(name, build):
        started = time.time()
        try:
            result = build()
            artifacts = result.get("artifacts", []) if isinstance(result, dict) else []
            entry = {
                "name": name,
                "status": "pass",
                "seconds": round(time.time() - started, 3),
                "artifacts": [_artifact_label(path) for path in artifacts],
            }
            if isinstance(result, dict):
                for key, value in result.items():
                    if key != "artifacts":
                        entry[key] = value
            checks.append(entry)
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

    prefix = language + "_"
    lda = fitted.get("LDA")
    stm = fitted.get("STM")
    tot = fitted.get("TopicsOverTime")

    if lda is not None:
        record("lda_terms", lambda: {
            "artifacts": [_save_png(
                viz.term_barchart(lda, topic=0, n=8, mode="prob"),
                out_path / (prefix + "lda_terms_topic0.png"),
            )],
        })
        record("lda_word_cloud", lambda: {
            "artifacts": [_save_png(
                viz.word_cloud(lda, topic=0, n=60),
                out_path / (prefix + "lda_word_cloud.png"),
            )],
        })
        record("lda_word_probability_histogram", lambda: {
            "artifacts": [_save_png(
                viz.word_probability_histogram(lda, topic=0, n=60),
                out_path / (prefix + "lda_word_probability_histogram.png"),
            )],
        })
        record("lda_topic_bubble", lambda: {
            "artifacts": [_save_png(
                viz.topic_bubble(lda),
                out_path / (prefix + "lda_topic_bubble.png"),
            )],
        })
        record("lda_document_topic_histogram", lambda: {
            "artifacts": [_save_png(
                viz.topic_document_histogram(lda),
                out_path / (prefix + "lda_document_topic_histogram.png"),
            )],
        })
        record("lda_topic_similarity", lambda: {
            "artifacts": [_save_png(
                viz.topic_similarity(lda), out_path / (prefix + "lda_topic_similarity.png")
            )],
        })
        record("lda_topic_health", lambda: {
            "artifacts": [_save_png(
                viz.topic_health(lda), out_path / (prefix + "lda_topic_health.png")
            )],
        })
        record("lda_coherence_frontier", lambda: {
            "artifacts": [_save_png(
                viz.coherence_frontier(lda, topic_data.docs, coherence_type="c_v", n=8),
                out_path / (prefix + "lda_coherence_frontier.png"),
            )],
        })
        record("lda_prevalence_heatmap", lambda: {
            "artifacts": [_save_png(
                viz.prevalence_heatmap(lda, topic_data.groups),
                out_path / (prefix + "lda_prevalence_heatmap.png"),
            )],
        })
        record("lda_topics_over_time", lambda: {
            "artifacts": [_save_png(
                viz.topics_over_time(lda, topic_data.timestamps),
                out_path / (prefix + "lda_topics_over_time.png"),
            )],
        })
        record("lda_topic_correlation", lambda: {
            "artifacts": [_save_png(
                viz.topic_correlation(lda),
                out_path / (prefix + "lda_topic_correlation.png"),
            )],
        })
        record("lda_document_map", lambda: {
            "artifacts": [
                _save_png(
                    viz.document_map(lda),
                    out_path / (prefix + "lda_document_map.png"),
                ),
                _save_html(
                    viz.document_map(lda),
                    out_path / (prefix + "lda_document_map.html"),
                ),
            ],
        })
        record("lda_document_inspector", lambda: {
            "artifacts": [_save_png(
                viz.document_inspector(lda, topic_data.docs, doc=0),
                out_path / (prefix + "lda_document_inspector.png"),
            )],
        })
        record("lda_permutation_test", lambda: {
            "artifacts": [_save_png(
                viz.permutation_test_plot(
                    permutation_test(
                        lda, topic_data.docs, topic_data.y_binary,
                        n_perm=6 if quick else 12, topn=8, seed=3,
                        iters=25 if quick else 40,
                    ),
                    covariate_name="y_binary",
                ),
                out_path / (prefix + "lda_permutation_test.png"),
            )],
        })
        record("lda_dashboard_html", lambda: {
            "artifacts": [_save_dashboard_html(lda, topic_data, out_path / (prefix + "lda_dashboard.html"))],
        })

        def build_search_k():
            train_docs, heldout_docs = _holdout_split(topic_data.docs)
            ks = [2, 3] if quick else [2, 3, 4]
            rows = tbci.select.search_k(
                train_docs,
                ks,
                model="lda",
                held_out=heldout_docs,
                iters=30 if quick else 60,
                num_samples=2,
                sample_interval=5,
                seed=13,
                coherence_n=8,
                coherence_type="u_mass",
            )
            image = _save_png(viz.search_k(rows), out_path / (prefix + "search_k.png"))
            table_path = out_path / (prefix + "search_k.csv")
            rows.to_frame().to_csv(table_path, index=False)
            import warnings
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                try:
                    best_k = int(rows.best_k(metric="frontier"))
                except ValueError:
                    best_k = int(rows.best_k())
            return {
                "artifacts": [image, str(table_path)],
                "scanned_k": [row["k"] for row in rows],
                "best_k": best_k,
                "selection_metric": "frontier",
            }

        record("search_k_curve", build_search_k)

        def build_cv_lda():
            result = tbci.validation.cross_validate(
                lambda seed_fold: tbci.LDA(3, seed=seed_fold),
                topic_data.docs,
                folds=3,
                seed=13,
                fit_kwargs={"iters": 30 if quick else 60},
                coherence_type="u_mass",
                topn=8,
            )
            image = _save_png(
                viz.plot_cv(result), out_path / (prefix + "crossval_lda.png")
            )
            return {
                "artifacts": [image],
                "kind": result.kind,
                "aggregate": result.aggregate,
            }

        record("crossval_topic_lda", build_cv_lda)

        def build_cv_supervised():
            result = tbci.validation.cross_validate(
                lambda seed_fold: tbci.SupervisedLDA(3, seed=seed_fold),
                topic_data.docs,
                y=topic_data.y,
                folds=3,
                seed=13,
                fit_kwargs={"iters": 4 if quick else 8, "var_iters": 4},
                coherence_type="u_mass",
                topn=8,
            )
            image = _save_png(
                viz.plot_cv(result),
                out_path / (prefix + "crossval_supervised_lda.png"),
            )
            return {
                "artifacts": [image],
                "kind": result.kind,
                "aggregate": {
                    key: value for key, value in result.aggregate.items()
                    if isinstance(value, (int, float))
                },
            }

        record("crossval_supervised_lda", build_cv_supervised)

    if stm is not None:
        record("stm_effect_x1", lambda: {
            "artifacts": [_save_png(
                viz.effect_plot(
                    stm,
                    topic_data.docs,
                    X=topic_data.prev,
                    feature_names=["x1", "x2", "treatment"],
                    feature="x1",
                    nsims=4 if quick else 10,
                    seed=0,
                ),
                out_path / (prefix + "stm_effect_x1.png"),
            )],
        })
        record("stm_content_covariate", lambda: {
            "artifacts": [_save_png(
                viz.content_covariate(stm, topic=0, n=6),
                out_path / (prefix + "stm_content_covariate_topic0.png"),
            )],
        })
        record("stm_effect_heatmap", lambda: {
            "artifacts": [_save_png(
                viz.effect_heatmap(stm),
                out_path / (prefix + "stm_effect_heatmap.png"),
            )],
        })
        record("stm_content_variation", lambda: {
            "artifacts": [_save_png(
                viz.content_variation(stm, topic=0, n=8),
                out_path / (prefix + "stm_content_variation_topic0.png"),
            )],
        })
        record("stm_predicted_prevalence_contrast", lambda: {
            "artifacts": [_save_png(
                viz.predicted_prevalence_plot(
                    stm,
                    results=predicted_prevalence(
                        stm, X=topic_data.prev,
                        feature_names=["x1", "x2", "treatment"],
                        contrast={"treatment": [0.0, 1.0]},
                        nsims=4 if quick else 8, n_sim=200, seed=0,
                    ),
                ),
                out_path / (prefix + "stm_predicted_prevalence_contrast.png"),
            )],
        })
        record("stm_predicted_prevalence_curve", lambda: {
            "artifacts": [_save_png(
                viz.predicted_prevalence_plot(
                    stm,
                    results=predicted_prevalence(
                        stm, X=topic_data.prev,
                        feature_names=["x1", "x2", "treatment"],
                        continuous="x1", npoints=12,
                        nsims=3 if quick else 6, n_sim=200, seed=0,
                    ),
                ),
                out_path / (prefix + "stm_predicted_prevalence_curve.png"),
            )],
        })

    if tot is not None:
        record("tot_topics_over_time", lambda: {
            "artifacts": [_save_png(
                viz.topics_over_time(tot, topic_data.timestamps),
                out_path / (prefix + "tot_topics_over_time.png"),
            )],
        })
        record("tot_topic_time_density", lambda: {
            "artifacts": [_save_png(
                viz.topic_time_density(tot, topics=[0, 1]),
                out_path / (prefix + "tot_topic_time_density.png"),
            )],
        })

    dtm = fitted.get("DTM")
    if dtm is not None:
        record("dtm_dynamic_term_evolution", lambda: {
            "artifacts": [_save_png(
                viz.dynamic_term_evolution(dtm, topic=0, n=6),
                out_path / (prefix + "dtm_dynamic_term_evolution.png"),
            )],
        })
    detm = fitted.get("DETM")
    if detm is not None:
        record("detm_dynamic_term_evolution", lambda: {
            "artifacts": [_save_png(
                viz.dynamic_term_evolution(detm, topic=0, n=6),
                out_path / (prefix + "detm_dynamic_term_evolution.png"),
            )],
        })
    for model_name, filename in (
        ("DMR", "dmr_effect_heatmap"),
        ("GDMR", "gdmr_effect_heatmap"),
        ("KeyATM", "keyatm_effect_heatmap"),
        ("Scholar", "scholar_effect_heatmap"),
        ("SupervisedLDA", "supervised_lda_effect_heatmap"),
    ):
        model = fitted.get(model_name)
        if model is None:
            continue
        record(filename, lambda model=model, filename=filename: {
            "artifacts": [_save_png(
                viz.effect_heatmap(model),
                out_path / (prefix + filename + ".png"),
            )],
        })
    gdmr = fitted.get("GDMR")
    if gdmr is not None:
        record("gdmr_response", lambda: {
            "artifacts": [_save_png(
                viz.gdmr_response(gdmr, covariate=0, points=30),
                out_path / (prefix + "gdmr_response.png"),
            )],
        })
    sage = fitted.get("SAGE")
    if sage is not None:
        record("sage_content_variation", lambda: {
            "artifacts": [_save_png(
                viz.content_variation(sage, topic=0, n=8),
                out_path / (prefix + "sage_content_variation_topic0.png"),
            )],
        })
    sts = fitted.get("STS")
    if sts is not None:
        record("sts_prevalence_effect_heatmap", lambda: {
            "artifacts": [_save_png(
                viz.effect_heatmap(sts, kind="prevalence"),
                out_path / (prefix + "sts_prevalence_effect_heatmap.png"),
            )],
        })
        record("sts_sentiment_effect_heatmap", lambda: {
            "artifacts": [_save_png(
                viz.effect_heatmap(sts, kind="sentiment"),
                out_path / (prefix + "sts_sentiment_effect_heatmap.png"),
            )],
        })
        record("sts_sentiment_wording", lambda: {
            "artifacts": [_save_png(
                viz.sentiment_wording(sts, topic=0, n=8),
                out_path / (prefix + "sts_sentiment_wording.png"),
            )],
        })

    def build_keyatm_dynamic():
        base = fitted.get("KeyATM")
        keywords = getattr(base, "keywords", None)
        if not keywords:
            keywords = _keyatm_keywords(topic_data.docs, language)
        model = tbci.KeyATM(keywords, num_topics=2, seed=13)
        model.fit(
            topic_data.docs,
            timestamps=topic_data.timestamps,
            num_states=2,
            iters=30,
            burn_in=10,
            optimize_interval=0,
        )
        return {
            "artifacts": [_save_png(
                viz.dynamic_prevalence(model),
                out_path / (prefix + "keyatm_dynamic_prevalence.png"),
            )],
        }

    record("keyatm_dynamic_prevalence", build_keyatm_dynamic)
    return checks


def _save_dashboard_html(model, topic_data, path):
    import tbci.viz as viz
    import matplotlib.pyplot as plt

    dash = viz.dashboard(
        model,
        topic_data.docs,
        groups=topic_data.groups,
        timestamps=topic_data.timestamps,
    )
    dash.to_html(str(path))
    plt.close("all")
    return str(path)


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
    parser.add_argument("--viz-dir", default=str(ROOT / "examples" / "output" / "figures"))
    parser.add_argument("--export-dir", default=str(ROOT / "examples" / "output" / "exports"))
    parser.add_argument("--no-viz", action="store_true",
                        help="skip the visualization stage")
    parser.add_argument("--palette", default=None,
                        help="viz palette: dawn, autumn, ggstyle, or ocean")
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
    if not args.no_viz:
        from tbci.viz import available_palettes, set_language, set_palette
        set_language(args.lang)
        if args.palette:
            known = available_palettes()
            if args.palette not in known:
                raise SystemExit(
                    "--palette must be one of %s, got %r"
                    % (", ".join(known), args.palette)
                )
            set_palette(args.palette)
    viz_checks = [] if args.no_viz else run_visualizations(
        topic_data, fitted, args.lang, args.viz_dir, quick=args.quick,
    )
    if not args.no_viz:
        viz_checks.extend(run_causal_visualizations(rows, args.lang, args.viz_dir))
    export_checks = run_export_tests(
        topic_data, fitted, args.lang, args.export_dir,
    )

    report = {
        "language": args.lang,
        "rows": len(rows),
        "topic_rows": topic_data.n,
        "elapsed_seconds": round(time.time() - started, 3),
        "topic_models": topic_checks,
        "causal_layer": causal_checks,
        "empirical_models": empirical_checks,
        "external_topic_model": external_topic,
        "visualizations": viz_checks,
        "exports": export_checks,
        "summary": {
            "topic_models": _summarize(topic_checks),
            "causal_layer": _summarize(causal_checks),
            "empirical_models": _summarize(empirical_checks),
            "visualizations": _summarize(viz_checks),
            "exports": _summarize(export_checks),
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
    if not args.no_viz:
        print("visualizations: %d/%d -> %s" % (
            report["summary"]["visualizations"]["passed"],
            report["summary"]["visualizations"]["total"],
            args.viz_dir,
        ))
    print("exports: %d/%d -> %s" % (
        report["summary"]["exports"]["passed"],
        report["summary"]["exports"]["total"],
        args.export_dir,
    ))
    failures = [
        ("topic", check) for check in topic_checks if check["status"] == "fail"
    ] + [
        ("causal", check) for check in causal_checks if check["status"] == "fail"
    ] + [
        ("empirical", check) for check in empirical_checks if check["status"] == "fail"
    ] + [
        ("viz", check) for check in viz_checks if check["status"] == "fail"
    ] + [
        ("export", check) for check in export_checks if check["status"] == "fail"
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
