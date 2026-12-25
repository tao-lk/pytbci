"""Meta-learners for conditional average treatment effects with binary treatment.

The estimators follow the formulas in EconML 0.17.1 for the T, S, X and DR
learners. They use the scalar outcome and binary treatment case supported by
the public interface. Learners can be native NumPy objects, string shorthands
or any estimator implementing the scikit-learn ``fit`` and ``predict``
protocol.
"""

from __future__ import annotations

import math
import warnings
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from ._compat import as_float_1d, as_float_2d
from ._unsupported import UnsupportedOperation, is_unsupported
from .dml import _normalize_smpls
from .learners import (
    LinearRegression,
    LogisticRegression,
    Ridge,
    _is_classifier,
    _predict_proba_positive,
    clone_estimator,
    resolve_learner,
)


class _UnsupportedTreatment(Exception):
    pass


def _crump_threshold(propensities):
    """Crump, Hotz, Imbens and Mitnik optimal propensity threshold.

    Mirrors EconML 0.17.1 ``_calculate_crump_threshold`` for a binary
    treatment: propensities are sorted by p * (1 - p) descending and the first
    index where 1 / (p * (1 - p)) reaches twice its running average defines
    gamma, then alpha = 1 / 2 - sqrt(1 / 4 - gamma).
    """
    prop = np.asarray(propensities, dtype=np.float64)
    if prop.ndim == 1:
        prop = np.column_stack([1.0 - prop, prop])
    n = prop.shape[0]
    sorted_props = np.sort(np.prod(prop, axis=1))[::-1]
    sorted_inv = 1.0 / (sorted_props + (sorted_props == 0))
    cum_avg = np.cumsum(sorted_inv) / np.arange(1, n + 1, dtype=np.float64)
    threshold_index = n - 1
    for index in range(n):
        if sorted_props[index] == 0:
            threshold_index = n - 1
            break
        if sorted_inv[index] >= 2.0 * cum_avg[index]:
            threshold_index = index
            break
    gamma = sorted_props[threshold_index]
    alpha = 0.5 - math.sqrt(max(0.0, 0.25 - gamma))
    return max(0.0, alpha - 1e-10)


def _check_outcome(Y):
    arr = np.asarray(Y, dtype=np.float64)
    if arr.ndim == 2 and 1 in arr.shape:
        arr = arr.reshape(-1)
    if arr.ndim != 1:
        raise ValueError("Y must be one-dimensional")
    if arr.size == 0:
        raise ValueError("Y must not be empty")
    if not np.all(np.isfinite(arr)):
        raise ValueError("Y must contain only finite values")
    return arr


def _check_covariates(X, n, name="X", allow_none=False):
    if X is None:
        if not allow_none:
            raise ValueError("%s is required" % name)
        return None
    arr = as_float_2d(X, name)
    if arr.shape[0] != n:
        raise ValueError("%s must have one row per observation" % name)
    if not np.all(np.isfinite(arr)):
        raise ValueError("%s must contain only finite values" % name)
    return arr


def _encode_treatment(T):
    t = as_float_1d(T, "T")
    if not np.all(np.isfinite(t)):
        raise ValueError("T must contain only finite values")
    classes = np.unique(t)
    if classes.shape[0] != 2:
        raise _UnsupportedTreatment(
            "treatment has %d distinct values; the binary CATE interface "
            "requires exactly two" % int(classes.shape[0])
        )
    binary = (t == classes[1]).astype(np.float64)
    return binary, classes


def _make_regressor(spec, name="learner"):
    if isinstance(spec, str):
        key = spec.lower()
        if key == "linear":
            return LinearRegression()
        if key == "ridge":
            return Ridge()
        raise ValueError("unknown regression learner %r for %s" % (spec, name))
    if _is_classifier(spec):
        raise ValueError("%s must be a regressor" % name)
    if not hasattr(spec, "fit") or not hasattr(spec, "predict"):
        raise ValueError("%s must implement fit and predict" % name)
    return clone_estimator(spec)


def _make_classifier(spec, name="learner"):
    if isinstance(spec, str):
        key = spec.lower()
        if key in ("logistic", "logit"):
            return LogisticRegression()
        raise ValueError("unknown classification learner %r for %s" % (spec, name))
    if not hasattr(spec, "predict_proba"):
        raise ValueError("%s must implement predict_proba" % name)
    if hasattr(spec, "_estimator_type") and not _is_classifier(spec):
        raise ValueError("%s must be a classifier" % name)
    return clone_estimator(spec)


def _clone_models(models, n_models, maker, name):
    if isinstance(models, (list, tuple)):
        if len(models) != n_models:
            raise ValueError("%s must contain %d estimators" % (name, n_models))
        return [maker(models[index], "%s[%d]" % (name, index)) for index in range(n_models)]
    return [maker(models, name) for _ in range(n_models)]


def _linear_predict(model, X):
    prediction = np.asarray(model.predict(X), dtype=np.float64)
    if prediction.ndim == 2 and 1 in prediction.shape:
        prediction = prediction.reshape(-1)
    if prediction.ndim != 1:
        raise ValueError("learner predictions must be one-dimensional")
    if not np.all(np.isfinite(prediction)):
        raise ValueError("learner predictions contain non-finite values")
    return prediction


def _positive_proba(model, X):
    proba = _predict_proba_positive(model, X)
    if proba.ndim != 1 or not np.all(np.isfinite(proba)):
        raise ValueError("propensity predictions contain non-finite values")
    if np.any((proba < 0.0) | (proba > 1.0)):
        raise ValueError("propensity predictions must lie in [0, 1]")
    return proba


class _BaseMetaLearner(object):
    _method_name = "meta"
    _unsupported = None

    def _store_training(self, X, T, Y):
        self.Y_ = Y
        self.T_ = T
        self.X_ = X
        self.n_features_in_ = X.shape[1]

    def _make_treatment_refusal(self, operation, exc):
        return UnsupportedOperation(
            operation,
            str(exc),
            alternatives=[
                "binarize or collapse treatment levels before fitting",
                "use a multi-arm estimator outside the binary meta-learner interface",
            ],
            supported_options=["exactly two treatment levels"],
        )

    def _treatment_refusal(self, exc):
        refusal = self._make_treatment_refusal(
            "%s.fit" % self._method_name, exc
        )
        self._unsupported = refusal
        return refusal

    def _check_effect_X(self, X):
        if X is None:
            return self.X_
        arr = as_float_2d(X, "X")
        if arr.shape[1] != self.n_features_in_:
            raise ValueError("X has %d columns but the learner expects %d" % (arr.shape[1], self.n_features_in_))
        if not np.all(np.isfinite(arr)):
            raise ValueError("X must contain only finite values")
        return arr

    def effect(self, X=None):
        if self._unsupported is not None:
            return self._unsupported
        return UnsupportedOperation(
            "%s.effect" % self._method_name,
            "the base meta-learner does not define an effect estimator",
        )

    def predict(self, X=None):
        return self.effect(X)

    def ate(self, X=None):
        values = self.effect(X)
        if is_unsupported(values):
            return values
        return float(np.mean(values))

    def score(self, Y, T, X=None):
        if self._unsupported is not None:
            return self._unsupported
        y = _check_outcome(Y)
        try:
            t, _ = _encode_treatment(T)
        except _UnsupportedTreatment as exc:
            return self._make_treatment_refusal(
                "%s.score" % self._method_name, exc
            )
        x = self._check_effect_X(X)
        if x.shape[0] != y.shape[0]:
            raise ValueError("X must have one row per observation")
        tau = self.effect(x)
        if is_unsupported(tau):
            return tau
        treated = t == 1.0
        if not np.any(treated) or not np.any(~treated):
            raise ValueError("T must contain both treatment levels")
        mu0 = float(np.mean(y[~treated] - tau[~treated]))
        mu1 = float(np.mean(y[treated] - tau[treated]))
        return 0.5 * (float(np.mean((y[~treated] - mu0) ** 2)) + float(np.mean((y[treated] - mu1) ** 2)))


class TLearner(_BaseMetaLearner):
    """T-learner: separate outcome regressions in control and treated arms."""

    _method_name = "t_learner"

    def __init__(self, models="linear"):
        self.models_spec = models

    def fit(self, Y, T, X=None):
        self._unsupported = None
        y = _check_outcome(Y)
        try:
            t, classes = _encode_treatment(T)
        except _UnsupportedTreatment as exc:
            return self._treatment_refusal(exc)
        x = _check_covariates(X, y.shape[0], "X")
        if not np.any(t == 0.0) or not np.any(t == 1.0):
            raise ValueError("T must contain both treatment levels")
        self.classes_ = classes
        self.models_ = _clone_models(self.models_spec, 2, _make_regressor, "models")
        for arm in (0, 1):
            mask = t == float(arm)
            if int(np.sum(mask)) < 2:
                raise ValueError("each treatment arm must contain at least two observations")
            self.models_[arm].fit(x[mask], y[mask])
        self._store_training(x, t, y)
        return self

    def effect(self, X=None):
        if self._unsupported is not None:
            return self._unsupported
        x = self._check_effect_X(X)
        return _linear_predict(self.models_[1], x) - _linear_predict(self.models_[0], x)


class SLearner(_BaseMetaLearner):
    """S-learner: one outcome model with treatment as a feature."""

    _method_name = "s_learner"

    def __init__(self, overall_model="linear"):
        self.overall_model_spec = overall_model

    def fit(self, Y, T, X=None):
        self._unsupported = None
        y = _check_outcome(Y)
        try:
            t, classes = _encode_treatment(T)
        except _UnsupportedTreatment as exc:
            return self._treatment_refusal(exc)
        if not np.any(t == 0.0) or not np.any(t == 1.0):
            raise ValueError("T must contain both treatment levels")
        if X is None:
            x = np.zeros((y.shape[0], 1), dtype=np.float64)
        else:
            x = _check_covariates(X, y.shape[0], "X")
        features = np.column_stack([x, 1.0 - t, t])
        model = _make_regressor(self.overall_model_spec, "overall_model")
        model.fit(features, y)
        self.overall_model_ = model
        self.classes_ = classes
        self._store_training(x, t, y)
        return self

    def effect(self, X=None):
        if self._unsupported is not None:
            return self._unsupported
        x = self._check_effect_X(X)
        ones = np.ones((x.shape[0], 1), dtype=np.float64)
        zeros = np.zeros((x.shape[0], 1), dtype=np.float64)
        treated = _linear_predict(self.overall_model_, np.hstack([x, zeros, ones]))
        control = _linear_predict(self.overall_model_, np.hstack([x, ones, zeros]))
        return treated - control


class XLearner(_BaseMetaLearner):
    """X-learner with imputed treatment effects and propensity weighting."""

    _method_name = "x_learner"

    def __init__(self, models="linear", cate_models=None, propensity_model="logistic"):
        self.models_spec = models
        self.cate_models_spec = cate_models
        self.propensity_spec = propensity_model

    def fit(self, Y, T, X=None):
        self._unsupported = None
        y = _check_outcome(Y)
        try:
            t, classes = _encode_treatment(T)
        except _UnsupportedTreatment as exc:
            return self._treatment_refusal(exc)
        x = _check_covariates(X, y.shape[0], "X")
        if not np.any(t == 0.0) or not np.any(t == 1.0):
            raise ValueError("T must contain both treatment levels")
        control = t == 0.0
        treated = t == 1.0
        if int(np.sum(control)) < 2 or int(np.sum(treated)) < 2:
            raise ValueError("each treatment arm must contain at least two observations")
        self.models_ = _clone_models(self.models_spec, 2, _make_regressor, "models")
        self.models_[0].fit(x[control], y[control])
        self.models_[1].fit(x[treated], y[treated])
        cate_source = self.models_spec if self.cate_models_spec is None else self.cate_models_spec
        cate_models = _clone_models(cate_source, 2, _make_regressor, "cate_models")
        tau0_model = cate_models[0]
        tau1_model = cate_models[1]
        imputed_on_controls = _linear_predict(self.models_[1], x[control]) - y[control]
        imputed_on_treated = y[treated] - _linear_predict(self.models_[0], x[treated])
        tau0_model.fit(x[control], imputed_on_controls)
        tau1_model.fit(x[treated], imputed_on_treated)
        propensity = _make_classifier(self.propensity_spec, "propensity_model")
        x_concat = np.concatenate([x[control], x[treated]], axis=0)
        t_concat = np.concatenate([t[control], t[treated]], axis=0)
        propensity.fit(x_concat, t_concat)
        self.cate_controls_model_ = tau0_model
        self.cate_treated_model_ = tau1_model
        self.cate_controls_models = [tau0_model]
        self.cate_treated_models = [tau1_model]
        self.propensity_model_ = propensity
        self.propensity_models = [propensity]
        self.classes_ = classes
        self._store_training(x, t, y)
        return self

    def effect(self, X=None):
        if self._unsupported is not None:
            return self._unsupported
        x = self._check_effect_X(X)
        propensity = _positive_proba(self.propensity_model_, x)
        tau0 = _linear_predict(self.cate_controls_model_, x)
        tau1 = _linear_predict(self.cate_treated_model_, x)
        return propensity * tau0 + (1.0 - propensity) * tau1


class DRLearner(_BaseMetaLearner):
    """Doubly robust learner with cross-fitted nuisance models.

    ``model_propensity`` estimates P(T=1|X), ``model_regression`` estimates
    E[Y|X,T], and ``model_final`` regresses the doubly robust outcome
    difference on X. The default configuration uses logistic regression,
    linear regression and two-fold cross-fitting as in EconML.
    """

    _method_name = "dr_learner"

    def __init__(self, model_propensity="logistic", model_regression="linear",
                 model_final="linear", n_folds=2, random_state=None,
                 min_propensity=1e-6, trimming_threshold=None, smpls=None,
                 n_rep=1, agg="mean", mc_agg=None):
        if not isinstance(min_propensity, (int, float)) or isinstance(min_propensity, bool):
            raise TypeError("min_propensity must be a number")
        if not (0.0 < float(min_propensity) < 0.5):
            raise ValueError("min_propensity must lie between 0 and 0.5")
        if isinstance(n_rep, bool) or int(n_rep) != n_rep or int(n_rep) < 1:
            raise ValueError("n_rep must be a positive integer")
        if mc_agg is not None:
            agg = mc_agg
        agg_key = str(agg).strip().lower()
        if agg_key not in ("mean", "median"):
            raise ValueError("agg must be 'mean' or 'median'")
        self.n_rep = int(n_rep)
        self.agg = agg_key
        if trimming_threshold is not None:
            if isinstance(trimming_threshold, bool) or not isinstance(trimming_threshold, (int, float)):
                if trimming_threshold != "auto":
                    raise TypeError("trimming_threshold must be a number, 'auto' or None")
                self.trimming_threshold = "auto"
            else:
                if not (0.0 <= float(trimming_threshold) < 0.5):
                    raise ValueError("trimming_threshold must lie between 0 and 0.5")
                self.trimming_threshold = float(trimming_threshold)
        else:
            self.trimming_threshold = None
        self.model_propensity_spec = model_propensity
        self.model_regression_spec = model_regression
        self.model_final_spec = model_final
        self.n_folds = int(n_folds)
        self.random_state = random_state
        self.min_propensity = float(min_propensity)
        self.trimming_threshold_ = None
        self.smpls_input = smpls
        self.n_rep_ = 1

    def fit(self, Y, T, X=None):
        self._unsupported = None
        y = _check_outcome(Y)
        try:
            t, classes = _encode_treatment(T)
        except _UnsupportedTreatment as exc:
            return self._treatment_refusal(exc)
        x = _check_covariates(X, y.shape[0], "X")
        if not np.any(t == 0.0) or not np.any(t == 1.0):
            raise ValueError("T must contain both treatment levels")
        propensity_template = _make_classifier(self.model_propensity_spec, "model_propensity")
        regression_template = _make_regressor(self.model_regression_spec, "model_regression")
        final_model = _make_regressor(self.model_final_spec, "model_final")
        smpls_by_rep = _normalize_smpls(
            self.smpls_input, y.shape[0], self.n_folds, self.n_rep,
            random_state=self.random_state,
        )
        if self.smpls_input is not None and self.n_rep != 1 and len(smpls_by_rep) != self.n_rep:
            raise ValueError("smpls repetitions must match n_rep")
        self.n_rep_ = len(smpls_by_rep)

        def crossfit_once(rep_smpls):
            raw_prop = np.full(y.shape[0], np.nan, dtype=np.float64)
            mu0_rep = np.full(y.shape[0], np.nan, dtype=np.float64)
            mu1_rep = np.full(y.shape[0], np.nan, dtype=np.float64)
            for train, test in rep_smpls:
                prop_model = clone_estimator(propensity_template)
                prop_model.fit(x[train], t[train])
                raw_prop[test] = _positive_proba(prop_model, x[test])
                outcome_model = clone_estimator(regression_template)
                x_train_t = np.column_stack([x[train], t[train]])
                outcome_model.fit(x_train_t, y[train])
                zeros = np.zeros((test.size, 1), dtype=np.float64)
                ones = np.ones((test.size, 1), dtype=np.float64)
                mu0_rep[test] = _linear_predict(outcome_model, np.hstack([x[test], zeros]))
                mu1_rep[test] = _linear_predict(outcome_model, np.hstack([x[test], ones]))
            return raw_prop, mu0_rep, mu1_rep

        raw_list = []
        mu0_list = []
        mu1_list = []
        for rep_smpls in smpls_by_rep:
            raw_rep, mu0_rep, mu1_rep = crossfit_once(rep_smpls)
            raw_list.append(raw_rep)
            mu0_list.append(mu0_rep)
            mu1_list.append(mu1_rep)
        stack_raw = np.vstack(raw_list)
        stack_mu0 = np.vstack(mu0_list)
        stack_mu1 = np.vstack(mu1_list)
        if self.agg == "median":
            raw_propensity = np.median(stack_raw, axis=0)
            mu0 = np.median(stack_mu0, axis=0)
            mu1 = np.median(stack_mu1, axis=0)
        else:
            raw_propensity = np.mean(stack_raw, axis=0)
            mu0 = np.mean(stack_mu0, axis=0)
            mu1 = np.mean(stack_mu1, axis=0)
        propensity = np.clip(raw_propensity, self.min_propensity, 1.0 - self.min_propensity)
        y0 = mu0 + (1.0 - t) * (y - mu0) / (1.0 - propensity)
        y1 = mu1 + t * (y - mu1) / propensity
        pseudo = y1 - y0
        keep = np.ones(y.shape[0], dtype=bool)
        threshold = None
        if self.trimming_threshold is not None:
            if self.trimming_threshold == "auto":
                threshold = _crump_threshold(raw_propensity)
            else:
                threshold = float(self.trimming_threshold)
            keep = (raw_propensity >= threshold) & (
                raw_propensity <= 1.0 - threshold
            )
        self.trimming_threshold_ = threshold
        self.n_samples_original_ = int(y.shape[0])
        self.n_samples_trimmed_ = int(np.sum(~keep))
        if int(np.sum(keep)) < 2:
            raise ValueError("too few observations remain after propensity trimming")
        final_model.fit(x[keep], pseudo[keep])
        self.model_final_ = final_model
        self.propensity_ = propensity
        self.propensity_raw_ = raw_propensity
        self.mu0_ = mu0
        self.mu1_ = mu1
        self.pseudo_outcomes_ = pseudo
        self.trim_mask_ = keep
        self.all_nuisance_predictions_ = {
            "ml_g0": stack_mu0,
            "ml_g1": stack_mu1,
            "ml_m": stack_raw,
        }
        self.nuisance_predictions_ = {
            "ml_g0": mu0,
            "ml_g1": mu1,
            "ml_m": propensity,
        }
        self.classes_ = classes
        self.smpls_ = smpls_by_rep
        self._store_training(x, t, y)
        return self

    def effect(self, X=None):
        if self._unsupported is not None:
            return self._unsupported
        x = self._check_effect_X(X)
        return _linear_predict(self.model_final_, x)