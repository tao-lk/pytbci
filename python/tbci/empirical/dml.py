"""Double machine learning estimators with Neyman orthogonal scores.

The implementations mirror the estimation equations and finite-sample
conventions of DoubleML-Python for PLR, IRM, PLIV and IIVM. All nuisance
regressions use ordinary least squares, ridge or logistic regression from
``tbci.empirical.learners`` by default, while any estimator implementing the
scikit-learn ``fit`` and ``predict`` protocol can be supplied as a learner.
"""

from __future__ import annotations

import math
import warnings
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from ._compat import as_float_1d, as_float_2d, format_float, format_pvalue
from ._distributions import normal_ppf
from ._resample import repeated_folds, repeated_stratified_folds
from ._result import EmpiricalResult
from ._unsupported import UnsupportedOperation
from .learners import (
    _is_classifier,
    _predict_proba_positive,
    clone_estimator,
    resolve_learner,
)


def _validate_vector_pair(y, d, x, allow_missing=False):
    y_arr = as_float_1d(y, "y")
    d_arr = as_float_1d(d, "d")
    x_arr = as_float_2d(x, "x")
    if not (y_arr.shape[0] == d_arr.shape[0] == x_arr.shape[0]):
        raise ValueError("y, d and x must have the same number of observations")
    if y_arr.shape[0] < 4:
        raise ValueError("at least four observations are required")
    if not allow_missing:
        if not np.all(np.isfinite(y_arr)):
            raise ValueError("y must contain only finite values")
        if not np.all(np.isfinite(d_arr)):
            raise ValueError("d must contain only finite values")
        if not np.all(np.isfinite(x_arr)):
            raise ValueError("x must contain only finite values")
    return y_arr, d_arr, x_arr


def _validate_binary(values, name):
    if not np.all((values == 0.0) | (values == 1.0)):
        raise ValueError("%s must be binary with values 0 and 1" % name)
    if np.unique(values).size != 2:
        raise ValueError("%s must contain both 0 and 1" % name)


def _validate_z(z, n, name="z"):
    z_arr = as_float_2d(z, name)
    if z_arr.shape[0] != n:
        raise ValueError("z must have the same number of observations as y")
    if not np.all(np.isfinite(z_arr)):
        raise ValueError("z must contain only finite values")
    if z_arr.shape[1] == 0:
        raise ValueError("z must contain at least one instrument")
    return z_arr


def _normalize_smpls(smpls, n, n_folds, n_rep, stratify=None, random_state=None):
    """Return nested folds indexed by repeat and fold."""
    if smpls is not None:
        raw = list(smpls)
        if raw and isinstance(raw[0], tuple) and len(raw[0]) == 2:
            nested = [raw]
        else:
            nested = [list(rep) for rep in raw]
        if not nested:
            raise ValueError("smpls must not be empty")
        normalized = []
        for rep in nested:
            if not rep:
                raise ValueError("each repetition must contain at least one fold")
            converted = []
            seen_test = np.zeros(n, dtype=bool)
            for item in rep:
                if not isinstance(item, tuple) or len(item) != 2:
                    raise ValueError("each fold must be a train and test tuple")
                train = np.asarray(item[0], dtype=np.int64).reshape(-1)
                test = np.asarray(item[1], dtype=np.int64).reshape(-1)
                if train.size == 0 or test.size == 0:
                    raise ValueError("train and test indices must not be empty")
                if np.any(train < 0) or np.any(train >= n) or np.any(test < 0) or np.any(test >= n):
                    raise ValueError("fold indices are out of bounds")
                if np.intersect1d(train, test).size:
                    raise ValueError("train and test indices must be disjoint")
                if seen_test[test].any():
                    raise ValueError("test indices must form a partition of all observations")
                seen_test[test] = True
                converted.append((np.sort(train), test))
            if not np.all(seen_test):
                raise ValueError("test indices must form a partition of all observations")
            normalized.append(converted)
        return normalized
    if int(n_folds) < 2:
        raise ValueError("n_folds must be at least 2")
    if int(n_rep) < 1:
        raise ValueError("n_rep must be at least 1")
    if n < int(n_folds):
        raise ValueError("n_folds cannot exceed the number of observations")
    if stratify is None:
        folds = repeated_folds(n, int(n_folds), int(n_rep), random_state)
    else:
        folds = repeated_stratified_folds(stratify, int(n_folds), int(n_rep), random_state)
    all_indices = np.arange(n, dtype=np.int64)
    nested = []
    for rep in range(folds.shape[0]):
        rep_folds = []
        for fold in range(int(n_folds)):
            test = all_indices[folds[rep] == fold]
            train = all_indices[folds[rep] != fold]
            rep_folds.append((train, test))
        nested.append(rep_folds)
    return nested


def _fold_ids(n, rep_smpls):
    ids = np.full(n, -1, dtype=np.int64)
    for index, (_, test) in enumerate(rep_smpls):
        ids[test] = index
    if np.any(ids < 0):
        raise ValueError("test indices must cover every observation")
    return ids


def _clone_fitted_fit_predict(estimator, x, y, train, test, method):
    fitted = clone_estimator(estimator)
    fitted.fit(x[train], y[train])
    if method == "predict_proba":
        prediction = _predict_proba_positive(fitted, x[test])
    else:
        prediction = np.asarray(fitted.predict(x[test]), dtype=np.float64).reshape(-1)
    return fitted, np.asarray(prediction, dtype=np.float64)


def _cv_predict(estimator, x, y, smpls, method="predict", tick=None):
    n = x.shape[0]
    preds = np.full(n, np.nan, dtype=np.float64)
    for train, test in smpls:
        _, values = _clone_fitted_fit_predict(estimator, x, y, train, test, method)
        preds[test] = values
        if tick is not None:
            tick()
    if not np.all(np.isfinite(preds)):
        raise ValueError("cross-fitted predictions contain non-finite values")
    return preds


def _progress_ticker(progress, label, total):
    from ..shared.progress import resolve_progress, report

    reporter = resolve_progress(progress, label)
    report(reporter, 0, total)
    state = {"done": 0}

    def tick():
        state["done"] += 1
        report(reporter, state["done"], total)

    return tick


def _conditional_smpls(smpls, binary_variable, level):
    selected = np.nonzero(binary_variable == float(level))[0]
    result = []
    for train, test in smpls:
        subset = np.intersect1d(selected, train)
        if subset.size == 0:
            raise ValueError("conditional training fold is empty for level %s" % level)
        result.append((subset, test))
    return result


def _normalize_ipw(propensity_score, treatment_indicator):
    mean_treat1 = float(np.mean(treatment_indicator / propensity_score))
    mean_treat0 = float(np.mean((1.0 - treatment_indicator) / (1.0 - propensity_score)))
    return (
        treatment_indicator * propensity_score * mean_treat1
        + (1.0 - treatment_indicator)
        * (1.0 - (1.0 - propensity_score) * mean_treat0)
    )


def _clip_propensity(preds, threshold):
    if not isinstance(threshold, (int, float)) or isinstance(threshold, bool):
        raise TypeError("trimming_threshold must be a number")
    threshold = float(threshold)
    if not (0.0 < threshold < 0.5):
        raise ValueError("trimming_threshold must lie between 0 and 0.5")
    return np.clip(preds, threshold, 1.0 - threshold), threshold


def _outcome_method(estimator, y, name):
    binary = bool(np.all((y == 0.0) | (y == 1.0)) and np.unique(y).size <= 2)
    if _is_classifier(estimator):
        if not binary:
            raise ValueError("%s is a classifier but the outcome is not binary 0/1" % name)
        return "predict_proba"
    return "predict"


def _resolve_outcome_learner(learner, name):
    if isinstance(learner, str):
        key = learner.lower()
        if key in ("logistic", "logit"):
            return resolve_learner(learner, "classifier")
        return resolve_learner(learner, "regressor")
    task = "classifier" if _is_classifier(learner) else "regressor"
    return resolve_learner(learner, task)


def _resolve_binary_learner(learner, binary, name, variable):
    is_classifier_spec = isinstance(learner, str) and learner.lower() in ("logistic", "logit")
    is_classifier_obj = not isinstance(learner, str) and _is_classifier(learner)
    if is_classifier_spec or is_classifier_obj:
        if not binary:
            raise ValueError(
                "%s is a classifier but %s is not binary with values 0 and 1" % (name, variable)
            )
        return resolve_learner(learner, "classifier")
    if isinstance(learner, str):
        return resolve_learner(learner, "regressor")
    return resolve_learner(learner, "regressor")


def _predict_method_for(estimator):
    return "predict_proba" if _is_classifier(estimator) else "predict"


def _score_estimate(psi_a, psi_b, fold_ids, procedure):
    n = psi_a.shape[0]
    if procedure == "dml2":
        denominator = float(np.mean(psi_a))
        if denominator == 0.0:
            raise ValueError("the score has zero mean derivative")
        theta = -float(np.mean(psi_b)) / denominator
    elif procedure == "dml1":
        estimates = []
        for fold in np.unique(fold_ids):
            mask = fold_ids == fold
            denominator = float(np.mean(psi_a[mask]))
            if denominator == 0.0:
                raise ValueError("the score has zero mean derivative in a fold")
            estimates.append(-float(np.mean(psi_b[mask])) / denominator)
        theta = float(np.mean(estimates))
    else:
        raise ValueError('dml_procedure must be "dml1" or "dml2"')
    if not math.isfinite(theta):
        raise ValueError("the causal parameter estimate is not finite")
    psi = psi_a * theta + psi_b
    derivative = float(np.mean(psi_a))
    if derivative == 0.0:
        raise ValueError("the score derivative is zero")
    gamma = float(np.mean(psi * psi))
    variance = gamma / (float(n) * derivative * derivative)
    if variance < 0.0 and variance > -1e-15:
        variance = 0.0
    se = math.sqrt(variance) if variance >= 0.0 else float("nan")
    return theta, se, psi


def _aggregate_repetitions(coefs, ses):
    coefs_arr = np.asarray(coefs, dtype=np.float64)
    ses_arr = np.asarray(ses, dtype=np.float64)
    if coefs_arr.shape[0] == 1:
        return float(coefs_arr[0]), float(ses_arr[0])
    theta = float(np.median(coefs_arr))
    upper = float(np.median(coefs_arr + 1.96 * ses_arr))
    return theta, (upper - theta) / 1.96


def _validate_irm_weights(weights, score, n, n_rep):
    if weights is None:
        return None
    if isinstance(weights, dict):
        if score != "ATE":
            raise ValueError("weights as a dictionary is only supported for ATE")
        if set(weights.keys()) != {"weights", "weights_bar"}:
            raise ValueError("weights must have keys weights and weights_bar")
        w = np.asarray(weights["weights"], dtype=np.float64)
        w_bar = np.asarray(weights["weights_bar"], dtype=np.float64)
        if w.ndim != 1 or w.shape[0] != n:
            raise ValueError("weights must have shape (%d,)" % n)
        if w_bar.ndim != 2 or w_bar.shape[0] != n or w_bar.shape[1] != n_rep:
            raise ValueError("weights_bar must have shape (%d, %d)" % (n, n_rep))
        if np.any(w < 0.0) or np.any(w_bar < 0.0) or w.sum() == 0.0 or w_bar.sum() == 0.0:
            raise ValueError("weights must be nonnegative with a positive sum")
        return {"weights": w, "weights_bar": w_bar}
    arr = np.asarray(weights, dtype=np.float64)
    if arr.ndim != 1 or arr.shape[0] != n:
        raise ValueError("weights must have shape (%d,)" % n)
    if np.any(arr < 0.0) or arr.sum() == 0.0:
        raise ValueError("weights must be nonnegative with a positive sum")
    if score == "ATTE" and not np.all((arr == 0.0) | (arr == 1.0)):
        raise ValueError("weights must be binary for the ATTE score")
    return {"weights": arr}


class DMLEstimate(EmpiricalResult):
    """Result container for double machine learning estimators."""

    def __init__(self, *, theta, se, nobs, method, score_name, procedure,
                 n_folds, n_rep, nuisance_predictions, fold_ids, smpls,
                 psi, psi_a, psi_b, all_coef, all_se, random_state,
                 extra=None):
        cov = np.asarray([[float(se) * float(se)]], dtype=np.float64)
        merged = dict(extra or {})
        merged.update({
            "score_name": str(score_name),
            "dml_procedure": str(procedure),
            "n_folds": int(n_folds),
            "n_rep": int(n_rep),
            "nuisance_predictions": nuisance_predictions,
            "fold_ids": fold_ids,
            "smpls": smpls,
            "psi": np.asarray(psi, dtype=np.float64),
            "psi_a": np.asarray(psi_a, dtype=np.float64),
            "psi_b": np.asarray(psi_b, dtype=np.float64),
            "all_coef": np.asarray(all_coef, dtype=np.float64),
            "all_se": np.asarray(all_se, dtype=np.float64),
            "random_state": random_state,
        })
        super(DMLEstimate, self).__init__(
            params=np.asarray([theta], dtype=np.float64),
            cov=cov,
            names=["theta"],
            nobs=nobs,
            df_resid=max(nobs - 1, 0),
            use_t=False,
            cov_type="dml",
            method=method,
            depname="y",
            extra=merged,
        )
        self.coef = float(theta)
        self.theta = float(theta)
        self.se = float(se)
        self.t_stat = float(self.tstats[0])
        self.pval = float(self.pvalues[0])
        crit = normal_ppf(0.975)
        self.ci = np.asarray([
            self.coef - crit * self.se,
            self.coef + crit * self.se,
        ], dtype=np.float64)

    def confint(self, level=0.95):
        return self.conf_int(level).reshape(-1)

    def summary(self, digits=4):
        lines = [
            "%s Estimation Summary" % self.method.upper(),
            "Score: %s" % self.score_name,
            "Procedure: %s" % self.dml_procedure,
            "Observations: %d" % self.nobs,
            "Folds: %d" % self.n_folds,
            "Repetitions: %d" % self.n_rep,
            "",
            "%-12s %12s %12s %12s %10s %12s %12s" % (
                "Variable", "Coef", "Std.Err", "z", "P>|z|", "Lower", "Upper",
            ),
            "-" * 86,
            "%-12s %12s %12s %12s %10s %12s %12s" % (
                "theta",
                format_float(self.coef, digits),
                format_float(self.se, digits),
                format_float(self.t_stat, digits),
                format_pvalue(self.pval),
                format_float(self.ci[0], digits),
                format_float(self.ci[1], digits),
            ),
        ]
        return "\n".join(lines)


class DoubleMLPLR(object):
    """Partially linear regression with cross-fitted nuisance functions.

    Parameters
    ----------
    y, d, x : array_like
        Outcome, policy variable and covariates.
    ml_l, ml_m : estimator or str
        Learners for E[Y|X] and E[D|X]. Strings ``"linear"`` and ``"ridge"``
        resolve to the native NumPy learners.
    ml_g : estimator or str, optional
        Learner for E[Y - theta D | X], required for the ``"IV-type"`` score.
    score : {"partialling out", "IV-type"}
        Neyman orthogonal score.
    n_folds, n_rep : int
        Cross-fitting folds and repetitions.
    dml_procedure : {"dml1", "dml2"}
        Fold-averaged or pooled score aggregation.
    smpls : list, optional
        Explicit folds, either a list of train/test tuples or a list of
        repetitions of such lists.
    random_state : int, optional
        Seed used only when ``smpls`` is not supplied.
    """

    def __init__(self, y, d, x, ml_l="linear", ml_m="linear", ml_g=None,
                 n_folds=5, n_rep=1, score="partialling out",
                 dml_procedure="dml2", smpls=None, random_state=None,
                 progress=None):
        self.y, self.d, self.x = _validate_vector_pair(y, d, x)
        if score not in ("partialling out", "IV-type"):
            raise ValueError('score must be "partialling out" or "IV-type"')
        if dml_procedure not in ("dml1", "dml2"):
            raise ValueError('dml_procedure must be "dml1" or "dml2"')
        if score == "IV-type" and ml_g is None:
            raise ValueError("ml_g is required for the IV-type score")
        self._unsupported = None
        binary_y = bool(np.all((self.y == 0.0) | (self.y == 1.0)) and np.unique(self.y).size <= 2)
        binary_d = bool(np.all((self.d == 0.0) | (self.d == 1.0)) and np.unique(self.d).size <= 2)
        if score == "IV-type" and binary_y:
            self._unsupported = UnsupportedOperation(
                "DoubleMLPLR.fit",
                "the IV-type score is not defined for an additive probability "
                "outcome model with binary y",
                alternatives=[
                    'use score="partialling out"',
                    "use DoubleMLIRM for a binary outcome",
                ],
                supported_options=["partialling out"],
            )
        self.score = score
        self.ml_l = _resolve_binary_learner(ml_l, binary_y, "ml_l", "the outcome")
        self.ml_m = _resolve_binary_learner(ml_m, binary_d, "ml_m", "the treatment")
        self.l_method = _predict_method_for(self.ml_l)
        self.m_method = _predict_method_for(self.ml_m)
        self.ml_g = None
        if score == "IV-type":
            self.ml_g = resolve_learner(ml_g, "regressor")
        elif ml_g is not None:
            warnings.warn(
                "ml_g is ignored for the partialling out score",
                RuntimeWarning,
                stacklevel=2,
            )
        if _is_classifier(self.ml_l):
            warnings.warn(
                "ml_l was identified as a classifier; fitting an additive probability model for the binary outcome",
                RuntimeWarning,
                stacklevel=2,
            )
        self.n_folds = int(n_folds)
        self.n_rep = int(n_rep)
        self.dml_procedure = dml_procedure
        self.smpls_input = smpls
        self.random_state = random_state
        self.progress = progress

    def fit(self):
        if self._unsupported is not None:
            return self._unsupported
        n = self.y.shape[0]
        smpls_by_rep = _normalize_smpls(
            self.smpls_input, n, self.n_folds, self.n_rep,
            random_state=self.random_state,
        )
        calls = 3 if self.score == "IV-type" else 2
        tick = _progress_ticker(
            self.progress, "DoubleMLPLR",
            sum(len(rep) for rep in smpls_by_rep) * calls,
        )
        coefs = []
        ses = []
        predictions_all = []
        fold_ids_all = []
        psi_all = []
        psi_a_all = []
        psi_b_all = []
        for rep_smpls in smpls_by_rep:
            l_hat = _cv_predict(self.ml_l, self.x, self.y, rep_smpls, self.l_method, tick)
            m_hat = _cv_predict(self.ml_m, self.x, self.d, rep_smpls, self.m_method, tick)
            g_hat = None
            if self.score == "IV-type":
                v_initial = self.d - m_hat
                psi_a_initial = -v_initial * v_initial
                psi_b_initial = v_initial * (self.y - l_hat)
                theta_initial = -float(np.mean(psi_b_initial)) / float(np.mean(psi_a_initial))
                g_hat = _cv_predict(
                    self.ml_g, self.x, self.y - theta_initial * self.d,
                    rep_smpls, "predict", tick,
                )
            v_hat = self.d - m_hat
            if self.score == "partialling out":
                u_hat = self.y - l_hat
                psi_a = -v_hat * v_hat
                psi_b = v_hat * u_hat
            else:
                psi_a = -v_hat * self.d
                psi_b = v_hat * (self.y - g_hat)
            fold_ids = _fold_ids(n, rep_smpls)
            theta, se, psi = _score_estimate(psi_a, psi_b, fold_ids, self.dml_procedure)
            coefs.append(theta)
            ses.append(se)
            psi_all.append(psi)
            psi_a_all.append(psi_a)
            psi_b_all.append(psi_b)
            fold_ids_all.append(fold_ids)
            predictions_all.append({
                "ml_l": l_hat,
                "ml_m": m_hat,
                "ml_g": g_hat,
            })
        theta, se = _aggregate_repetitions(coefs, ses)
        return DMLEstimate(
            theta=theta,
            se=se,
            nobs=n,
            method="plr",
            score_name=self.score,
            procedure=self.dml_procedure,
            n_folds=len(smpls_by_rep[0]),
            n_rep=len(smpls_by_rep),
            nuisance_predictions=predictions_all,
            fold_ids=fold_ids_all,
            smpls=smpls_by_rep,
            psi=psi_all[0],
            psi_a=psi_a_all[0],
            psi_b=psi_b_all[0],
            all_coef=coefs,
            all_se=ses,
            random_state=self.random_state,
            extra={
                "all_psi": psi_all,
                "all_psi_a": psi_a_all,
                "all_psi_b": psi_b_all,
                "sensitivity_y": self.y,
                "sensitivity_d": self.d,
            },
        )


class DoubleMLIRM(object):
    """Interactive regression model for ATE and ATTE with binary treatment."""

    def __init__(self, y, d, x, ml_g="linear", ml_m="logistic",
                 n_folds=5, n_rep=1, score="ATE", weights=None,
                 normalize_ipw=False, trimming_threshold=1e-2,
                 dml_procedure="dml2", smpls=None, random_state=None,
                 progress=None):
        self.y, self.d, self.x = _validate_vector_pair(y, d, x)
        _validate_binary(self.d, "d")
        score_upper = str(score).upper()
        if score_upper not in ("ATE", "ATTE"):
            raise ValueError('score must be "ATE" or "ATTE"')
        if dml_procedure not in ("dml1", "dml2"):
            raise ValueError('dml_procedure must be "dml1" or "dml2"')
        if not isinstance(normalize_ipw, bool):
            raise TypeError("normalize_ipw must be boolean")
        _clip_propensity(np.asarray([0.5]), trimming_threshold)
        self.score = score_upper
        self.ml_g = _resolve_outcome_learner(ml_g, "ml_g")
        self.ml_m = resolve_learner(ml_m, "classifier")
        self.g_method = _outcome_method(self.ml_g, self.y, "ml_g")
        self.weights = weights
        self.normalize_ipw = normalize_ipw
        self.trimming_threshold = float(trimming_threshold)
        self.n_folds = int(n_folds)
        self.n_rep = int(n_rep)
        self.dml_procedure = dml_procedure
        self.smpls_input = smpls
        self.random_state = random_state
        self.progress = progress

    def fit(self):
        n = self.y.shape[0]
        smpls_by_rep = _normalize_smpls(
            self.smpls_input, n, self.n_folds, self.n_rep,
            stratify=self.d, random_state=self.random_state,
        )
        tick = _progress_ticker(
            self.progress, "DoubleMLIRM",
            sum(len(rep) for rep in smpls_by_rep) * 3,
        )
        weights = _validate_irm_weights(self.weights, self.score, n, len(smpls_by_rep))
        if weights is None:
            weights = {"weights": np.ones(n, dtype=np.float64)}
        coefs = []
        ses = []
        predictions_all = []
        fold_ids_all = []
        psi_all = []
        psi_a_all = []
        psi_b_all = []
        weights_all = []
        for rep_index, rep_smpls in enumerate(smpls_by_rep):
            smpls_0 = _conditional_smpls(rep_smpls, self.d, 0.0)
            smpls_1 = _conditional_smpls(rep_smpls, self.d, 1.0)
            g0_hat = _cv_predict(self.ml_g, self.x, self.y, smpls_0, self.g_method, tick)
            g1_hat = _cv_predict(self.ml_g, self.x, self.y, smpls_1, self.g_method, tick)
            m_raw = _cv_predict(self.ml_m, self.x, self.d, rep_smpls, "predict_proba", tick)
            m_hat, _ = _clip_propensity(m_raw, self.trimming_threshold)
            if self.normalize_ipw:
                m_adj = _normalize_ipw(m_hat, self.d)
            else:
                m_adj = m_hat
            w_base = weights["weights"]
            if self.score == "ATE":
                w = w_base
                if "weights_bar" in weights:
                    w_bar = weights["weights_bar"][:, rep_index]
                else:
                    w_bar = w
            else:
                subgroup = w_base * self.d
                probability = float(np.mean(subgroup))
                if probability == 0.0:
                    raise ValueError("the ATTE subgroup has zero probability")
                w = subgroup / probability
                w_bar = m_adj * w_base / probability
            u1 = self.y - g1_hat
            u0 = self.y - g0_hat
            psi_b = w * (g1_hat - g0_hat) + w_bar * (
                self.d * u1 / m_adj - (1.0 - self.d) * u0 / (1.0 - m_adj)
            )
            psi_a = -w / float(np.mean(w))
            fold_ids = _fold_ids(n, rep_smpls)
            theta, se, psi = _score_estimate(psi_a, psi_b, fold_ids, self.dml_procedure)
            coefs.append(theta)
            ses.append(se)
            psi_all.append(psi)
            psi_a_all.append(psi_a)
            psi_b_all.append(psi_b)
            fold_ids_all.append(fold_ids)
            weights_all.append({
                "weights": np.asarray(w, dtype=np.float64),
                "weights_bar": np.asarray(w_bar, dtype=np.float64),
            })
            predictions_all.append({
                "ml_g0": g0_hat,
                "ml_g1": g1_hat,
                "ml_m": m_adj,
            })
        theta, se = _aggregate_repetitions(coefs, ses)
        return DMLEstimate(
            theta=theta,
            se=se,
            nobs=n,
            method="irm",
            score_name=self.score,
            procedure=self.dml_procedure,
            n_folds=len(smpls_by_rep[0]),
            n_rep=len(smpls_by_rep),
            nuisance_predictions=predictions_all,
            fold_ids=fold_ids_all,
            smpls=smpls_by_rep,
            psi=psi_all[0],
            psi_a=psi_a_all[0],
            psi_b=psi_b_all[0],
            all_coef=coefs,
            all_se=ses,
            random_state=self.random_state,
            extra={
                "all_psi": psi_all,
                "all_psi_a": psi_a_all,
                "all_psi_b": psi_b_all,
                "irm_weights": weights_all,
                "sensitivity_y": self.y,
                "sensitivity_d": self.d,
            },
        )


class DoubleMLPLIV(object):
    """Partially linear instrumental-variable regression.

    ``partial_x`` and ``partial_z`` mirror DoubleMLPLIV variants. The default
    is the partial-X score with one or several instruments.
    """

    def __init__(self, y, d, x, z, ml_l=None, ml_m=None, ml_r=None, ml_g=None,
                 n_folds=5, n_rep=1, score="partialling out",
                 partial_x=True, partial_z=False, dml_procedure="dml2",
                 smpls=None, random_state=None, progress=None):
        self.y, self.d, self.x = _validate_vector_pair(y, d, x)
        self.z = _validate_z(z, self.y.shape[0])
        if score not in ("partialling out", "IV-type"):
            raise ValueError('score must be "partialling out" or "IV-type"')
        if dml_procedure not in ("dml1", "dml2"):
            raise ValueError('dml_procedure must be "dml1" or "dml2"')
        self._unsupported = None
        self.partial_x = bool(partial_x)
        self.partial_z = bool(partial_z)
        if not self.partial_x and not self.partial_z:
            raise ValueError("at least one of partial_x and partial_z must be True")
        if (not self.partial_x) or (self.partial_z):
            if score != "partialling out":
                variant = "partial-Z" if self.partial_z and not self.partial_x else "partial-XZ"
                self._unsupported = UnsupportedOperation(
                    "DoubleMLPLIV.fit",
                    "%s PLIV supports only the partialling out score" % variant,
                    alternatives=['use score="partialling out"', "set partial_z=False"],
                    supported_options=["partialling out"],
                )
        elif self.z.shape[1] > 1 and score == "IV-type":
            self._unsupported = UnsupportedOperation(
                "DoubleMLPLIV.fit",
                "the partial-X IV-type score is implemented for a single instrument",
                alternatives=['use score="partialling out" for multiple instruments'],
                supported_options=["partialling out", "single-instrument IV-type"],
            )
        if self._unsupported is not None:
            self.ml_l = None
            self.ml_m = None
            self.ml_r = None
            self.ml_g = None
        elif self.partial_x and not self.partial_z:
            if ml_l is None or ml_m is None or ml_r is None:
                raise ValueError("partial-X PLIV requires ml_l, ml_m and ml_r")
            if score == "IV-type" and ml_g is None:
                raise ValueError("ml_g is required for the IV-type score")
            self.ml_l = resolve_learner(ml_l, "regressor")
            self.ml_m = resolve_learner(ml_m, "regressor")
            self.ml_r = resolve_learner(ml_r, "regressor")
            self.ml_g = resolve_learner(ml_g, "regressor") if score == "IV-type" else None
        elif self.partial_z and not self.partial_x:
            if ml_r is None:
                raise ValueError("partial-Z PLIV requires ml_r")
            self.ml_l = None
            self.ml_m = None
            self.ml_r = resolve_learner(ml_r, "regressor")
            self.ml_g = None
        else:
            if ml_l is None or ml_m is None or ml_r is None:
                raise ValueError("partial-XZ PLIV requires ml_l, ml_m and ml_r")
            self.ml_l = resolve_learner(ml_l, "regressor")
            self.ml_m = resolve_learner(ml_m, "regressor")
            self.ml_r = resolve_learner(ml_r, "regressor")
            self.ml_g = None
        self.score = score
        self.n_folds = int(n_folds)
        self.n_rep = int(n_rep)
        self.dml_procedure = dml_procedure
        self.smpls_input = smpls
        self.random_state = random_state
        self.progress = progress

    def _fit_partial_x(self, rep_smpls, tick=None):
        l_hat = _cv_predict(self.ml_l, self.x, self.y, rep_smpls, "predict", tick)
        if self.z.shape[1] == 1:
            z_col = self.z[:, 0]
            m_hat = _cv_predict(self.ml_m, self.x, z_col, rep_smpls, "predict", tick)
            r_hat = _cv_predict(self.ml_r, self.x, self.d, rep_smpls, "predict", tick)
            g_hat = None
            if self.score == "IV-type":
                v_hat = z_col - m_hat
                w_hat = self.d - r_hat
                psi_a_init = -w_hat * v_hat
                psi_b_init = v_hat * (self.y - l_hat)
                theta_init = -float(np.mean(psi_b_init)) / float(np.mean(psi_a_init))
                g_hat = _cv_predict(
                    self.ml_g, self.x, self.y - theta_init * self.d,
                    rep_smpls, "predict", tick,
                )
            v_hat = z_col - m_hat
            w_hat = self.d - r_hat
            if self.score == "partialling out":
                psi_a = -w_hat * v_hat
                psi_b = v_hat * (self.y - l_hat)
            else:
                psi_a = -v_hat * self.d
                psi_b = v_hat * (self.y - g_hat)
            predictions = {
                "ml_l": l_hat,
                "ml_m": m_hat,
                "ml_r": r_hat,
                "ml_g": g_hat,
            }
        else:
            m_hat = np.empty_like(self.z)
            for column in range(self.z.shape[1]):
                m_hat[:, column] = _cv_predict(
                    self.ml_m, self.x, self.z[:, column], rep_smpls, "predict", tick,
                )
            r_hat = _cv_predict(self.ml_r, self.x, self.d, rep_smpls, "predict", tick)
            v_hat = self.z - m_hat
            w_hat = self.d - r_hat
            design = np.column_stack([np.ones(v_hat.shape[0], dtype=np.float64), v_hat])
            projection = np.linalg.lstsq(design, w_hat, rcond=None)[0]
            r_hat_tilde = design @ projection
            psi_a = -w_hat * r_hat_tilde
            psi_b = r_hat_tilde * (self.y - l_hat)
            g_hat = None
            predictions = {
                "ml_l": l_hat,
                "ml_m": m_hat,
                "ml_r": r_hat,
                "ml_g": None,
            }
        return psi_a, psi_b, predictions

    def _fit_partial_z(self, rep_smpls, tick=None):
        xz = np.hstack([self.x, self.z])
        r_hat = _cv_predict(self.ml_r, xz, self.d, rep_smpls, "predict", tick)
        psi_a = -r_hat * self.d
        psi_b = r_hat * self.y
        predictions = {"ml_l": None, "ml_m": None, "ml_r": r_hat, "ml_g": None}
        return psi_a, psi_b, predictions

    def _fit_partial_xz(self, rep_smpls, tick=None):
        n = self.y.shape[0]
        l_hat = _cv_predict(self.ml_l, self.x, self.y, rep_smpls, "predict", tick)
        xz = np.hstack([self.x, self.z])
        m_hat = np.full(n, np.nan, dtype=np.float64)
        m_tilde = np.full(n, np.nan, dtype=np.float64)
        for train, test in rep_smpls:
            m_model = clone_estimator(self.ml_m)
            m_model.fit(xz[train], self.d[train])
            m_hat[test] = np.asarray(m_model.predict(xz[test]), dtype=np.float64).reshape(-1)
            m_train_pred = np.asarray(m_model.predict(xz[train]), dtype=np.float64).reshape(-1)
            r_model = clone_estimator(self.ml_r)
            r_model.fit(self.x[train], m_train_pred)
            m_tilde[test] = np.asarray(r_model.predict(self.x[test]), dtype=np.float64).reshape(-1)
            if tick is not None:
                tick()
        if not np.all(np.isfinite(m_hat)) or not np.all(np.isfinite(m_tilde)):
            raise ValueError("cross-fitted predictions contain non-finite values")
        u_hat = self.y - l_hat
        w_hat = self.d - m_tilde
        difference = m_hat - m_tilde
        psi_a = -w_hat * difference
        psi_b = difference * u_hat
        predictions = {
            "ml_l": l_hat,
            "ml_m": m_hat,
            "ml_r": m_tilde,
            "ml_g": None,
        }
        return psi_a, psi_b, predictions

    def fit(self):
        if self._unsupported is not None:
            return self._unsupported
        n = self.y.shape[0]
        smpls_by_rep = _normalize_smpls(
            self.smpls_input, n, self.n_folds, self.n_rep,
            random_state=self.random_state,
        )
        coefs = []
        ses = []
        predictions_all = []
        fold_ids_all = []
        psi_all = []
        psi_a_all = []
        psi_b_all = []
        if self.partial_x and self.partial_z:
            calls = 2
        elif self.partial_z:
            calls = 1
        elif self.z.shape[1] == 1:
            calls = 4 if self.score == "IV-type" else 3
        else:
            calls = 2 + self.z.shape[1]
        tick = _progress_ticker(
            self.progress, "DoubleMLPLIV",
            sum(len(rep) for rep in smpls_by_rep) * calls,
        )
        for rep_smpls in smpls_by_rep:
            if self.partial_x and self.partial_z:
                psi_a, psi_b, predictions = self._fit_partial_xz(rep_smpls, tick)
            elif self.partial_z:
                psi_a, psi_b, predictions = self._fit_partial_z(rep_smpls, tick)
            else:
                psi_a, psi_b, predictions = self._fit_partial_x(rep_smpls, tick)
            fold_ids = _fold_ids(n, rep_smpls)
            theta, se, psi = _score_estimate(psi_a, psi_b, fold_ids, self.dml_procedure)
            coefs.append(theta)
            ses.append(se)
            psi_all.append(psi)
            psi_a_all.append(psi_a)
            psi_b_all.append(psi_b)
            fold_ids_all.append(fold_ids)
            predictions_all.append(predictions)
        theta, se = _aggregate_repetitions(coefs, ses)
        variant = "partial_xz" if (self.partial_x and self.partial_z) else (
            "partial_z" if self.partial_z else "partial_x"
        )
        return DMLEstimate(
            theta=theta,
            se=se,
            nobs=n,
            method="pliv",
            score_name=self.score,
            procedure=self.dml_procedure,
            n_folds=len(smpls_by_rep[0]),
            n_rep=len(smpls_by_rep),
            nuisance_predictions=predictions_all,
            fold_ids=fold_ids_all,
            smpls=smpls_by_rep,
            psi=psi_all[0],
            psi_a=psi_a_all[0],
            psi_b=psi_b_all[0],
            all_coef=coefs,
            all_se=ses,
            random_state=self.random_state,
            extra={
                "pliv_variant": variant,
                "all_psi": psi_all,
                "all_psi_a": psi_a_all,
                "all_psi_b": psi_b_all,
            },
        )


class DoubleMLIIVM(object):
    """Interactive instrumental-variable model for the LATE with binary D and Z."""

    def __init__(self, y, d, x, z, ml_g="linear", ml_m="logistic",
                 ml_r="logistic", n_folds=5, n_rep=1, score="LATE",
                 subgroups=None, normalize_ipw=False, trimming_threshold=1e-2,
                 dml_procedure="dml2", smpls=None, random_state=None,
                 progress=None):
        self.y, self.d, self.x = _validate_vector_pair(y, d, x)
        _validate_binary(self.d, "d")
        z_mat = _validate_z(z, self.y.shape[0])
        if z_mat.shape[1] != 1:
            raise ValueError("IIVM requires exactly one binary instrument")
        self.z = z_mat[:, 0]
        _validate_binary(self.z, "z")
        if score != "LATE":
            raise ValueError('score must be "LATE"')
        if dml_procedure not in ("dml1", "dml2"):
            raise ValueError('dml_procedure must be "dml1" or "dml2"')
        if subgroups is None:
            subgroups = {"always_takers": True, "never_takers": True}
        if not isinstance(subgroups, dict) or set(subgroups.keys()) != {"always_takers", "never_takers"}:
            raise ValueError("subgroups must contain always_takers and never_takers")
        if not isinstance(subgroups["always_takers"], bool) or not isinstance(subgroups["never_takers"], bool):
            raise TypeError("subgroup flags must be boolean")
        if not isinstance(normalize_ipw, bool):
            raise TypeError("normalize_ipw must be boolean")
        _clip_propensity(np.asarray([0.5]), trimming_threshold)
        self.score = "LATE"
        self.ml_g = _resolve_outcome_learner(ml_g, "ml_g")
        self.ml_m = resolve_learner(ml_m, "classifier")
        self.ml_r = resolve_learner(ml_r, "classifier")
        self.g_method = _outcome_method(self.ml_g, self.y, "ml_g")
        self.subgroups = dict(subgroups)
        self.normalize_ipw = normalize_ipw
        self.trimming_threshold = float(trimming_threshold)
        self.n_folds = int(n_folds)
        self.n_rep = int(n_rep)
        self.dml_procedure = dml_procedure
        self.smpls_input = smpls
        self.random_state = random_state
        self.progress = progress

    def fit(self):
        n = self.y.shape[0]
        stratify = self.d + 2.0 * self.z
        smpls_by_rep = _normalize_smpls(
            self.smpls_input, n, self.n_folds, self.n_rep,
            stratify=stratify, random_state=self.random_state,
        )
        calls = 3 + int(self.subgroups["always_takers"]) + int(self.subgroups["never_takers"])
        tick = _progress_ticker(
            self.progress, "DoubleMLIIVM",
            sum(len(rep) for rep in smpls_by_rep) * calls,
        )
        coefs = []
        ses = []
        predictions_all = []
        fold_ids_all = []
        psi_all = []
        psi_a_all = []
        psi_b_all = []
        for rep_smpls in smpls_by_rep:
            smpls_z0 = _conditional_smpls(rep_smpls, self.z, 0.0)
            smpls_z1 = _conditional_smpls(rep_smpls, self.z, 1.0)
            g0_hat = _cv_predict(self.ml_g, self.x, self.y, smpls_z0, self.g_method, tick)
            g1_hat = _cv_predict(self.ml_g, self.x, self.y, smpls_z1, self.g_method, tick)
            m_raw = _cv_predict(self.ml_m, self.x, self.z, rep_smpls, "predict_proba", tick)
            m_hat, _ = _clip_propensity(m_raw, self.trimming_threshold)
            if self.normalize_ipw:
                m_adj = _normalize_ipw(m_hat, self.z)
            else:
                m_adj = m_hat
            if self.subgroups["always_takers"]:
                r0_hat = _cv_predict(self.ml_r, self.x, self.d, smpls_z0, "predict_proba", tick)
            else:
                r0_hat = np.zeros(n, dtype=np.float64)
            if self.subgroups["never_takers"]:
                r1_hat = _cv_predict(self.ml_r, self.x, self.d, smpls_z1, "predict_proba", tick)
            else:
                r1_hat = np.ones(n, dtype=np.float64)
            u0 = self.y - g0_hat
            u1 = self.y - g1_hat
            w0 = self.d - r0_hat
            w1 = self.d - r1_hat
            psi_b = (
                g1_hat - g0_hat
                + self.z * u1 / m_adj
                - (1.0 - self.z) * u0 / (1.0 - m_adj)
            )
            psi_a = -(
                r1_hat - r0_hat
                + self.z * w1 / m_adj
                - (1.0 - self.z) * w0 / (1.0 - m_adj)
            )
            fold_ids = _fold_ids(n, rep_smpls)
            theta, se, psi = _score_estimate(psi_a, psi_b, fold_ids, self.dml_procedure)
            coefs.append(theta)
            ses.append(se)
            psi_all.append(psi)
            psi_a_all.append(psi_a)
            psi_b_all.append(psi_b)
            fold_ids_all.append(fold_ids)
            predictions_all.append({
                "ml_g0": g0_hat,
                "ml_g1": g1_hat,
                "ml_m": m_adj,
                "ml_r0": r0_hat,
                "ml_r1": r1_hat,
            })
        theta, se = _aggregate_repetitions(coefs, ses)
        return DMLEstimate(
            theta=theta,
            se=se,
            nobs=n,
            method="iivm",
            score_name=self.score,
            procedure=self.dml_procedure,
            n_folds=len(smpls_by_rep[0]),
            n_rep=len(smpls_by_rep),
            nuisance_predictions=predictions_all,
            fold_ids=fold_ids_all,
            smpls=smpls_by_rep,
            psi=psi_all[0],
            psi_a=psi_a_all[0],
            psi_b=psi_b_all[0],
            all_coef=coefs,
            all_se=ses,
            random_state=self.random_state,
            extra={
                "subgroups": dict(self.subgroups),
                "all_psi": psi_all,
                "all_psi_a": psi_a_all,
                "all_psi_b": psi_b_all,
            },
        )