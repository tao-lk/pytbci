"""Pure NumPy honest forests for causal effect heterogeneity.

The split rule follows the generalized random forest moment-loss criterion:
at each node the gradient and Hessian of the orthogonalized moment are
evaluated at the node parameter, and candidate splits maximize the reduction
in the second-order moment objective. Trees are grown on a split subsample
and leaf parameters are estimated on a disjoint estimation subsample when
``honest=True``. The forest uses deterministic NumPy sampling with an
explicit seed and never imports scikit-learn or compiled GRF extensions.
"""

from __future__ import annotations

import math

import numpy as np

from ._compat import as_float_1d, as_float_2d
from ._unsupported import UnsupportedOperation
from .learners import LinearRegression, LogisticRegression


def _resolve_max_features(max_features, p):
    if max_features is None:
        return p
    if isinstance(max_features, str):
        key = max_features.strip().lower()
        if key == "sqrt":
            return max(1, int(math.sqrt(p)))
        if key == "log2":
            return max(1, int(math.log2(p))) if p > 1 else 1
        raise ValueError("max_features must be None, an int, a float in (0, 1], 'sqrt' or 'log2'")
    if isinstance(max_features, bool):
        raise ValueError("max_features must not be boolean")
    if isinstance(max_features, (int, np.integer)):
        if int(max_features) < 1:
            raise ValueError("max_features must be positive")
        return min(p, int(max_features))
    if isinstance(max_features, (float, np.floating)):
        if not 0.0 < float(max_features) <= 1.0:
            raise ValueError("max_features fraction must lie in (0, 1]")
        return max(1, int(math.ceil(float(max_features) * p)))
    raise ValueError("invalid max_features")


def _valid_fraction(value, name, low_open=False):
    if isinstance(value, bool) or not isinstance(value, (int, float, np.floating)):
        raise ValueError("%s must be a number" % name)
    value = float(value)
    if low_open:
        if not (value > 0.0 and value <= 1.0):
            raise ValueError("%s must lie in (0, 1]" % name)
    else:
        if not (value >= 0.0 and value <= 1.0):
            raise ValueError("%s must lie in [0, 1]" % name)
    return value


def _check_positive_int(value, name):
    if isinstance(value, bool) or int(value) != value or int(value) < 1:
        raise ValueError("%s must be a positive integer" % name)
    return int(value)


def _node_solve_scalar(H, D0):
    total_h = float(H.sum())
    if total_h <= 1e-12:
        return 0.0
    return float(D0.sum() / total_h)


def _node_solve_matrix(H, D0, ridge):
    k = H.shape[0]
    try:
        beta = np.linalg.solve(H + ridge * np.eye(k), D0)
    except np.linalg.LinAlgError:
        beta = np.linalg.pinv(H + ridge * np.eye(k)) @ D0
    if not np.all(np.isfinite(beta)):
        beta = np.zeros(k, dtype=np.float64)
    return beta


class _Leaf(object):
    __slots__ = ("value", "var", "is_leaf", "feature", "threshold", "left", "right", "n")

    def __init__(self, value, var=0.0, n=0):
        self.value = value
        self.var = var
        self.is_leaf = True
        self.feature = -1
        self.threshold = 0.0
        self.left = None
        self.right = None
        self.n = n

    def __repr__(self):
        return "_Leaf(value=%r, n=%d)" % (self.value, self.n)


class _Split(object):
    __slots__ = ("value", "var", "is_leaf", "feature", "threshold", "left", "right", "n")

    def __init__(self, feature, threshold, left, right, n):
        self.value = None
        self.var = 0.0
        self.is_leaf = False
        self.feature = int(feature)
        self.threshold = float(threshold)
        self.left = left
        self.right = right
        self.n = n

    def __repr__(self):
        return "_Split(feature=%d, threshold=%r, n=%d)" % (
            self.feature, self.threshold, self.n
        )


class _HonestForest(object):
    """Internal forest engine shared by causal and linear-moment forests."""

    def __init__(
        self,
        *,
        mode,
        n_estimators=100,
        min_samples_leaf=5,
        max_depth=None,
        max_features=None,
        honest=True,
        subsample_fraction=0.5,
        random_state=None,
        ridge=1e-8,
        min_samples_split=2,
    ):
        if mode not in ("causal", "linear"):
            raise ValueError("mode must be 'causal' or 'linear'")
        self.mode = mode
        self.n_estimators = _check_positive_int(n_estimators, "n_estimators")
        self.min_samples_leaf = _check_positive_int(min_samples_leaf, "min_samples_leaf")
        self.min_samples_split = _check_positive_int(min_samples_split, "min_samples_split")
        if max_depth is not None:
            max_depth = _check_positive_int(max_depth, "max_depth")
        self.max_depth = max_depth
        self.max_features = max_features
        self.honest = bool(honest)
        self.subsample_fraction = _valid_fraction(
            subsample_fraction, "subsample_fraction", low_open=True
        )
        self.random_state = random_state
        self.ridge = float(ridge)
        if self.ridge < 0.0:
            raise ValueError("ridge must be non-negative")
        self.trees_ = []
        self.n_features_in_ = 0
        self.feature_names_ = None
        self.n_train_ = 0
        self.n_estimators_ = 0
        self._H_all = None
        self._G_all = None

    def _moment(self, Y_res, T_res, X_aug):
        if self.mode == "causal":
            H = T_res * T_res
            D0 = T_res * Y_res
            return D0, H
        Z = T_res[:, None] * X_aug
        H = Z[:, :, None] * Z[:, None, :]
        D0 = Z * Y_res[:, None]
        return D0, H

    def _solve_node(self, D0, H):
        if self.mode == "causal":
            return _node_solve_scalar(H, D0)
        return _node_solve_matrix(H, D0, self.ridge)

    def _node_gradient(self, D0, H, beta):
        if self.mode == "causal":
            return D0 - H * beta
        return D0 - np.einsum("kij,j->ki", H, beta)

    def _leaf_fit(self, split_idx, est_idx, Y_res, T_res, X_feat, X_aug):
        if est_idx.size == 0:
            est_idx = split_idx
        if self.mode == "causal":
            h_e = self._H_all[est_idx]
            g_e = self._G_all[est_idx]
            total_h = float(h_e.sum())
            if total_h <= 1e-12:
                beta = 0.0
                var = float("nan")
            else:
                beta = float(g_e.sum() / total_h)
                resid = Y_res[est_idx] - beta * T_res[est_idx]
                meat = float((h_e * (resid * resid)).sum())
                var = meat / (total_h * total_h)
                if not math.isfinite(var):
                    var = float("nan")
            return _Leaf(beta, var=var, n=int(est_idx.size))
        D0_e, H_e = self._moment(Y_res[est_idx], T_res[est_idx], X_aug[est_idx])
        H_sum = H_e.sum(axis=0)
        D0_sum = D0_e.sum(axis=0)
        beta = _node_solve_matrix(H_sum, D0_sum, self.ridge)
        Z_e = T_res[est_idx, None] * X_aug[est_idx]
        resid = Y_res[est_idx] - Z_e @ beta
        Z_r = Z_e * resid[:, None]
        meat = Z_r.T @ Z_e
        k = H_sum.shape[0]
        Hinv = np.linalg.pinv(H_sum + self.ridge * np.eye(k))
        cov = Hinv @ meat @ Hinv
        if not np.all(np.isfinite(cov)):
            cov = np.zeros((k, k), dtype=np.float64)
        leaf = _Leaf(beta, var=cov, n=int(est_idx.size))
        return leaf

    def _best_split(self, idx, Y_res, T_res, X_feat, X_aug, rng, depth):
        n_node = idx.size
        min_leaf = self.min_samples_leaf
        if n_node < max(self.min_samples_split, 2 * min_leaf):
            return None
        if self.max_depth is not None and depth >= self.max_depth:
            return None
        if self.mode == "causal":
            H_s = self._H_all[idx]
            D0_s = self._G_all[idx]
            total_h_node = float(H_s.sum())
            beta_s = (
                0.0 if total_h_node <= 1e-12 else float(D0_s.sum() / total_h_node)
            )
            grad_s = D0_s - H_s * beta_s
            if float(np.abs(grad_s).max()) <= 1e-14:
                return None
        else:
            D0_s, H_s = self._moment(Y_res[idx], T_res[idx], X_aug[idx])
            total_H_node = H_s.sum(axis=0)
            beta_s = _node_solve_matrix(total_H_node, D0_s.sum(axis=0), self.ridge)
            grad_s = self._node_gradient(D0_s, H_s, beta_s)
            if float(np.max(np.abs(grad_s))) <= 1e-12:
                return None
        p = X_feat.shape[1]
        if self.max_features is None:
            feature_count = p
        else:
            feature_count = _resolve_max_features(self.max_features, p)
        if feature_count >= p:
            features = np.arange(p)
        else:
            features = np.sort(rng.choice(p, size=feature_count, replace=False))

        positions_all = np.arange(min_leaf - 1, n_node - min_leaf)
        if positions_all.size == 0:
            return None
        if self.mode == "causal":
            X_node = X_feat[idx]
            values_mat = X_node[:, features]
            orders = np.argsort(values_mat, axis=0, kind="mergesort")
            columns = np.arange(values_mat.shape[1])
            sorted_mat = values_mat[orders, columns]
            cum_g = grad_s[orders].cumsum(axis=0)
            cum_H = H_s[orders].cumsum(axis=0)
            total_g = cum_g[-1]
            total_H = cum_H[-1]
            valid_gap = (
                sorted_mat[positions_all + 1, :] > sorted_mat[positions_all, :]
            )
            g_left = cum_g[positions_all, :]
            h_left = cum_H[positions_all, :]
            g_right = total_g - g_left
            h_right = total_H - h_left
            total_term = (
                total_g * total_g / np.maximum(total_H, 1e-12)
            )
            scores = (
                g_left * g_left / np.maximum(h_left, 1e-12)
                + g_right * g_right / np.maximum(h_right, 1e-12)
                - total_term
            )
            scores = np.where(valid_gap, scores, -np.inf)
            column_best = np.argmax(scores, axis=0)
            column_scores = scores[column_best, columns]
            best_score = 0.0
            best_feature = -1
            best_threshold = 0.0
            for column, feature in enumerate(features):
                score = float(column_scores[column])
                if score > best_score + 1e-12:
                    best_score = score
                    best_feature = int(feature)
                    pos = int(positions_all[int(column_best[column])])
                    best_threshold = float(
                        (sorted_mat[pos, column] + sorted_mat[pos + 1, column]) * 0.5
                    )
            if best_feature < 0 or not math.isfinite(best_score) or best_score <= 1e-12:
                return None
            return best_feature, best_threshold

        best_score = 0.0
        best_feature = -1
        best_threshold = 0.0
        for feature in features:
            values = X_feat[idx, feature]
            order = np.argsort(values, kind="mergesort")
            sorted_x = values[order]
            if sorted_x[0] == sorted_x[-1]:
                continue
            grad_o = grad_s[order]
            H_o = H_s[order]
            cum_g = grad_o.cumsum(axis=0)
            cum_H = H_o.cumsum(axis=0)
            total_g = cum_g[-1]
            total_H = cum_H[-1]
            positions = positions_all[
                sorted_x[positions_all + 1] > sorted_x[positions_all]
            ]
            if positions.size == 0:
                continue
            k = total_g.shape[0]
            eye = self.ridge * np.eye(k)
            H_total_inv = np.linalg.pinv(total_H + eye)
            total_term = float(total_g @ H_total_inv @ total_g)
            for local, pos in enumerate(positions):
                g_l = cum_g[pos]
                H_l = cum_H[pos] + eye
                g_r = total_g - g_l
                H_r = total_H - cum_H[pos] + eye
                try:
                    score = (
                        float(g_l @ np.linalg.solve(H_l, g_l))
                        + float(g_r @ np.linalg.solve(H_r, g_r))
                        - total_term
                    )
                except np.linalg.LinAlgError:
                    score = (
                        float(g_l @ np.linalg.pinv(H_l) @ g_l)
                        + float(g_r @ np.linalg.pinv(H_r) @ g_r)
                        - total_term
                    )
                if score > best_score + 1e-12:
                    best_score = score
                    best_feature = int(feature)
                    best_threshold = float((sorted_x[pos] + sorted_x[pos + 1]) * 0.5)
        if best_feature < 0 or not math.isfinite(best_score) or best_score <= 1e-12:
            return None
        return best_feature, best_threshold

    def _build_tree(self, split_idx, est_idx, Y_res, T_res, X_feat, X_aug, rng, depth):
        if split_idx.size < max(self.min_samples_split, 2 * self.min_samples_leaf):
            return self._leaf_fit(split_idx, est_idx, Y_res, T_res, X_feat, X_aug)
        if self.max_depth is not None and depth >= self.max_depth:
            return self._leaf_fit(split_idx, est_idx, Y_res, T_res, X_feat, X_aug)
        split = self._best_split(
            split_idx, Y_res, T_res, X_feat, X_aug, rng, depth
        )
        if split is None:
            return self._leaf_fit(split_idx, est_idx, Y_res, T_res, X_feat, X_aug)
        feature, threshold = split
        left_mask = X_feat[split_idx, feature] <= threshold
        right_mask = ~left_mask
        left_split = split_idx[left_mask]
        right_split = split_idx[right_mask]
        if left_split.size < self.min_samples_leaf or right_split.size < self.min_samples_leaf:
            return self._leaf_fit(split_idx, est_idx, Y_res, T_res, X_feat, X_aug)
        if est_idx.size:
            est_left_mask = X_feat[est_idx, feature] <= threshold
            left_est = est_idx[est_left_mask]
            right_est = est_idx[~est_left_mask]
        else:
            left_est = np.empty(0, dtype=np.int64)
            right_est = np.empty(0, dtype=np.int64)
        left = self._build_tree(
            left_split, left_est, Y_res, T_res, X_feat, X_aug, rng, depth + 1
        )
        right = self._build_tree(
            right_split, right_est, Y_res, T_res, X_feat, X_aug, rng, depth + 1
        )
        return _Split(feature, threshold, left, right, n=int(split_idx.size))

    def fit_forest(self, Y_res, T_res, X, X_aug=None):
        n, p = X.shape
        self.n_features_in_ = p
        self.n_train_ = n
        self.n_estimators_ = self.n_estimators
        if self.mode == "linear":
            if X_aug is None:
                X_aug = np.column_stack([np.ones(n, dtype=np.float64), X])
            self._H_all = None
            self._G_all = None
        else:
            X_aug = np.zeros((n, 1), dtype=np.float64)
            self._H_all = T_res * T_res
            self._G_all = T_res * Y_res
        rng = np.random.default_rng(self.random_state)
        self.trees_ = []
        max_leaf = max(self.min_samples_leaf, 1)
        honest_frac = 0.5 if self.honest else 1.0
        required_rows = 4 * max_leaf if self.honest else 2 * max_leaf
        if n < required_rows:
            return UnsupportedOperation(
                "forest.fit",
                "too few observations for the requested leaf size and honest splitting",
                alternatives=["increase the sample size", "reduce min_samples_leaf"],
                supported_options=["at least four min_samples_leaf rows when honest"],
            )
        for _ in range(self.n_estimators):
            sub_n = int(round(n * self.subsample_fraction))
            sub_n = max(sub_n, required_rows)
            sub_n = min(sub_n, n)
            sample = rng.choice(n, size=sub_n, replace=False)
            if self.honest:
                n_split = max(int(round(sub_n * honest_frac)), max_leaf)
                if n_split >= sub_n:
                    n_split = sub_n - max_leaf
                if n_split < max_leaf:
                    return UnsupportedOperation(
                        "forest.fit",
                        "honest splitting leaves too few estimation rows",
                        alternatives=["increase subsample_fraction or reduce min_samples_leaf"],
                        supported_options=["at least min_samples_leaf rows in each half"],
                    )
                perm = rng.permutation(sub_n)
                split_idx = np.sort(sample[perm[:n_split]])
                est_idx = np.sort(sample[perm[n_split:]])
            else:
                perm = rng.permutation(sub_n)
                split_idx = np.sort(sample[perm])
                est_idx = np.empty(0, dtype=np.int64)
            tree = self._build_tree(
                split_idx, est_idx, Y_res, T_res, X, X_aug, rng, 0
            )
            self.trees_.append(tree)
        return self

    def _predict_one_tree(self, tree, X, X_aug, return_var):
        n = X.shape[0]
        if self.mode == "causal":
            values = np.empty(n, dtype=np.float64)
            variances = np.empty(n, dtype=np.float64)
        else:
            values = np.empty((n, X_aug.shape[1]), dtype=np.float64)
            variances = np.empty(n, dtype=np.float64)
        for i in range(n):
            node = tree
            while not node.is_leaf:
                if X[i, node.feature] <= node.threshold:
                    node = node.left
                else:
                    node = node.right
            if self.mode == "causal":
                values[i] = float(node.value)
                variances[i] = float(node.var) if np.isfinite(node.var) else 0.0
            else:
                values[i] = node.value
                phi = X_aug[i]
                variances[i] = max(0.0, float(phi @ node.var @ phi))
        return values, variances

    def predict_raw(self, X, return_var=False, X_aug=None):
        X_arr = as_float_2d(X, "X")
        if X_arr.shape[1] != self.n_features_in_:
            raise ValueError("X has %d columns but the forest expects %d" % (
                X_arr.shape[1], self.n_features_in_
            ))
        if not self.trees_:
            raise ValueError("forest is not fitted")
        n = X_arr.shape[0]
        if self.mode == "linear" and X_aug is None:
            X_aug = np.column_stack([np.ones(n, dtype=np.float64), X_arr])
        if self.mode == "causal":
            preds = np.empty((len(self.trees_), n), dtype=np.float64)
            vars_ = np.empty((len(self.trees_), n), dtype=np.float64)
            for t, tree in enumerate(self.trees_):
                preds[t], vars_[t] = self._predict_one_tree(tree, X_arr, None, True)
            mean = preds.mean(axis=0)
            if not return_var:
                return mean
            between = preds.var(axis=0, ddof=1) / max(len(self.trees_), 1) if len(self.trees_) > 1 else np.zeros(n)
            within = vars_.mean(axis=0)
            return mean, between + within
        preds = []
        vars_ = []
        for tree in self.trees_:
            vals, var = self._predict_one_tree(tree, X_arr, X_aug, True)
            preds.append(np.einsum("ik,ik->i", vals, X_aug))
            vars_.append(var)
        preds = np.asarray(preds, dtype=np.float64)
        mean = preds.mean(axis=0)
        if not return_var:
            return mean
        between = preds.var(axis=0, ddof=1) / max(len(self.trees_), 1) if len(self.trees_) > 1 else np.zeros(n)
        within = np.mean(vars_, axis=0)
        return mean, between + within


class _CenteredForestMixin(object):
    """Shared orthogonalization and validation for honest forests."""

    def _prepare_centered(self, Y, T, X, n_folds, orthogonalize, outcome_model,
                          propensity_model, random_state):
        y = as_float_1d(Y, "Y")
        t = as_float_1d(T, "T")
        x = as_float_2d(X, "X")
        if y.shape[0] != t.shape[0] or y.shape[0] != x.shape[0]:
            raise ValueError("Y, T and X must have the same number of rows")
        if not np.all(np.isfinite(y)) or not np.all(np.isfinite(t)) or not np.all(np.isfinite(x)):
            raise ValueError("Y, T and X must be finite")
        if x.shape[0] < 8:
            raise ValueError("at least eight observations are required")
        unique_t = np.unique(t)
        if unique_t.size < 2:
            return UnsupportedOperation(
                "forest.fit",
                "treatment has no variation",
                alternatives=["provide a treatment variable with at least two values"],
                supported_options=["binary or continuous treatment"],
            )
        if not orthogonalize:
            return y - y.mean(), t - t.mean(), x, None
        outcome_key = str(outcome_model).strip().lower()
        if outcome_key not in ("linear",):
            return UnsupportedOperation(
                "forest.fit",
                "outcome_model=%r is not implemented" % outcome_model,
                alternatives=["use outcome_model='linear'"],
                supported_options=["linear"],
            )
        is_binary = unique_t.size == 2 and set(unique_t.tolist()) <= {0.0, 1.0}
        prop_key = str(propensity_model).strip().lower()
        if prop_key == "auto":
            prop_key = "logistic" if is_binary else "linear"
        if prop_key not in ("linear", "logistic"):
            return UnsupportedOperation(
                "forest.fit",
                "propensity_model=%r is not implemented" % propensity_model,
                alternatives=["use propensity_model='auto', 'linear' or 'logistic'"],
                supported_options=["auto", "linear", "logistic"],
            )
        if prop_key == "logistic" and not is_binary:
            return UnsupportedOperation(
                "forest.fit",
                "logistic propensity requires a binary 0/1 treatment",
                alternatives=["use propensity_model='linear' for continuous treatment"],
                supported_options=["linear", "logistic on binary 0/1 treatment"],
            )
        k = _check_positive_int(n_folds, "n_folds")
        if k < 2:
            raise ValueError("n_folds must be at least two")
        if x.shape[0] < 4 * k:
            return UnsupportedOperation(
                "forest.fit",
                "too few rows for cross-fitted local centering",
                alternatives=["use fewer folds or set orthogonalize=False"],
                supported_options=["at least four rows per fold"],
            )
        rng = np.random.default_rng(random_state)
        fold_ids = np.empty(x.shape[0], dtype=np.int64)
        order = rng.permutation(x.shape[0])
        fold_ids[order] = np.arange(x.shape[0]) % k
        m_hat = np.empty_like(y)
        e_hat = np.empty_like(t)
        for fold in range(k):
            train = fold_ids != fold
            test = fold_ids == fold
            outcome = LinearRegression().fit(x[train], y[train])
            m_hat[test] = outcome.predict(x[test])
            if prop_key == "logistic":
                prop = LogisticRegression().fit(x[train], t[train])
                e_hat[test] = prop.predict_proba(x[test])[:, 1]
            else:
                prop = LinearRegression().fit(x[train], t[train])
                e_hat[test] = prop.predict(x[test])
        y_res = y - m_hat
        t_res = t - e_hat
        return y_res, t_res, x, {"fold_ids": fold_ids, "m_hat": m_hat, "e_hat": e_hat}


class CausalForest(_CenteredForestMixin):
    """Honest causal forest for conditional average treatment effects.

    Parameters mirror the core generalized random forest choices. Treatment
    is binary or continuous. With ``orthogonalize=True`` the outcome and
    treatment are residualized by cross-fitted linear models; callers who
    already hold orthogonalized scores can pass them as ``y_res`` and ``t_res``.
    """

    def __init__(
        self,
        n_estimators=100,
        min_samples_leaf=5,
        max_depth=None,
        max_features=None,
        honest=True,
        subsample_fraction=0.5,
        n_folds=5,
        orthogonalize=True,
        outcome_model="linear",
        propensity_model="auto",
        random_state=None,
        min_samples_split=2,
        ridge=1e-8,
    ):
        self.n_estimators = n_estimators
        self.min_samples_leaf = min_samples_leaf
        self.max_depth = max_depth
        self.max_features = max_features
        self.honest = bool(honest)
        self.subsample_fraction = subsample_fraction
        self.n_folds = n_folds
        self.orthogonalize = bool(orthogonalize)
        self.outcome_model = outcome_model
        self.propensity_model = propensity_model
        self.random_state = random_state
        self.min_samples_split = min_samples_split
        self.ridge = ridge
        self._engine = None
        self.y_residual_ = None
        self.t_residual_ = None
        self.centering_info_ = None
        self.n_features_in_ = 0

    def _make_engine(self):
        return _HonestForest(
            mode="causal",
            n_estimators=self.n_estimators,
            min_samples_leaf=self.min_samples_leaf,
            max_depth=self.max_depth,
            max_features=self.max_features,
            honest=self.honest,
            subsample_fraction=self.subsample_fraction,
            random_state=self.random_state,
            ridge=self.ridge,
            min_samples_split=self.min_samples_split,
        )

    def _fit_residuals(self, y_res, t_res, x):
        engine = self._make_engine()
        fitted = engine.fit_forest(y_res, t_res, x)
        if isinstance(fitted, UnsupportedOperation):
            self._engine = None
            return fitted
        self._engine = engine
        self.y_residual_ = np.asarray(y_res, dtype=np.float64)
        self.t_residual_ = np.asarray(t_res, dtype=np.float64)
        self.n_features_in_ = x.shape[1]
        self.trees_ = engine.trees_
        return self

    def fit(self, Y, T, X=None, *, y_res=None, t_res=None):
        if X is None:
            return UnsupportedOperation(
                "CausalForest.fit",
                "X is required for causal forest",
                alternatives=["pass a two-dimensional covariate matrix X"],
                supported_options=["non-empty numeric X"],
            )
        y = as_float_1d(Y, "Y")
        t = as_float_1d(T, "T")
        x = as_float_2d(X, "X")
        if y_res is not None or t_res is not None:
            if y_res is None or t_res is None:
                raise ValueError("y_res and t_res must be supplied together")
            y_res_arr = as_float_1d(y_res, "y_res")
            t_res_arr = as_float_1d(t_res, "t_res")
            if y_res_arr.shape[0] != x.shape[0] or t_res_arr.shape[0] != x.shape[0]:
                raise ValueError("y_res, t_res and X must have the same number of rows")
            self.centering_info_ = {"source": "supplied_residuals"}
            return self._fit_residuals(y_res_arr, t_res_arr, x)
        prepared = self._prepare_centered(
            Y, T, X, self.n_folds, self.orthogonalize,
            self.outcome_model, self.propensity_model, self.random_state,
        )
        if isinstance(prepared, UnsupportedOperation):
            return prepared
        y_res, t_res, x, info = prepared
        self.centering_info_ = info
        return self._fit_residuals(y_res, t_res, x)

    def predict(self, X, return_var=False):
        if self._engine is None:
            raise ValueError("CausalForest is not fitted")
        return self._engine.predict_raw(X, return_var=return_var)

    def effect(self, X):
        return self.predict(X)

    def predict_var(self, X):
        return self.predict(X, return_var=True)[1]

    @property
    def n_estimators_(self):
        return len(self._engine.trees_) if self._engine is not None else 0

    def summary(self):
        return "CausalForest(n_estimators=%d, min_samples_leaf=%d, honest=%s)" % (
            self.n_estimators_, self.min_samples_leaf, self.honest
        )

    def __repr__(self):
        return self.summary()


class LinearMomentForest(_CenteredForestMixin):
    """Honest linear-moment forest with local linear CATE in covariates.

    The moment at a leaf is weighted least squares of the centered outcome
    on the product of centered treatment and ``[1, X]``. Splits maximize the
    second-order moment reduction for the full parameter vector, which is the
    linear-moment generalized random forest criterion.
    """

    def __init__(
        self,
        n_estimators=100,
        min_samples_leaf=10,
        max_depth=None,
        max_features=None,
        honest=True,
        subsample_fraction=0.5,
        n_folds=5,
        orthogonalize=True,
        outcome_model="linear",
        propensity_model="auto",
        random_state=None,
        min_samples_split=2,
        ridge=1e-8,
    ):
        self.n_estimators = n_estimators
        self.min_samples_leaf = min_samples_leaf
        self.max_depth = max_depth
        self.max_features = max_features
        self.honest = bool(honest)
        self.subsample_fraction = subsample_fraction
        self.n_folds = n_folds
        self.orthogonalize = bool(orthogonalize)
        self.outcome_model = outcome_model
        self.propensity_model = propensity_model
        self.random_state = random_state
        self.min_samples_split = min_samples_split
        self.ridge = ridge
        self._engine = None
        self.y_residual_ = None
        self.t_residual_ = None
        self.centering_info_ = None
        self.n_features_in_ = 0

    def _make_engine(self):
        return _HonestForest(
            mode="linear",
            n_estimators=self.n_estimators,
            min_samples_leaf=self.min_samples_leaf,
            max_depth=self.max_depth,
            max_features=self.max_features,
            honest=self.honest,
            subsample_fraction=self.subsample_fraction,
            random_state=self.random_state,
            ridge=self.ridge,
            min_samples_split=self.min_samples_split,
        )

    def _fit_residuals(self, y_res, t_res, x):
        engine = self._make_engine()
        x_aug = np.column_stack([np.ones(x.shape[0], dtype=np.float64), x])
        fitted = engine.fit_forest(y_res, t_res, x, X_aug=x_aug)
        if isinstance(fitted, UnsupportedOperation):
            self._engine = None
            return fitted
        self._engine = engine
        self.y_residual_ = y_res
        self.t_residual_ = t_res
        self.n_features_in_ = x.shape[1]
        self.trees_ = engine.trees_
        return self

    def fit(self, Y, T, X=None, *, y_res=None, t_res=None):
        if X is None:
            return UnsupportedOperation(
                "LinearMomentForest.fit",
                "X is required for linear-moment forest",
                alternatives=["pass a two-dimensional covariate matrix X"],
                supported_options=["non-empty numeric X"],
            )
        y = as_float_1d(Y, "Y")
        t = as_float_1d(T, "T")
        x = as_float_2d(X, "X")
        if x.shape[1] > 20:
            return UnsupportedOperation(
                "LinearMomentForest.fit",
                "linear moment design is too wide for the pure NumPy forest",
                alternatives=["reduce the covariate dimension", "use CausalForest on a lower-dimensional projection"],
                supported_options=["at most twenty covariates"],
            )
        if y_res is not None or t_res is not None:
            if y_res is None or t_res is None:
                raise ValueError("y_res and t_res must be supplied together")
            y_res_arr = as_float_1d(y_res, "y_res")
            t_res_arr = as_float_1d(t_res, "t_res")
            if y_res_arr.shape[0] != x.shape[0] or t_res_arr.shape[0] != x.shape[0]:
                raise ValueError("y_res, t_res and X must have the same number of rows")
            self.centering_info_ = {"source": "supplied_residuals"}
            return self._fit_residuals(y_res_arr, t_res_arr, x)
        prepared = self._prepare_centered(
            Y, T, X, self.n_folds, self.orthogonalize,
            self.outcome_model, self.propensity_model, self.random_state,
        )
        if isinstance(prepared, UnsupportedOperation):
            return prepared
        y_res, t_res, x, info = prepared
        self.centering_info_ = info
        return self._fit_residuals(y_res, t_res, x)

    def predict(self, X, return_var=False):
        if self._engine is None:
            raise ValueError("LinearMomentForest is not fitted")
        return self._engine.predict_raw(X, return_var=return_var)

    def effect(self, X):
        return self.predict(X)

    def predict_var(self, X):
        return self.predict(X, return_var=True)[1]

    @property
    def n_estimators_(self):
        return len(self._engine.trees_) if self._engine is not None else 0

    def summary(self):
        return "LinearMomentForest(n_estimators=%d, min_samples_leaf=%d, honest=%s)" % (
            self.n_estimators_, self.min_samples_leaf, self.honest
        )

    def __repr__(self):
        return self.summary()


__all__ = ["CausalForest", "LinearMomentForest"]