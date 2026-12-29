"""Prevalence analysis and uncertainty propagation over document-topic proportions."""

from __future__ import annotations

import inspect
import warnings
from dataclasses import dataclass

import numpy as np

from .inspect import TopicEffect, EffectList, _coerce_design
from .results import StrataPrevalence

__all__ = [
    "estimate_effect", "EffectList", "TopicEffect", "average_marginal_effects", "ame",
    "MarginalEffect", "AverageMarginalEffects", "predicted_prevalence", "PredictedPrevalence",
    "PredictedPrevalenceList", "posterior_theta_samples", "dirichlet_theta_samples",
    "composition_theta", "standard_errors", "TopicPrevalence", "TopWordUncertainty",
    "model_family", "prevalence_ci", "permutation_test", "PermutationResult", "by_strata",
    "top_topics", "sts_theta_samples", "sts_sentiment_samples", "sts_joint_samples",
]

def dirichlet_theta_samples(doc_topic, doc_lengths, *, nsims=25, seed=0, prior=0.0):
    """Draw `nsims` samples of the document-topic matrix θ for a Gibbs model.

    A collapsed-Gibbs model's `doc_topic` is the posterior mean of each
    document's θ given its token-topic assignments, where
    ``θ_d ~ Dirichlet(α + n_d)`` and ``(α + n_d) = doc_topic_d · (N_d + Σα)``.
    With the document length `N_d` we recover that Dirichlet and sample it, so the
    draws carry each document's within-document estimation uncertainty. Feed the
    result to :func:`estimate_effect` for method-of-composition standard errors on
    a model that has no logistic-normal posterior of its own.

    Parameters
    ----------
    doc_topic : array (num_docs, num_topics)
        The fitted θ (rows sum to one), e.g. ``model.doc_topic``.
    doc_lengths : array (num_docs,)
        Tokens per document (``[len(d) for d in docs]``). Longer documents give
        tighter draws, exactly as they pin θ more firmly in the model.
    nsims : int
        Number of θ draws.
    seed : int
        RNG seed.
    prior : float
        Extra concentration added to every document (a flat pseudo-count `Σα`
        spread over the topics). 0 uses the token counts alone.

    Returns
    -------
    array (nsims, num_docs, num_topics)
        Matches :func:`posterior_theta_samples`, ready for
        :func:`estimate_effect`.
    """
    theta = np.asarray(doc_topic, dtype=np.float64)
    lengths = np.asarray(doc_lengths, dtype=np.float64)
    if theta.ndim != 2:
        raise ValueError("doc_topic must be a 2-D (num_docs, num_topics) array")
    if lengths.shape != (theta.shape[0],):
        raise ValueError("doc_lengths must have one entry per document")
    if prior < 0:
        raise ValueError("prior must be >= 0")

    # Concentration α + n_d for each document, where doc_topic is the posterior
    # mean (n_dk + α_k)/(N_d + Σα) and `prior` is Σα, so α_k + n_dk is exactly
    # theta · (N_d + prior). Clip tiny values so the gamma draws are well defined
    # for topics a document never uses.
    conc = theta * (lengths[:, None] + prior)
    conc = np.clip(conc, 1e-6, None)

    rng = np.random.default_rng(seed)
    # Dirichlet via independent gammas, normalized — vectorized over draws/docs.
    g = rng.standard_gamma(conc[None, :, :], size=(nsims,) + conc.shape)
    return g / g.sum(axis=2, keepdims=True)


def _ols(y, X, hat, XtX_inv, dof, weights=None):
    """One (weighted) OLS fit. Returns (beta, cov, r2).

    With ``weights`` (a length-n vector), this is weighted least squares: ``hat``
    and ``XtX_inv`` are expected to already carry the weights (the caller builds
    them once), and the residual sum of squares, total sum of squares, and R^2 are
    weighted. The classical covariance is ``(rss/dof) · (X'WX)^-1`` — matching R
    ``lm`` / faSTM's ``estimateEffect`` weighted path.
    """
    beta = hat @ y
    resid = y - X @ beta
    if weights is None:
        rss = float(resid @ resid)
        sigma2 = rss / dof
        tss = float(((y - y.mean()) ** 2).sum())
    else:
        rss = float((weights * resid * resid).sum())
        sigma2 = rss / dof
        ybar = float((weights * y).sum() / weights.sum())
        tss = float((weights * (y - ybar) ** 2).sum())
    cov = sigma2 * XtX_inv
    r2 = 1.0 - rss / tss if tss > 0 else 0.0
    return beta, cov, r2


def _link_inv(eta, link):
    if link == "logit":
        return 1.0 / (1.0 + np.exp(-np.clip(eta, -700, 700)))
    if link == "log":
        return np.exp(np.clip(eta, -700, 700))
    return eta


def _sandwich(X, bread, score_resid, groups, n, p, weights=None, *, hc1=True):
    """Robust covariance ``bread · meat · bread``. With `groups` (a list of index
    arrays) the cluster-robust CR1 estimator; otherwise heteroskedasticity-robust.
    `score_resid` is the estimating-equation residual (y−μ). With `weights`
    (survey weights), the score rows become ``w_i · X_i · resid_i`` and `bread` is
    the weighted ``(X'WX)^-1`` the caller supplies — matching faSTM's weighted
    cluster-robust meat.

    `hc1` applies the ``n/(n-p)`` finite-sample factor to the heteroskedasticity-
    robust (non-cluster) meat: use it for the linear model (matches statsmodels
    HC1), and turn it off for a GLM, whose robust SE convention is HC0 — statsmodels
    treats HC0/HC1 identically for a GLM, and the Papke–Wooldridge fractional-logit
    robust SE is HC0 (no df factor). The cluster CR1 factor is unaffected."""
    sr = score_resid if weights is None else weights * score_resid
    if groups is None:
        meat = X.T @ (X * (sr ** 2)[:, None])
        cov = bread @ meat @ bread
        if hc1:
            cov *= n / max(n - p, 1)                   # HC1 small-sample factor
    else:
        g_count = len(groups)
        meat = np.zeros((p, p))
        for g in groups:
            s = X[g].T @ sr[g]
            meat += np.outer(s, s)
        cov = bread @ meat @ bread
        if g_count > 1:                                # CR1 small-sample factor
            cov *= (g_count / (g_count - 1)) * ((n - 1) / max(n - p, 1))
    return cov


def _glm_irls(y, X, link, *, iters=50, tol=1e-9, sw=None):
    """Iteratively reweighted least squares for a quasi-likelihood GLM (binomial
    for ``logit``, Poisson for ``log``). With ``sw`` (survey weights) the IRLS
    weights are scaled by ``sw`` (weighted estimating equations). Returns (beta,
    final combined weights)."""
    p = X.shape[1]
    beta = np.zeros(p)
    W = np.ones(X.shape[0])
    for _ in range(iters):
        eta = X @ beta
        mu = _link_inv(eta, link)
        if link == "logit":
            mu = np.clip(mu, 1e-8, 1 - 1e-8)
            gprime = 1.0 / (mu * (1.0 - mu))
            W = mu * (1.0 - mu)                        # 1 / (g'(μ)² · V(μ))
        else:  # log / quasi-Poisson
            mu = np.clip(mu, 1e-8, None)
            gprime = 1.0 / mu
            W = mu
        if sw is not None:
            W = W * sw
        z = eta + (y - mu) * gprime                    # working response
        new = np.linalg.pinv(X.T @ (X * W[:, None])) @ (X.T @ (W * z))
        if np.max(np.abs(new - beta)) < tol:
            beta = new
            break
        beta = new
    return beta, np.clip(W, 1e-12, None)


def _fit_one(y, X, *, link, groups, hat, XtX_inv, dof, weights=None):
    """Fit one topic's regression. ``link`` is identity (OLS) / logit (fractional
    logit) / log (quasi-Poisson); ``groups`` (or None) selects cluster-robust vs
    classical/robust covariance; ``weights`` (or None) are survey weights (WLS).
    When weighted, ``hat`` and ``XtX_inv`` already carry the weights. Returns
    (beta, cov, r2)."""
    n, p = X.shape
    if link == "identity" and groups is None:
        return _ols(y, X, hat, XtX_inv, dof, weights=weights)  # classical (W)LS
    if link == "identity":
        beta = hat @ y
        cov = _sandwich(X, XtX_inv, y - X @ beta, groups, n, p, weights=weights)
        mu = X @ beta
    else:
        beta, W = _glm_irls(y, X, link, sw=weights)
        bread = np.linalg.pinv(X.T @ (X * W[:, None]))
        mu = _link_inv(X @ beta, link)
        # GLM robust SE is HC0 (no n/(n-p) factor): matches statsmodels' GLM
        # sandwich and the Papke–Wooldridge fractional-logit convention (#533).
        cov = _sandwich(X, bread, y - mu, groups, n, p, weights=weights, hc1=False)  # ψ_i = w_i X_i(y_i−μ_i)
    tss = float(((y - y.mean()) ** 2).sum())
    r2 = 1.0 - float(((y - mu) ** 2).sum()) / tss if tss > 0 else 0.0
    return beta, cov, r2


def _parse_random_intercept(random):
    """Parse an lme4-style random-effect spec into a grouping-factor name.

    Accepts ``"(1 | group)"`` or ``"1 | group"``. Only a random *intercept*
    (``1 | group``) is supported; a random slope (``x | group``) raises. Returns
    the bare group-factor column name.
    """
    spec = random.strip()
    if spec.startswith("(") and spec.endswith(")"):
        spec = spec[1:-1].strip()
    if "|" not in spec:
        raise ValueError(
            "random= must be an lme4-style bar, e.g. '(1 | group)'"
        )
    lhs, group = (s.strip() for s in spec.split("|", 1))
    if lhs not in ("1", ""):
        raise NotImplementedError(
            "only random intercepts '(1 | group)' are supported; random slopes "
            f"like '({lhs} | {group})' are not yet implemented"
        )
    if "|" in group or not group:
        raise ValueError(
            "random= supports a single grouping factor, e.g. '(1 | group)'"
        )
    return group


def _golden_min(f, lo, hi, tol=1e-6, max_iter=200):
    """Minimize a unimodal ``f`` on ``[lo, hi]`` by golden-section search.
    Returns the minimizing x. Dependency-light (no scipy)."""
    invphi = (np.sqrt(5.0) - 1.0) / 2.0
    invphi2 = (3.0 - np.sqrt(5.0)) / 2.0
    a, b = lo, hi
    h = b - a
    c = a + invphi2 * h
    d = a + invphi * h
    fc, fd = f(c), f(d)
    for _ in range(max_iter):
        if h < tol:
            break
        if fc < fd:
            b, d, fd = d, c, fc
            h = b - a
            c = a + invphi2 * h
            fc = f(c)
        else:
            a, c, fc = c, d, fd
            h = b - a
            d = a + invphi * h
            fd = f(d)
    return (a + b) / 2.0


def _reml_random_intercept(y, X, groups):
    """REML fit of ``y = Xβ + b_{group} + ε`` with a single random intercept.

    ``groups`` is a length-n integer array of grouping-factor codes. Matches
    ``lme4::lmer(y ~ X + (1 | group), REML=TRUE)`` for the fixed effects: the
    variance ratio ``λ = σ²_group / σ²_resid`` is chosen by minimizing the
    profiled REML deviance (a smooth 1-D problem, so golden-section search finds
    the same optimum lme4 does), and the fixed-effect covariance is
    ``σ̂²_resid · (XᵀV⁻¹X)⁻¹``. The random-intercept covariance ``V`` is
    block-diagonal by group, so every GLS quantity has a closed form per group
    (Sherman-Morrison), no n×n solve.

    Returns ``dict(beta, vcov, var_group, var_resid)``. ``r²`` is left to the
    caller (undefined for a mixed model, reported as NaN like faSTM/lme4).
    """
    n, p = X.shape
    dof = max(n - p, 1)
    XtX = X.T @ X
    Xty = X.T @ y
    # Per-group sufficient statistics: column sums of X, sum of y, and size.
    codes = np.asarray(groups)
    uniq = np.unique(codes)
    gidx = [np.where(codes == g)[0] for g in uniq]
    gstats = [(X[idx].sum(axis=0), float(y[idx].sum()), len(idx)) for idx in gidx]

    def _fit_at(lam):
        A = XtX.copy()
        b = Xty.copy()
        log_m = 0.0
        for sx, sy, nj in gstats:
            c = lam / (1.0 + lam * nj)
            A -= c * np.outer(sx, sx)
            b -= c * sx * sy
            log_m += np.log1p(lam * nj)
        a_inv = np.linalg.pinv(A)
        beta = a_inv @ b
        resid = y - X @ beta
        r_m_r = 0.0
        for idx, (_, _, nj) in zip(gidx, gstats):
            rj = resid[idx]
            c = lam / (1.0 + lam * nj)
            s = float(rj.sum())
            r_m_r += float(rj @ rj) - c * s * s
        sigma2 = max(r_m_r / dof, 1e-300)
        _, logdet_a = np.linalg.slogdet(A)
        deviance = dof * np.log(sigma2) + log_m + logdet_a
        return deviance, beta, a_inv, sigma2

    def _dev(t):
        return _fit_at(np.exp(t))[0]

    # Search log λ over a wide bracket, then compare against the λ→0 (OLS)
    # boundary — the singular fit lme4 allows when the group variance is ~0.
    t_lo, t_hi = np.log(1e-8), np.log(1e8)
    t_star = _golden_min(_dev, t_lo, t_hi)
    dev_star, beta, a_inv, sigma2 = _fit_at(np.exp(t_star))
    lam = float(np.exp(t_star))
    dev0, beta0, a_inv0, sigma20 = _fit_at(0.0)
    if dev0 <= dev_star:
        lam, beta, a_inv, sigma2 = 0.0, beta0, a_inv0, sigma20
    return {
        "beta": beta,
        "vcov": sigma2 * a_inv,
        "var_group": lam * sigma2,
        "var_resid": sigma2,
    }


def _pooled_random(theta, X, group_codes, topic_list):
    """Per-topic random-intercept coefficients, Rubin-pooled across θ draws.

    Mirrors :func:`_pooled_coefficients` (returns ``(beta, Sigma, r2=nan)`` per
    topic) but fits ``_reml_random_intercept`` per draw, so the method-of-
    composition standard errors carry both the mixed-model sampling error (the
    within term) and the topic-estimation uncertainty (the between term).
    """
    pooled = theta.ndim == 3
    p = X.shape[1]
    out = []
    for t in topic_list:
        if pooled:
            m = theta.shape[0]
            betas = np.empty((m, p))
            within = np.zeros((p, p))
            for i in range(m):
                fit = _reml_random_intercept(theta[i, :, t], X, group_codes)
                betas[i] = fit["beta"]
                within += fit["vcov"]
            within /= m
            beta = betas.mean(axis=0)
            between = np.cov(betas, rowvar=False) if m > 1 else np.zeros((p, p))
            Sigma = within + (1.0 + 1.0 / m) * np.atleast_2d(between)
            out.append((beta, Sigma, float("nan")))
        else:
            fit = _reml_random_intercept(theta[:, t], X, group_codes)
            out.append((fit["beta"], fit["vcov"], float("nan")))
    return out


def _pooled_coefficients(theta, X, *, link, groups, hat, XtX_inv, dof, topic_list,
                         weights=None):
    """Fit per-topic regressions and pool by Rubin's rules.

    Returns a list of ``(beta, Sigma, r2)`` tuples — one per topic in
    ``topic_list`` — where ``Sigma`` is the full ``(p, p)`` posterior covariance
    (not just the diagonal). Both :func:`estimate_effect` and
    :func:`predicted_prevalence` call this so their coefficient posteriors never
    diverge.

    Parameters
    ----------
    theta : ndarray
        Either ``(n, K)`` for a point estimate or ``(M, n, K)`` for draws.
    X : ndarray
        Design matrix ``(n, p)`` — intercept already prepended.
    link, groups, hat, XtX_inv, dof : as in :func:`estimate_effect`.
    topic_list : list[int]
        Topic indices to fit (validated by the caller).

    Returns
    -------
    list of ``(beta (p,), Sigma (p, p), r2 float)``
    """
    pooled = theta.ndim == 3
    if pooled:
        nsims_inner = theta.shape[0]
    # The fast batched path is plain (unweighted) OLS without clustering; survey
    # weights route through the per-topic slow path (weighted hat/XtX_inv supplied).
    fast = link == "identity" and groups is None and weights is None
    p = X.shape[1]
    n = X.shape[0]

    # Fast batched path for plain OLS without clustering.
    if fast and pooled:
        Yt = theta[:, :, topic_list]                          # (M, n, T)
        B = np.einsum("pn,snt->spt", hat, Yt)                 # (M, p, T)
        R = Yt - np.einsum("np,spt->snt", X, B)
        ss = np.einsum("snt,snt->st", R, R)                   # (M, T)
        within_scale = (ss / dof).mean(axis=0)                # (T,)
        beta_mean = B.mean(axis=0)                            # (p, T)
        tss = ((Yt - Yt.mean(axis=1, keepdims=True)) ** 2).sum(axis=1)  # (M, T)
        with np.errstate(divide="ignore", invalid="ignore"):
            r2_all = np.where(tss > 0, 1.0 - ss / tss, 0.0).mean(axis=0)  # (T,)
        out = []
        for i in range(len(topic_list)):
            between = np.cov(B[:, :, i], rowvar=False) if nsims_inner > 1 else np.zeros((p, p))
            Sigma = within_scale[i] * XtX_inv + (1.0 + 1.0 / nsims_inner) * np.atleast_2d(between)
            out.append((beta_mean[:, i], Sigma, float(r2_all[i])))
        return out

    if fast:
        Y = theta[:, topic_list]                              # (n, T)
        B = hat @ Y                                           # (p, T)
        R = Y - X @ B
        ss = np.einsum("nt,nt->t", R, R)                      # (T,)
        tss = ((Y - Y.mean(axis=0)) ** 2).sum(axis=0)         # (T,)
        with np.errstate(divide="ignore", invalid="ignore"):
            r2_all = np.where(tss > 0, 1.0 - ss / tss, 0.0)
        out = []
        for i in range(len(topic_list)):
            sigma2 = float(ss[i]) / dof
            Sigma = sigma2 * XtX_inv
            out.append((B[:, i], Sigma, float(r2_all[i])))
        return out

    # Slow path: GLM / cluster-robust, per-topic.
    out = []
    for t in topic_list:
        if pooled:
            betas = np.empty((nsims_inner, p))
            within = np.zeros((p, p))
            r2s = np.empty(nsims_inner)
            for m in range(nsims_inner):
                b, cov_m, r2_m = _fit_one(theta[m, :, t], X, link=link, groups=groups,
                                           hat=hat, XtX_inv=XtX_inv, dof=dof,
                                           weights=weights)
                betas[m] = b
                within += cov_m
                r2s[m] = r2_m
            within /= nsims_inner
            beta = betas.mean(axis=0)
            between = np.cov(betas, rowvar=False) if nsims_inner > 1 else np.zeros((p, p))
            Sigma = within + (1.0 + 1.0 / nsims_inner) * np.atleast_2d(between)
            out.append((beta, Sigma, float(r2s.mean())))
        else:
            beta, cov, r2 = _fit_one(theta[:, t], X, link=link, groups=groups,
                                     hat=hat, XtX_inv=XtX_inv, dof=dof,
                                     weights=weights)
            out.append((beta, cov, r2))
    return out


def estimate_effect(
    doc_topic,
    X=None,
    *,
    data=None,
    formula=None,
    feature_names=None,
    topics=None,
    add_intercept=True,
    ci=0.95,
    cluster=None,
    weights=None,
    random=None,
    link="identity",
    corpus=None,
    nsims=None,
    seed=0,
    uncertainty="global",
):
    """Regress each topic's proportion on document covariates.

    Pass a point estimate of θ for an ordinary OLS, or a *stack of posterior
    draws* of θ for the **method of composition** — the uncertainty-propagating
    procedure R ``stm`` uses (Treier & Jackman 2008). With draws, each one is
    regressed and the results are pooled by Rubin's rules, so the reported
    standard errors include the topic-estimation uncertainty, not just OLS
    sampling error. Get draws with :func:`posterior_theta_samples`.

    A **point** θ gives OLS standard errors that treat the topic proportions as
    fixed and so *understate* uncertainty. For a model with a θ posterior, prefer
    draws (or pass the model with ``nsims=``). For a cluster/embedding model with no
    posterior (e.g. BERTopic), method-of-composition is unavailable; pass the model
    (not just its ``doc_topic`` array) so this is flagged, and use
    ``standard_errors(..., method="bootstrap")`` to quantify uncertainty.

    ``uncertainty`` (STM/CTM only, when the θ posterior is drawn here via a model
    + ``nsims``) selects the draw covariance, matching R ``stm``'s
    ``thetaPosterior`` ``type=``. It defaults to ``"global"`` — R
    ``estimateEffect``'s default — which draws every document from one shared
    covariance (the global topic-model uncertainty) and so widens the intervals
    relative to ``"local"`` (each document's own variational covariance, tbci's
    former behavior). ``"none"`` propagates no topic uncertainty (OLS on the point
    θ). It has no effect when you pass a precomputed draw array or a Dirichlet
    (Gibbs) model.

    For paper-grade inference two extras matter:

    - ``cluster`` — a length-``num_docs`` array of group labels (e.g. speaker,
      user, outlet). Text data is almost always nested, and ignoring it
      understates uncertainty. Supplying it switches the standard errors to the
      **cluster-robust** (CR1) sandwich estimator. (With posterior draws, each
      draw is clustered and the per-draw covariances are then Rubin-pooled.)
    - ``link`` — ``"identity"`` (default OLS), ``"logit"`` (fractional logit, via
      binomial quasi-likelihood), or ``"log"`` (quasi-Poisson). Because topic
      proportions live in ``[0, 1]``, the logit link keeps fitted values in
      bounds where OLS can wander outside them (Papke & Wooldridge). Non-identity
      links report heteroskedasticity- or cluster-robust standard errors; the
      heteroskedasticity-robust GLM SE is HC0 (no ``n/(n-p)`` factor), matching
      statsmodels' GLM sandwich and the Papke–Wooldridge convention. The identity
      link without ``cluster`` reports classical OLS standard errors; under
      ``cluster`` both links use the CR1 cluster-robust sandwich.
    - ``weights`` — a length-``num_docs`` array of (survey) weights, or a column
      name in ``data``. Switches to weighted least squares: documents enter the
      regression in proportion to their weight, so a weighted sample (e.g. a
      survey-weighted corpus, or documents weighted by length) estimates the
      population-level effect. Composes with ``cluster`` (weighted cluster-robust
      SEs) and with ``link``. Matches faSTM's weighted ``estimateEffect``.
    - ``random`` — an lme4-style random-intercept term ``"(1 | group)"`` (with
      ``group`` a column of ``data``). Fits a mixed model — the fixed-effect design
      plus a random intercept per group — by REML for each posterior draw, then
      Rubin-pools the fixed effects, matching faSTM's ``estimateEffect(... ~ x +
      (1 | group))``. Use it when documents are nested in units (state, outlet,
      author) whose baseline topic level varies: the random intercept soaks up that
      between-unit variation so the fixed-effect SEs are not understated. The
      estimated group and residual standard deviations are attached as
      ``TopicEffect.varcomp``. Only a random *intercept* is supported (not random
      slopes), with ``link="identity"`` and no ``cluster``/``weights``.

    Specifying the design. Give the covariates one of two ways: a prebuilt design
    matrix as ``X`` (with ``feature_names``), or an R-style ``formula`` together
    with a ``data`` frame, which builds ``X`` for you via
    :func:`tbci.design.design_matrix`. **Use the same design you fit the model with.**
    The effects regression is on the covariates you pass here, not on whatever
    went into ``STM.fit``; if they differ, the coefficients answer a different
    question than the model. The reliable pattern is to build the design once and
    pass the identical ``X`` (or the identical ``formula`` + ``data``) to both
    ``fit`` and ``estimate_effect``.

    Parameters
    ----------
    doc_topic : array or fitted model
        Either ``(num_docs, num_topics)`` — a point θ (``model.doc_topic``) for
        plain OLS — or ``(nsims, num_docs, num_topics)`` — posterior θ draws for
        method-of-composition pooling. You may also pass the **fitted model**
        itself: with ``nsims`` (and ``corpus=`` for a Gibbs model) the right θ
        posterior is drawn for you; without ``nsims`` its point θ is used.
    X : array (num_docs, p)
        Document covariates (design matrix); build nonlinear/interaction terms
        with :func:`spline` / :func:`interaction`. An intercept is prepended when
        ``add_intercept`` is True.
    feature_names : list[str], optional
        Column names for ``X``. Defaults to ``feature_0 ...``.
    data : pandas.DataFrame, optional
        Used with ``formula`` to build the design matrix; ignored when ``X`` is
        given. A string ``cluster`` is read as a column of this frame.
    formula : str, optional
        R-style formula (e.g. ``"~ party + spline(year, df=3)"``) evaluated
        against ``data`` to build ``X`` and ``feature_names``, via
        :func:`tbci.design.design_matrix` (needs the optional ``tbci[formula]``
        extra). Pass either ``X`` or ``formula`` + ``data``, not both.
    topics : sequence[int], optional
        Restrict to these topics. Defaults to all.
    ci : float
        Confidence level for the (normal-approximation) intervals.
    uncertainty : {"global", "local", "none"}
        Draw covariance for the STM/CTM θ posterior when it is sampled here
        (model + ``nsims``); R ``stm``'s ``thetaPosterior`` ``type=``. Defaults
        to ``"global"`` (R ``estimateEffect``'s default; shared covariance,
        wider CIs). See the discussion above. Ignored for precomputed draws or
        Dirichlet models.

    Returns
    -------
    EffectList
        A ``list`` of one :class:`TopicEffect` per topic (index and iterate it
        like any list). For a tidy long table with one row per (topic, feature),
        call the container's :meth:`~EffectList.to_frame`::

            table = tbci.effects.estimate_effect(model, X, feature_names=names).to_frame()

        (equivalent to
        ``pd.concat([e.to_frame() for e in result], ignore_index=True)``).
    """
    # Formula path: build X and feature_names from an R-style formula + a
    # DataFrame. A string `cluster` is read as a column of that frame.
    if formula is not None:
        if data is None:
            raise ValueError("formula= requires data= (a pandas DataFrame).")
        from .formulas import design_matrix

        X, feature_names = design_matrix(formula, data)
        if isinstance(cluster, str):
            cluster = np.asarray(data[cluster])
        if isinstance(weights, str):
            weights = np.asarray(data[weights], dtype=np.float64)
    elif X is None:
        raise ValueError("provide X (a design matrix), or formula= with data=.")
    if isinstance(weights, str):
        raise ValueError("weights= as a column name requires formula= with data=.")

    # Random-intercept spec: read the grouping factor from `data`.
    group_raw = None
    if random is not None:
        if link != "identity":
            raise ValueError("random= is only supported with link='identity'")
        if cluster is not None or weights is not None:
            raise ValueError("random= cannot be combined with cluster= or weights=")
        group_name = _parse_random_intercept(random)
        if data is None or group_name not in getattr(data, "columns", []):
            raise ValueError(
                f"random= needs data= with a '{group_name}' column"
            )
        group_raw = np.asarray(data[group_name])

    # Accept a fitted model as the first argument and draw theta internally: with
    # nsims, the family-appropriate posterior is sampled for method-of-composition
    # standard errors (no hand-wiring a sampler); without it, the point theta is
    # used for plain OLS.
    if uncertainty not in ("global", "local", "none"):
        raise ValueError(
            f"uncertainty must be 'global', 'local', or 'none' (got {uncertainty!r})"
        )
    if hasattr(doc_topic, "doc_topic") and not isinstance(doc_topic, np.ndarray):

        _model = doc_topic
        if nsims:
            doc_topic = composition_theta(
                _model, corpus, nsims=nsims, seed=seed, uncertainty=uncertainty
            )
        else:
            # A model with no posterior over theta (a cluster/embedding model such as
            # BERTopic) has no method-of-composition path, so this is plain OLS on a
            # point estimate: the topic proportions are treated as fixed and the SEs
            # understate uncertainty. standard_errors()/effect_plot refuse in this
            # case; warn here too rather than returning confident-looking CIs. (A
            # posterior model used at its point theta is the documented OLS baseline
            # and can upgrade via nsims=, so it is not warned.)
            if model_family(_model) == "none":
                warnings.warn(
                    f"{type(_model).__name__} has no posterior over topic "
                    "proportions, so these standard errors are ordinary least "
                    "squares on a point estimate: they treat the proportions as "
                    "fixed and understate uncertainty. Method-of-composition "
                    "intervals are unavailable for this model; use "
                    "standard_errors(model, corpus, of='effect', method='bootstrap') "
                    "to quantify uncertainty.",
                    stacklevel=2,
                )
            doc_topic = np.asarray(_model.doc_topic, dtype=np.float64)

    theta = np.asarray(doc_topic, dtype=np.float64)
    pooled = theta.ndim == 3
    if pooled:
        nsims, n, num_topics = theta.shape
    elif theta.ndim == 2:
        n, num_topics = theta.shape
    else:
        raise ValueError("doc_topic must be 2-D (num_docs, K) or 3-D (nsims, num_docs, K)")

    X, names = _coerce_design(X, feature_names)
    if X.shape[0] != n:
        raise ValueError(f"X has {X.shape[0]} rows but doc_topic has {n} documents")

    if names is None:
        names = [f"feature_{i}" for i in range(X.shape[1])]
    if len(names) != X.shape[1]:
        raise ValueError("feature_names length must match X columns")
    if add_intercept:
        # If X already carries a constant column, prepending another intercept makes
        # the design collinear and shifts every coefficient label by one, so coef[1]
        # is a duplicate intercept rather than the first real covariate (#775 T1.2).
        # Skip the auto-add and say which column looked like an intercept, instead of
        # silently producing a rank-deficient design.
        const = [i for i in range(X.shape[1]) if np.ptp(X[:, i]) == 0.0]
        if const:
            warnings.warn(
                f"add_intercept=True but X already has a constant column at index "
                f"{const[0]} ({names[const[0]]!r}); not adding a second intercept "
                "(that would split the intercept across collinear columns and shift "
                "every coefficient label). Pass add_intercept=False to silence this.",
                UserWarning,
                stacklevel=2,
            )
        else:
            X = np.hstack([np.ones((n, 1)), X])
            names = ["intercept"] + names

    if link not in ("identity", "logit", "log"):
        raise ValueError("link must be 'identity', 'logit', or 'log'")
    groups = None
    if cluster is not None:
        cluster = np.asarray(cluster)
        if cluster.shape[0] != n:
            raise ValueError("cluster must have one label per document")
        groups = [np.where(cluster == g)[0] for g in np.unique(cluster)]

    if weights is not None:
        weights = np.asarray(weights, dtype=np.float64)
        if weights.shape[0] != n:
            raise ValueError("weights must have one value per document")
        if np.any(weights < 0) or not np.all(np.isfinite(weights)):
            raise ValueError("weights must be finite and non-negative")

    p = X.shape[1]
    # A rank-deficient design (e.g. a bring-your-own full dummy set plus the
    # default add_intercept=True, or an X that already carries its own intercept)
    # is silently solved by the pseudoinverse, which returns an arbitrary
    # minimum-norm split of the collinear effect across the tied columns. The
    # per-column coefficients are then not identified and easy to misread as
    # meaningful. R's estimateEffect warns and adds a ridge; we warn.
    if n >= p:
        rank = np.linalg.matrix_rank(X)
        if rank < p:
            warnings.warn(
                f"design matrix is rank-deficient ({rank} independent columns for "
                f"{p} coefficients): the columns are collinear (a common cause is a "
                f"full set of dummies plus add_intercept=True, or an X that already "
                f"contains an intercept column). The pseudoinverse returns an "
                f"arbitrary minimum-norm split of the shared effect, so the "
                f"individual coefficients are not identified. Drop a redundant "
                f"column (e.g. one_hot(..., drop_first=True) or add_intercept=False), "
                f"or use the formula= path, which handles this for you.",
                stacklevel=2,
            )
    # Cluster-robust SEs need many clusters. With G < 2 the sandwich meat
    # collapses to ~0 (SEs spuriously near zero); with G <= p the cluster vcov is
    # rank-deficient so some coefficients' SEs are understated. Previously silent.
    if groups is not None:
        n_g = len(groups)
        if n_g < 2:
            warnings.warn(
                f"cluster-robust standard errors need at least 2 clusters; got {n_g}. "
                f"The sandwich meat collapses and the reported SEs will be near zero "
                f"(spuriously confident). Drop cluster= or use a coarser grouping.",
                stacklevel=2,
            )
        elif n_g <= p:
            warnings.warn(
                f"cluster-robust standard errors have only {n_g} clusters for {p} "
                f"coefficients: the cluster covariance is rank-deficient (G <= p), so "
                f"some coefficients' SEs are unreliable (understated). Cluster-robust "
                f"inference is trustworthy only with many clusters.",
                stacklevel=2,
            )
    if weights is None:
        XtX_inv = np.linalg.pinv(X.T @ X)
        hat = XtX_inv @ X.T  # (p, n)
    else:
        Xw = X * weights[:, None]
        XtX_inv = np.linalg.pinv(Xw.T @ X)     # (X'WX)^-1
        hat = XtX_inv @ Xw.T                    # weighted: hat @ y = (X'WX)^-1 X'W y
    dof = max(n - p, 1)
    z_crit = _normal_ppf(0.5 + ci / 2.0)  # normal-approx critical value (no scipy)

    topic_list = list(range(num_topics)) if topics is None else list(topics)
    for t in topic_list:
        if t < 0 or t >= num_topics:
            raise ValueError(f"topic {t} out of range (num_topics={num_topics})")

    varcomp_by_topic = None
    if group_raw is not None:
        if group_raw.shape[0] != n:
            raise ValueError("random= group must have one label per document")
        _, group_codes = np.unique(group_raw, return_inverse=True)
        group_name = _parse_random_intercept(random)
        pooled_results = _pooled_random(theta, X, group_codes, topic_list)
        # Variance components: one REML fit per topic on the posterior-mean theta
        # (faSTM reports VarCorr from a single stable refit, not the pooled draws).
        theta_bar = theta.mean(axis=0) if theta.ndim == 3 else theta
        varcomp_by_topic = {}
        for t in topic_list:
            fit = _reml_random_intercept(theta_bar[:, t], X, group_codes)
            varcomp_by_topic[t] = {
                group_name: float(np.sqrt(max(fit["var_group"], 0.0))),
                "residual": float(np.sqrt(max(fit["var_resid"], 0.0))),
            }
    else:
        pooled_results = _pooled_coefficients(
            theta, X, link=link, groups=groups, hat=hat, XtX_inv=XtX_inv, dof=dof,
            topic_list=topic_list, weights=weights,
        )

    out = EffectList()
    for (beta, Sigma, r2), t in zip(pooled_results, topic_list):
        se = np.sqrt(np.clip(np.diag(Sigma), 0.0, None))
        with np.errstate(divide="ignore", invalid="ignore"):
            zvals = np.where(se > 0, beta / se, 0.0)
        out.append(
            TopicEffect(
                topic=t,
                feature_names=names,
                coef=beta,
                se=se,
                z=zvals,
                ci_low=beta - z_crit * se,
                ci_high=beta + z_crit * se,
                r_squared=r2,
                vcov=Sigma,
                varcomp=None if varcomp_by_topic is None else varcomp_by_topic[t],
            )
        )
    return out


@dataclass
class MarginalEffect:
    """One average marginal effect: a (topic, covariate term) pair.

    Produced by :func:`average_marginal_effects`. ``topic_name`` is the topic's
    label. ``ame`` is the average expected change in the topic's proportion for the
    covariate term (a unit change for a continuous covariate, a level-vs-reference
    contrast for a factor), averaged over the observed documents. ``se`` is its
    standard error and ``ci_low``/``ci_high`` the bounds of the confidence
    interval.
    """

    topic: int
    topic_name: str
    term: str
    ame: float
    se: float
    ci_low: float
    ci_high: float

    def as_dict(self) -> dict:
        return {
            "topic": self.topic,
            "topic_name": self.topic_name,
            "term": self.term,
            "ame": self.ame,
            "se": self.se,
            "ci_low": self.ci_low,
            "ci_high": self.ci_high,
        }


@dataclass
class AverageMarginalEffects:
    """The full set of average marginal effects for one covariate.

    Returned by :func:`average_marginal_effects`. Iterate ``.effects`` for the
    per-(topic, term) :class:`MarginalEffect` rows, or call :meth:`to_frame` for a
    tidy DataFrame.
    """

    covariate: str
    effects: list

    def __iter__(self):
        return iter(self.effects)

    def __len__(self):
        return len(self.effects)

    def to_frame(self):
        """Return a tidy pandas DataFrame, one row per (topic, term)."""
        import pandas as pd

        return pd.DataFrame([e.as_dict() for e in self.effects])


def average_marginal_effects(
    doc_topic,
    covariate,
    *,
    formula,
    data,
    topics=None,
    h=None,
    ci=0.95,
    cluster=None,
    weights=None,
    corpus=None,
    nsims=None,
    seed=0,
    add_intercept=True,
):
    """Average marginal effects of a covariate on topic prevalence.

    The average expected change in a topic's proportion per unit of ``covariate``,
    averaged over the observed documents. For a **continuous** covariate this is
    the average numeric derivative (central difference); for a **factor** it is the
    average contrast of each non-reference level against the reference level. This
    is cleaner than reading raw regression coefficients, especially when the design
    has splines or interactions, where no single coefficient is the effect (cf. the
    ``margins`` package, and faSTM's ``ame()``).

    The marginal effect is computed on the identity (proportion) scale: each
    topic's prevalence is regressed on the design via the method of composition
    (the same path as :func:`estimate_effect`), and the averaged design-change
    vector is contracted with the per-topic coefficient posterior, propagating
    topic-estimation uncertainty into the standard error via the Rubin-pooled
    coefficient covariance.

    Parameters
    ----------
    doc_topic : array or fitted model
        As in :func:`estimate_effect` — a fitted model (theta drawn internally
        when ``nsims`` is given), a ``(num_docs, K)`` point theta, or
        ``(nsims, num_docs, K)`` posterior draws.
    covariate : str
        Column in ``data`` to compute marginal effects for.
    formula : str
        R-style formula for the design (must reference ``covariate``). Splines are
        replayed with the training knots, so a perturbed covariate uses the same
        basis as the fit.
    data : pandas.DataFrame
        One row per document; the design is rebuilt on perturbed copies of it.
    topics : sequence[int], optional
        Restrict to these topics. Defaults to all.
    h : float, optional
        Step for the numeric derivative of a continuous covariate. Defaults to
        ``0.01 * sd(covariate)``.
    ci : float
        Confidence level for the (normal-approximation) intervals.
    cluster, weights : optional
        Passed through to :func:`estimate_effect` for the underlying regression
        (cluster-robust SEs, survey weights). When ``weights`` is given the
        design-change is averaged with those weights (a population marginal
        effect); otherwise it is a plain sample average.
    corpus, nsims, seed, add_intercept : optional
        As in :func:`estimate_effect`.

    Returns
    -------
    AverageMarginalEffects
        Iterable of :class:`MarginalEffect`; ``.to_frame()`` for a tidy table.
    """
    if formula is None or data is None:
        raise ValueError("average_marginal_effects requires formula= and data=.")
    if covariate not in data.columns:
        raise ValueError(f"covariate {covariate!r} is not a column of data.")

    from .formulas import _KnotCapturingContext, design_matrix, design_matrix_predict

    # Underlying per-topic regression (identity link): gives coef + full vcov.
    effects = estimate_effect(
        doc_topic, formula=formula, data=data, topics=topics, ci=ci,
        cluster=cluster, weights=weights, link="identity", corpus=corpus,
        nsims=nsims, seed=seed, add_intercept=add_intercept,
    )

    # Capture training knots/factor encoding so perturbed designs match the fit.
    knot_ctx = _KnotCapturingContext()
    design_matrix(formula, data, _knot_ctx=knot_ctx)

    def _design(df):
        Xd, _ = design_matrix_predict(formula, df, knot_ctx)
        if add_intercept:
            Xd = np.hstack([np.ones((Xd.shape[0], 1)), Xd])
        return Xd

    if weights is not None:
        w = np.asarray(weights, dtype=np.float64)
        def _wmean(M):
            return (w[:, None] * M).sum(axis=0) / w.sum()
    else:
        def _wmean(M):
            return M.mean(axis=0)

    from pandas.api.types import is_bool_dtype, is_numeric_dtype

    col = data[covariate]
    is_factor = (not is_numeric_dtype(col)) or is_bool_dtype(col)

    contrasts = {}  # term name -> averaged design-change vector
    if is_factor:
        levels = sorted(map(str, col.dropna().unique()))
        ref = levels[0]
        d_ref = _design(data.assign(**{covariate: ref}))
        for lv in levels[1:]:
            d_lv = _design(data.assign(**{covariate: lv}))
            contrasts[f"{covariate}{lv}"] = _wmean(d_lv - d_ref)
    else:
        x = np.asarray(col, dtype=np.float64)
        hh = h if h is not None else 0.01 * float(np.std(x))
        if hh <= 0:
            raise ValueError("covariate has zero variance; cannot form a derivative.")
        d_plus = _design(data.assign(**{covariate: x + hh}))
        d_minus = _design(data.assign(**{covariate: x - hh}))
        contrasts[covariate] = _wmean((d_plus - d_minus) / (2.0 * hh))

    z_crit = _normal_ppf(0.5 + ci / 2.0)
    rows = []
    for eff in effects:
        coef = np.asarray(eff.coef, dtype=np.float64)
        Sigma = np.asarray(eff.vcov, dtype=np.float64)
        tname = getattr(eff, "topic_name", None) or f"topic_{eff.topic}"
        for term, cv in contrasts.items():
            est = float(cv @ coef)
            var = float(cv @ Sigma @ cv)
            se = float(np.sqrt(max(var, 0.0)))
            rows.append(MarginalEffect(
                topic=eff.topic,
                topic_name=tname,
                term=term,
                ame=est,
                se=se,
                ci_low=est - z_crit * se,
                ci_high=est + z_crit * se,
            ))
    return AverageMarginalEffects(covariate=covariate, effects=rows)


@dataclass
class PredictedPrevalence:
    """Predicted topic prevalence at a covariate grid, with simulation-based CIs.

    Produced by :func:`predicted_prevalence`. Each entry covers one topic across
    all grid points (for ``at``/``continuous``) or the contrast between two
    settings (for ``contrast``).

    Attributes
    ----------
    topic : int
        Zero-based topic index.
    topic_name : str
        Human-readable label (``topic_names`` from the model, or ``"topic_k"``).
    mode : str
        One of ``"at"``, ``"contrast"``, or ``"continuous"``.
    grid : list
        Reference covariate values: a list of dicts for ``at`` / ``continuous``
        (one per grid row), or ``[setting_a, setting_b]`` for ``contrast``.
    estimate : np.ndarray
        Mean predicted prevalence (or contrast), one entry per grid point.
    ci_low : np.ndarray
        Lower bound of the ``ci``-level simulation interval.
    ci_high : np.ndarray
        Upper bound.
    covariate : str or None
        For ``continuous``, the name of the swept covariate (convenient for
        plotting); ``None`` otherwise.

    Notes
    -----
    ``estimate``/``ci_low``/``ci_high`` are always arrays, one entry per grid
    point, even for a ``contrast`` (which has a single point). For that single
    -point case use the scalar helpers ``value`` and ``ci`` — ``f"{pp.value:+.3f}"``
    formats, whereas ``f"{pp.estimate:+.3f}"`` raises because ``estimate`` is an
    array. For every case, ``to_frame()`` gives a tidy per-point DataFrame.
    """

    topic: int
    topic_name: str
    mode: str
    grid: list
    estimate: np.ndarray
    ci_low: np.ndarray
    ci_high: np.ndarray
    covariate: str | None = None

    @property
    def value(self) -> float:
        """The single predicted value as a float. Valid when there is exactly one
        grid point (every ``contrast``, or a one-row ``at``); raises otherwise,
        directing you to ``estimate`` (the array) or ``to_frame()``."""
        est = np.atleast_1d(self.estimate)
        if est.size != 1:
            raise ValueError(
                f"value is only defined for a single grid point; this result has "
                f"{est.size}. Use estimate (the array, one per grid point) or "
                "to_frame()."
            )
        return float(est[0])

    @property
    def ci(self) -> tuple:
        """The single ``(ci_low, ci_high)`` as floats, under the same one-grid
        -point condition as :attr:`value`."""
        lo, hi = np.atleast_1d(self.ci_low), np.atleast_1d(self.ci_high)
        if lo.size != 1:
            raise ValueError(
                f"ci is only defined for a single grid point; this result has "
                f"{lo.size}. Use ci_low/ci_high (arrays) or to_frame()."
            )
        return float(lo[0]), float(hi[0])

    @property
    def grid_values(self) -> list:
        """The grid as a flat list, uniform across modes — so you can zip it with
        ``estimate`` without special-casing the mode (#775 T3.2). ``grid`` itself
        holds dicts for ``at``/``continuous`` but the two setting labels for
        ``contrast``, so indexing it directly (e.g. ``float(pp.grid[i])``) breaks
        across modes. This returns the swept covariate's value per point for
        ``continuous`` (floats), the two labels for ``contrast``, and one dict per
        row for ``at``."""
        if self.mode == "continuous" and self.covariate is not None:
            return [float(g[self.covariate]) if isinstance(g, dict) else float(g)
                    for g in self.grid]
        return list(self.grid)

    def to_frame(self):
        """Return a tidy pandas DataFrame with one row per grid point.

        Columns are ``topic``, ``topic_name``, any covariate column(s),
        ``estimate``, ``ci_low``, and ``ci_high``.
        """
        import pandas as pd

        rows = []
        for idx, (est, lo, hi) in enumerate(
            zip(self.estimate, self.ci_low, self.ci_high)
        ):
            row: dict = {
                "topic": self.topic,
                "topic_name": self.topic_name,
            }
            if self.mode == "contrast":
                row["contrast"] = str(self.grid[idx]) if idx < len(self.grid) else ""
            else:
                g = self.grid[idx] if idx < len(self.grid) else {}
                if isinstance(g, dict):
                    row.update(g)
                else:
                    row["value"] = g
            row["estimate"] = float(est)
            row["ci_low"] = float(lo)
            row["ci_high"] = float(hi)
            rows.append(row)
        return pd.DataFrame(rows)


def _build_reference_rows(
    at,
    contrast,
    continuous,
    data,
    formula,
    feature_names,
    X_train,
    knot_ctx,
    npoints,
    add_intercept,
):
    """Build the design rows ``X_new`` for the prediction grid.

    Returns ``(X_new (G, p), grid_labels, covariate_name_or_None)``.
    ``X_new`` already includes the intercept column when ``add_intercept``.
    """
    import pandas as pd
    from .formulas import design_matrix_predict

    if continuous is not None:
        # Sweep the named continuous covariate over its observed range. The range
        # comes from data[col] on the formula path, or straight from the design
        # column on the raw-X path — so a user who built X = design_matrix(...) can
        # sweep a design column without also passing data= (#775 T2.1).
        col = continuous
        fn = list(feature_names) if feature_names is not None else None
        if data is not None:
            x_obs = np.asarray(data[col], dtype=np.float64)
        elif fn is not None and col in fn:
            x_obs = np.asarray(X_train[:, fn.index(col)], dtype=np.float64)
        else:
            raise ValueError(
                f"continuous={col!r} needs the covariate's range. Pass data= (the "
                "training DataFrame), or pass X=/feature_names= where continuous= "
                "names one of the design columns"
                + (f" (feature_names={fn})" if fn is not None else "")
                + ". Note a basis-expanded term such as a spline (e.g. 'year' behind "
                "spline(year, df=3)) is not a single design column: sweep it with the "
                "formula=+data= path so the whole basis is re-evaluated at each grid "
                "point, not one basis column held against the others' means."
            )
        grid_vals = np.linspace(x_obs.min(), x_obs.max(), npoints)
        if formula is not None:
            if data is None:
                raise ValueError("continuous= with formula= requires data= (the training DataFrame).")
            # Hold all other numeric columns at their means, categoricals at their mode.
            ref = {}
            for c in data.columns:
                if c == col:
                    continue
                col_vals = data[c]
                try:
                    ref[c] = float(col_vals.mean())
                except (TypeError, AttributeError):
                    ref[c] = col_vals.mode()[0] if len(col_vals) > 0 else col_vals.iloc[0]
            grid_df = pd.DataFrame([{**ref, col: v} for v in grid_vals])
            X_new, _ = design_matrix_predict(formula, grid_df, knot_ctx)
        else:
            # Raw X path: only the swept column changes; others held at their means.
            if fn is None:
                raise ValueError(
                    "continuous= with raw X requires feature_names= to identify the column."
                )
            if col not in fn:
                raise ValueError(f"continuous={col!r} not in feature_names {fn}")
            ci_idx = fn.index(col)
            col_means = X_train.mean(axis=0)
            X_new = np.tile(col_means, (npoints, 1))
            X_new[:, ci_idx] = grid_vals
        if add_intercept:
            X_new = np.hstack([np.ones((X_new.shape[0], 1)), X_new])
        grid_labels = [{col: float(v)} for v in grid_vals]
        return X_new, grid_labels, col

    if contrast is not None:
        # Two covariate settings; result is the difference (setting_b - setting_a).
        if isinstance(contrast, dict):
            if len(contrast) != 1:
                raise ValueError(
                    "contrast= as a dict must have exactly one key: "
                    "{covariate: [value_a, value_b]}."
                )
            col, vals = next(iter(contrast.items()))
            if len(vals) != 2:
                raise ValueError(
                    "contrast= dict value must be a list of two levels, e.g. "
                    '{"party": ["D", "R"]}.'
                )
            setting_a, setting_b = vals
        elif len(contrast) == 2:
            setting_a, setting_b = contrast
            col = None  # no named column in the sequence form
        else:
            raise ValueError(
                "contrast= must be either a one-key dict mapping a covariate to its "
                'two levels, {"party": ["D", "R"]} (reports level_b - level_a), or a '
                "2-element sequence of covariate settings, (setting_a, setting_b). "
                f"Got {contrast!r} (length {len(contrast)})."
            )

        def _single_row(setting):
            """Build one design row for a covariate setting (dict or scalar)."""
            if data is not None and formula is not None:
                if isinstance(setting, dict):
                    base = {c: (data[c].mean() if data[c].dtype.kind in "fc" else data[c].mode()[0])
                            for c in data.columns}
                    base.update(setting)
                elif col is not None:
                    # scalar contrast value paired with the named column from the
                    # dict form: {col: [val_a, val_b]}
                    base = {c: (data[c].mean() if data[c].dtype.kind in "fc" else data[c].mode()[0])
                            for c in data.columns}
                    base[col] = setting
                else:
                    raise ValueError(
                        "contrast= as a 2-element sequence requires each element "
                        "to be a dict of covariate settings, e.g. "
                        "contrast=({'party': 'D', 'year': 2012}, {'party': 'R', 'year': 2012}). "
                        "To contrast one variable use the dict form: "
                        "contrast={'party': ['D', 'R']}."
                    )
                row_df = pd.DataFrame([base])
                X_row, _ = design_matrix_predict(formula, row_df, knot_ctx)
            elif feature_names is not None:
                fn = list(feature_names)
                col_means = X_train.mean(axis=0)
                x_row = col_means.copy()
                if isinstance(setting, dict):
                    for k, v in setting.items():
                        if k in fn:
                            x_row[fn.index(k)] = v
                elif col is not None:
                    if col in fn:
                        x_row[fn.index(col)] = setting
                else:
                    # 2-element sequence with raw X: treat the sequence as
                    # (value_for_feature_0, ...) — only valid for single-feature models.
                    if len(fn) == 1:
                        x_row[0] = float(setting)
                    else:
                        raise ValueError(
                            "contrast= as a 2-element scalar sequence is only supported "
                            "for single-feature models when using raw X. For multi-feature "
                            "models pass a dict: contrast={'feature_name': [val_a, val_b]}."
                        )
                X_row = x_row[None, :]
            else:
                raise ValueError(
                    "contrast= requires either (formula=, data=) or "
                    "(X=, feature_names=) to build reference rows."
                )
            return X_row  # (1, p_raw)

        Xa = _single_row(setting_a)
        Xb = _single_row(setting_b)
        if add_intercept:
            Xa = np.hstack([np.ones((1, 1)), Xa])
            Xb = np.hstack([np.ones((1, 1)), Xb])
        # Stack both rows; the caller computes the difference.
        X_new = np.vstack([Xa, Xb])
        grid_labels = [str(setting_a), str(setting_b)]
        return X_new, grid_labels, None

    if at is not None:
        # Explicit reference grid.
        if isinstance(at, dict):
            # Could be {col: value} (single row) or {col: [v1, v2, ...]} (grid).
            vals = list(at.values())
            if any(isinstance(v, (list, np.ndarray)) for v in vals):
                # Convert to a list of dicts: one per combination, iterating
                # over the first list-valued covariate and broadcasting scalars.
                list_vals = {k: (v if isinstance(v, (list, np.ndarray)) else [v])
                             for k, v in at.items()}
                max_len = max(len(v) for v in list_vals.values())
                at_rows = []
                for i in range(max_len):
                    at_rows.append({k: (v[i % len(v)] if isinstance(v, (list, np.ndarray)) else v)
                                    for k, v in at.items()})
            else:
                at_rows = [at]
        elif hasattr(at, "iterrows"):
            # pandas DataFrame
            at_rows = [dict(row) for _, row in at.iterrows()]
        else:
            at_rows = list(at)

        X_parts = []
        for row_dict in at_rows:
            if data is not None and formula is not None:
                base = {c: (data[c].mean() if data[c].dtype.kind in "fc"
                            else data[c].mode()[0])
                        for c in data.columns}
                base.update(row_dict)
                row_df = pd.DataFrame([base])
                X_row, _ = design_matrix_predict(formula, row_df, knot_ctx)
            elif feature_names is not None:
                fn = list(feature_names)
                col_means = X_train.mean(axis=0)
                x_row = col_means.copy()
                for k, v in row_dict.items():
                    if k in fn:
                        x_row[fn.index(k)] = v
                X_row = x_row[None, :]
            else:
                raise ValueError(
                    "at= requires either (formula=, data=) or (X=, feature_names=)."
                )
            X_parts.append(X_row)
        X_new = np.vstack(X_parts)
        if add_intercept:
            X_new = np.hstack([np.ones((X_new.shape[0], 1)), X_new])
        grid_labels = at_rows
        return X_new, grid_labels, None

    raise ValueError("One of at=, contrast=, or continuous= must be supplied.")


class PredictedPrevalenceList(list):
    """The result of :func:`predicted_prevalence`: a ``list`` of per-topic
    :class:`PredictedPrevalence` objects.

    It *is* a plain ``list`` (index, iterate, ``len()``), with the same two
    conveniences its sibling :class:`EffectList` gives so the return-type zoo
    (#742) stays uniform: a container-level :meth:`to_frame` (no
    ``pd.concat([p.to_frame() for p in result])`` boilerplate), and a summary
    ``repr`` instead of dumping every :class:`PredictedPrevalence`.
    """

    def to_frame(self):
        """One tidy DataFrame for the whole call: every element's per-point
        :meth:`PredictedPrevalence.to_frame` concatenated. Empty when there are
        no rows."""
        import pandas as pd

        if not self:
            return pd.DataFrame()
        return pd.concat([p.to_frame() for p in self], ignore_index=True)

    def __repr__(self) -> str:
        if not self:
            return "PredictedPrevalenceList([])"
        mode = getattr(self[0], "mode", "?")
        return (f"PredictedPrevalenceList: {len(self)} topics, mode={mode!r}; "
                ".to_frame() for the tidy per-point table")


def predicted_prevalence(
    model,
    *,
    X=None,
    formula=None,
    data=None,
    feature_names=None,
    at=None,
    contrast=None,
    continuous=None,
    npoints=50,
    topics=None,
    link="identity",
    ci=0.95,
    nsims=25,
    n_sim=2000,
    corpus=None,
    seed=0,
    add_intercept=True,
):
    """Predicted topic prevalence at chosen covariate values, with simulation-based CIs.

    This is the model-agnostic counterpart of R ``stm``'s ``plot.estimateEffect``.
    It works on any model whose document-topic matrix supports
    :func:`~tbci.effects.composition_theta` (STM, CTM, LDA, keyATM covariate,
    DMR, SeededLDA, ...) because it regresses the composition-theta draws on the
    design matrix — exactly as :func:`estimate_effect` does — and then pushes
    coefficient posterior draws through the link at new covariate values rather
    than reporting the coefficients themselves.

    Three modes mirror ``stm``'s ``method`` argument:

    - ``at=`` (**point grid**) — a dict ``{covariate: value}`` or a small DataFrame
      of reference rows; returns predicted theta per topic per row, with CI.
    - ``contrast=`` (**difference**) — two covariate settings, e.g.
      ``contrast={"party": ["D", "R"]}``; returns the difference in predicted
      theta between the two settings per topic, with CI.
    - ``continuous=`` (**smooth curve**) — a column name; sweeps the covariate
      over its observed range on a ``npoints``-point grid, holding all other
      columns at their means. Works from either path: with ``formula=``+``data=``
      the sweep re-evaluates the whole formula (spline terms use the training
      knots, not re-fit to the new grid); with a raw ``X``+``feature_names`` it
      sweeps the named **design column** and needs no ``data=`` (the range is read
      off that column). A basis-expanded term (e.g. ``year`` behind
      ``spline(year, df=3)``) is not a single column, so sweep it via the
      ``formula=``+``data=`` path.

    Parameters
    ----------
    model : fitted tbci model
        Any model whose theta supports the composition method (Gibbs or
        logistic-normal). Pass the model itself; theta draws are generated
        internally.
    X : array (num_docs, p), optional
        Raw design matrix. Provide either ``X`` (with optional ``feature_names``)
        or ``formula`` + ``data``.
    formula : str, optional
        R-style formula, e.g. ``"~ party + spline(year, df=3)"``.
    data : pandas.DataFrame, optional
        One row per document; required with ``formula=``. Also used to build
        reference rows for ``continuous=`` / ``contrast=``.
    feature_names : list[str], optional
        Column names for ``X``. Required for ``continuous=`` or ``contrast=``
        when using the raw ``X`` path.
    at : dict or DataFrame, optional
        Reference covariate settings for point predictions.
    contrast : dict or 2-element sequence, optional
        Two covariate settings; the result is their difference (second minus
        first). Two accepted forms: a one-key dict mapping a covariate to its two
        levels, ``{"party": ["D", "R"]}`` (reports ``R - D``); or a 2-element
        sequence of full settings, ``(setting_a, setting_b)``. A 3-tuple such as
        ``("party", "D", "R")`` is *not* accepted — use the dict form.
    continuous : str, optional
        Column name to sweep over its observed range.
    npoints : int
        Number of grid points for ``continuous=``. Default 50.
    topics : list[int], optional
        Restrict to these topics. Defaults to all.
    link : str
        ``"identity"`` (default), ``"logit"``, or ``"log"``. Applied to the
        linear predictor when computing predicted prevalence.
    ci : float
        Confidence level for the simulation-based interval. Default 0.95.
    nsims : int
        Composition theta draws for Rubin's-rules pooling. Default 25.
    n_sim : int
        Number of coefficient posterior draws for the simulation CI. Default 2000.
    corpus : Corpus or token lists, optional
        Required for Gibbs models that did not retain ``theta_draws``.
    seed : int
        RNG seed.
    add_intercept : bool
        Prepend an intercept column to the design matrix. Default True.

    Returns
    -------
    list[PredictedPrevalence]
        One object per topic (in ``topics`` order, or all topics). Each has
        ``.estimate``, ``.ci_low``, ``.ci_high`` arrays (one entry per grid
        point) and a ``.to_frame()`` method for a tidy DataFrame.
    """
    from .formulas import _KnotCapturingContext

    # --- build training design matrix ----------------------------------------
    knot_ctx = _KnotCapturingContext()
    if formula is not None:
        if data is None:
            raise ValueError("formula= requires data= (a pandas DataFrame).")
        from .formulas import design_matrix
        X_train, feature_names = design_matrix(formula, data, _knot_ctx=knot_ctx)
    elif X is not None:
        X_train = np.asarray(X, dtype=np.float64)
        if X_train.ndim == 1:
            X_train = X_train[:, None]
    else:
        raise ValueError("provide X (a design matrix), or formula= with data=.")

    # --- draw theta ----------------------------------------------------------
    theta = composition_theta(model, corpus, nsims=nsims, seed=seed)  # (M, D, K)
    m, n, num_topics = theta.shape
    if X_train.shape[0] != n:
        raise ValueError(
            f"X has {X_train.shape[0]} rows but the model's doc_topic has {n} docs"
        )

    names = list(feature_names) if feature_names is not None else [
        f"feature_{i}" for i in range(X_train.shape[1])
    ]
    if len(names) != X_train.shape[1]:
        raise ValueError("feature_names length must match X columns")

    if link not in ("identity", "logit", "log"):
        raise ValueError("link must be 'identity', 'logit', or 'log'")

    # Add intercept to training matrix.
    X_full = np.hstack([np.ones((n, 1)), X_train]) if add_intercept else X_train
    names_full = (["intercept"] + names) if add_intercept else names

    p = X_full.shape[1]
    XtX_inv = np.linalg.pinv(X_full.T @ X_full)
    hat = XtX_inv @ X_full.T
    dof = max(n - p, 1)

    topic_list = list(range(num_topics)) if topics is None else list(topics)
    for t in topic_list:
        if t < 0 or t >= num_topics:
            raise ValueError(f"topic {t} out of range (num_topics={num_topics})")

    # --- get per-topic coefficient posterior ---------------------------------
    pooled = _pooled_coefficients(
        theta, X_full, link=link, groups=None, hat=hat, XtX_inv=XtX_inv, dof=dof,
        topic_list=topic_list,
    )

    # --- build reference design rows X_new ----------------------------------
    X_new, grid_labels, cov_name = _build_reference_rows(
        at=at,
        contrast=contrast,
        continuous=continuous,
        data=data,
        formula=formula,
        feature_names=names,
        X_train=X_train,
        knot_ctx=knot_ctx,
        npoints=npoints,
        add_intercept=add_intercept,
    )
    # X_new already has intercept prepended by _build_reference_rows.
    G = X_new.shape[0]

    # --- simulation-based CI ------------------------------------------------
    rng = np.random.default_rng(seed)
    mode = "contrast" if contrast is not None else ("continuous" if continuous is not None else "at")

    # Topic names
    topic_names_all = list(getattr(model, "topic_names", [])) or [
        f"topic_{t}" for t in range(num_topics)
    ]

    alpha = 1.0 - ci
    q_lo = alpha / 2.0
    q_hi = 1.0 - alpha / 2.0

    out: list[PredictedPrevalence] = []
    for (beta, Sigma, _r2), t in zip(pooled, topic_list):
        # Sampling square root of the coefficient covariance via eigendecomposition,
        # clipping tiny negative eigenvalues from float noise. Do NOT add an absolute
        # Cholesky jitter (`+1e-10*I`): its contribution `1e-10*||X_new[g]||^2` to
        # `Var(eta_g)` is not scale-invariant, so on a large/uncentered spline covariate
        # (e.g. `day` in [0, 3500], where the grid rows have norm ~1e4) it swamps the true
        # variance and inflates/asymmetrises the confidence band (issue #882). The eigh
        # square root needs no jitter and gives a scale-invariant band.
        w, v = np.linalg.eigh(0.5 * (Sigma + Sigma.T))
        L = v @ np.diag(np.sqrt(np.clip(w, 0.0, None)))

        # Draw n_sim coefficient vectors from the posterior N(beta, Sigma).
        Z = rng.standard_normal((n_sim, p))
        beta_draws = beta[None, :] + Z @ L.T  # (n_sim, p)

        # Predicted prevalence at each grid point.
        eta = beta_draws @ X_new.T  # (n_sim, G)
        pred = _link_inv(eta, link)  # (n_sim, G)

        if mode == "contrast":
            # Difference: setting_b (row 1) minus setting_a (row 0).
            diff = pred[:, 1] - pred[:, 0]  # (n_sim,)
            estimates = np.array([float(diff.mean())])
            ci_lo = np.array([float(np.percentile(diff, q_lo * 100))])
            ci_hi = np.array([float(np.percentile(diff, q_hi * 100))])
        else:
            estimates = pred.mean(axis=0)
            ci_lo = np.percentile(pred, q_lo * 100, axis=0)
            ci_hi = np.percentile(pred, q_hi * 100, axis=0)

        tname = topic_names_all[t] if t < len(topic_names_all) else f"topic_{t}"
        grid_out = [grid_labels[0], grid_labels[1]] if mode == "contrast" else grid_labels
        out.append(PredictedPrevalence(
            topic=t,
            topic_name=tname,
            mode=mode,
            grid=grid_out,
            estimate=estimates,
            ci_low=ci_lo,
            ci_high=ci_hi,
            covariate=cov_name,
        ))
    return PredictedPrevalenceList(out)


def _is_model(obj):
    """A fitted tbci model (as opposed to a raw array)."""
    return hasattr(obj, "doc_topic") and not isinstance(obj, np.ndarray)


_FAMILY_OVERRIDES = {"DETM": "none", "DTM": "none", "Scholar": "none",
                     "TopicsOverTime": "none", "GDMR": "dirichlet"}


def model_family(model):
    """Which method-of-composition theta sampler suits ``model``."""
    declared = getattr(model, "model_family", None)
    if declared in ("logistic_normal", "dirichlet", "none", "external"):
        return declared
    override = _FAMILY_OVERRIDES.get(type(model).__name__)
    if override is not None:
        return override
    cls = type(model)
    if hasattr(cls, "eta_mean") and hasattr(cls, "eta_cov"):
        return "logistic_normal"
    if hasattr(cls, "alpha") and hasattr(cls, "doc_topic"):
        return "dirichlet"
    return "none"







def _doc_lengths_for(model, corpus):
    if corpus is None:
        # A fitted Gibbs model retains its own per-document lengths (issue #32),
        # so the Dirichlet fallback is self-sufficient without re-threading the
        # corpus. Older / other models that did not retain them still need one.
        own = getattr(model, "doc_lengths", None)
        if own is None or len(own) == 0:
            raise ValueError(
                "a Gibbs model needs corpus= (the Corpus it was fit on, or the "
                "token lists) to recover per-document lengths for Dirichlet theta "
                "draws; this model did not retain its own doc_lengths"
            )
        lengths = np.asarray(own, dtype=np.float64)
    elif hasattr(corpus, "doc_lengths"):
        lengths = np.asarray(corpus.doc_lengths, dtype=np.float64)
    else:
        lengths = np.asarray([len(d) for d in corpus], dtype=np.float64)
    d = np.asarray(model.doc_topic).shape[0]
    if lengths.shape[0] != d:
        raise ValueError(
            f"corpus has {lengths.shape[0]} documents but the model's doc_topic has "
            f"{d} rows; pass the same Corpus the model was fit on (pruning can drop "
            "documents — use that Corpus so lengths line up)"
        )
    return lengths


def _resample_draws(draws, nsims, seed):
    """Match a stored draw stack ``(S, D, K)`` to exactly ``nsims`` draws: return
    as-is when ``S == nsims``, take an evenly spaced subset when ``S > nsims``, or
    resample with replacement when ``S < nsims`` (Rubin's-rules pooling still sees
    only the ``S`` distinct draws, but the downstream shape is honored)."""
    draws = np.asarray(draws, dtype=np.float64)
    s = draws.shape[0]
    if s == nsims:
        return draws
    if s > nsims:
        idx = np.linspace(0, s - 1, nsims).round().astype(int)
        return draws[idx]
    rng = np.random.default_rng(seed)
    return draws[rng.integers(0, s, size=nsims)]


def composition_theta(model, corpus=None, *, nsims=25, seed=0, uncertainty="local"):
    """Draw ``nsims`` theta matrices for method-of-composition, auto-selecting the
    sampler from the model family. Returns ``(nsims, num_docs, num_topics)``.

    For the Gibbs family this prefers a model's retained MCMC ``theta_draws`` (real
    cross-sweep posterior samples; issue #31) when present, which also means no
    ``corpus`` is needed. It falls back to :func:`dirichlet_theta_samples` (the
    within-document Dirichlet approximation, which does need ``corpus`` for the
    document lengths) when the model was fit with ``keep_theta_draws=False``.

    ``uncertainty`` applies only to the logistic-normal (STM/CTM) family and is
    forwarded to :func:`posterior_theta_samples` (``"local"`` / ``"global"`` /
    ``"none"``, R ``stm``'s ``thetaPosterior`` types); it is ignored for the
    Dirichlet family, whose draws come from the retained MCMC state."""
    fam = model_family(model)
    if fam == "logistic_normal":
        return posterior_theta_samples(
            model, nsims=nsims, seed=seed, uncertainty=uncertainty
        )
    if fam == "dirichlet":
        draws = getattr(model, "theta_draws", None)
        if draws is not None and len(draws):
            return _resample_draws(draws, nsims, seed)
        lengths = _doc_lengths_for(model, corpus)
        return dirichlet_theta_samples(
            np.asarray(model.doc_topic, dtype=np.float64), lengths, nsims=nsims, seed=seed
        )
    raise ValueError(
        f"{type(model).__name__} has no posterior over theta for "
        "method='composition' (no logistic-normal or Dirichlet structure). "
        "Pass external_draws to tbci.causal.products.extract, or use standard_errors with method='bootstrap'."
    )


def prevalence_ci(model, groups, *, ci=0.95, normalize=True, corpus=None,
                  nsims=None, seed=0, labels=None):
    """Per-group topic prevalence with posterior credible bands.

    Splits the documents by ``groups`` (one label per document) and, within each
    group, reports the mean topic prevalence with an empirical credible interval
    drawn from the model's posterior over theta. For each posterior draw and each
    group we average theta over the documents in that group, giving a
    ``(S, num_groups, num_topics)`` stack of per-draw group prevalences; the point
    estimate is the posterior mean over draws and the band is the empirical
    ``(1-ci)/2`` and ``(1+ci)/2`` quantiles.

    This is the draws-based companion to :func:`by_strata`. ``by_strata`` widens a
    descriptive interval by Rubin's rules (a normal approximation); ``prevalence_ci``
    reads the credible band straight off the posterior draws, which is what
    keyATM's ``plot_timetrend`` does. It is model-neutral: the draws come from
    :func:`composition_theta`, so it prefers a Gibbs model's retained MCMC
    ``theta_draws`` (pass ``keep_theta_draws=True`` at fit) and otherwise falls
    back to the Dirichlet approximation (Gibbs, needs ``corpus=``) or the
    logistic-normal posterior (STM/CTM). :func:`tbci.time_prevalence_ci` is the
    dynamic-keyATM wrapper, with ``groups`` the timestamps and ``labels`` fixed to
    the model's ``time_labels``.

    Parameters
    ----------
    model
        A fitted model with a posterior over theta (any Dirichlet or
        logistic-normal model).
    groups
        One label per document; documents are pooled within each distinct value.
    ci
        Credible-interval coverage (default 0.95 gives a 95 percent band).
    normalize
        When ``True`` (default), each per-draw per-group prevalence row is rescaled
        to sum to 1 before the summary statistics, so it reads as a topic share.
    corpus
        The ``Corpus`` (or token lists) the model was fit on. Needed only when the
        model has no retained ``theta_draws`` and the Dirichlet fallback must
        recover document lengths.
    nsims
        Number of posterior draws. ``None`` (default) uses all retained MCMC draws
        as they are; an integer resamples to that many via :func:`composition_theta`.
    seed
        Seed for the draw sampler (used only on the resample / fallback paths).
    labels
        Optional explicit ordering of the group labels (matched to ``groups`` by
        string form). When omitted, groups are sorted by their string form.

    Returns
    -------
    dict
        ``labels`` (the group labels in row order), and ``mean``, ``ci_low``,
        ``ci_high``, ``sd`` each a ``(num_groups, num_topics)`` array.
    """
    draws = getattr(model, "theta_draws", None)
    if draws is not None and len(draws) and nsims is None:
        draws = np.asarray(draws, dtype=np.float64)          # use all retained draws
    else:
        draws = composition_theta(model, corpus, nsims=nsims or 25, seed=seed)
    if draws.ndim != 3:
        raise ValueError(
            f"theta draws must be 3-D (num_draws, num_docs, num_topics); got {draws.shape}"
        )
    s, d, k = draws.shape

    groups = np.asarray(groups)
    if groups.shape[0] != d:
        raise ValueError(
            f"groups has length {groups.shape[0]} but the model has {d} documents; "
            "groups must be one label per document"
        )

    def _canon(v):
        # Match groups to labels by string form, but render an integer-valued
        # float as the plain integer ("2013.0" -> "2013"). A dynamic keyATM
        # stores time_labels as int-like strings while the fit-time timestamps
        # are often a float year array; without this, str(2013.0) != "2013"
        # would spuriously report every period as missing (issue #739).
        if isinstance(v, (float, np.floating)) and np.isfinite(v) and float(v).is_integer():
            return str(int(v))
        return str(v)

    group_str = np.asarray([_canon(v) for v in groups])
    if labels is None:
        uniq = sorted(np.unique(groups), key=_canon)
        labels = [u.item() if hasattr(u, "item") else u for u in uniq]
    label_to_idx = {_canon(lbl): i for i, lbl in enumerate(labels)}
    missing = set(group_str) - set(label_to_idx)
    if missing:
        raise ValueError(f"groups contains values not in labels: {sorted(missing)}")
    idx = np.array([label_to_idx[g] for g in group_str], dtype=np.intp)

    per_draw = np.zeros((s, len(labels), k), dtype=np.float64)
    for t in range(len(labels)):
        mask = idx == t
        if mask.any():
            per_draw[:, t, :] = draws[:, mask, :].mean(axis=1)

    if normalize:
        row_sums = per_draw.sum(axis=2, keepdims=True)
        nz = row_sums > 0
        per_draw = np.where(nz, per_draw / np.where(nz, row_sums, 1.0), 0.0)

    lo = (1.0 - ci) / 2.0
    return {
        "labels": list(labels),
        "mean": per_draw.mean(axis=0),
        "ci_low": np.quantile(per_draw, lo, axis=0),
        "ci_high": np.quantile(per_draw, 1.0 - lo, axis=0),
        "sd": per_draw.std(axis=0, ddof=1) if s > 1 else np.zeros((len(labels), k)),
    }


@dataclass
class TopicPrevalence:
    """Mean prevalence of one topic with an uncertainty-propagated interval."""

    topic: int
    name: str
    estimate: float
    se: float
    ci_low: float
    ci_high: float
    alignment_quality: float | None = None  # bootstrap only: mean Jaccard
    alignment_margin: float | None = None    # bootstrap only: match unambiguity
    reliable: bool = True

    def as_dict(self) -> dict:
        d = {
            "topic": self.topic,
            "name": self.name,
            "estimate": self.estimate,
            "se": self.se,
            "ci": (self.ci_low, self.ci_high),
            "reliable": self.reliable,
        }
        if self.alignment_quality is not None:
            d["alignment_quality"] = self.alignment_quality
            d["alignment_margin"] = self.alignment_margin
        return d


@dataclass
class TopWordUncertainty:
    """Per-topic top words with bootstrap inclusion probabilities."""

    topic: int
    name: str
    words: list  # (word, inclusion_prob, ci_low, ci_high)
    alignment_quality: float
    alignment_margin: float
    reliable: bool

    def as_dict(self) -> dict:
        return {
            "topic": self.topic,
            "name": self.name,
            "words": [
                {"word": w, "inclusion_prob": p, "ci": (lo, hi)}
                for (w, p, lo, hi) in self.words
            ],
            "alignment_quality": self.alignment_quality,
            "alignment_margin": self.alignment_margin,
            "reliable": self.reliable,
        }


def _resolve_design(X, formula, data):
    """Return ``(X, feature_names)`` from either a design matrix or a formula."""
    if formula is not None:
        if data is None:
            raise ValueError("formula= requires data= (a pandas DataFrame).")
        from .formulas import design_matrix

        return design_matrix(formula, data)
    if X is None:
        raise ValueError("of='effect' needs X (a design matrix) or formula= with data=.")
    return np.asarray(X, dtype=np.float64), None


def _top_word_strings(model, topn):
    """Per-topic ordered top-`topn` word strings, and the same as sets."""
    phi = np.asarray(model.topic_word, dtype=np.float64)
    vocab = list(model.vocabulary)
    lists = [[vocab[i] for i in np.argsort(phi[t])[::-1][:topn]] for t in range(phi.shape[0])]
    return lists, [set(w) for w in lists]


def _match_to_reference(ref_sets, boot_sets):
    """Hungarian-match a refit's topics to the reference by top-word Jaccard
    (vocabulary-independent). Returns ``(match[i]->j, quality, margin)``, where
    ``quality[i]`` is the Jaccard with the matched topic and ``margin[i]`` is how
    much better that match is than the next-best boot topic. A small margin means
    the match is ambiguous (e.g. topics that split/merge, or a reference whose
    topics are not distinct) even when the Jaccard itself looks high, so it is the
    reliable flag for unstable alignment."""

    k, kb = len(ref_sets), len(boot_sets)
    jac = np.zeros((k, kb))
    for i, rs in enumerate(ref_sets):
        for j, bs in enumerate(boot_sets):
            union = rs | bs
            jac[i, j] = (len(rs & bs) / len(union)) if union else 0.0
    cost = 1.0 - jac
    match, quality, margin = {}, [0.0] * k, [0.0] * k
    for i, j in _hungarian(cost):
        match[i] = j
        quality[i] = float(jac[i, j])
        if kb > 1:
            others = np.delete(jac[i], j)
            margin[i] = float(jac[i, j] - np.max(others))
        else:
            margin[i] = float(jac[i, j])
    return match, quality, margin


def _bootstrap_refits(model, docs, *, n_boot, topn, seed, model_factory, refit,
                      tick=None, **fit_kwargs):
    """Refit on `n_boot` document resamples, matching each refit's topics back to
    the reference model. Yields ``(picks, boot_model, match, jaccard)`` per
    resample. `refit(picks)->fitted model` overrides the default
    factory+fit path (use it for embedding models, where embeddings must be
    resampled alongside the documents)."""

    k = np.asarray(model.topic_word).shape[0]
    _, ref_sets = _top_word_strings(model, topn)
    d = len(docs)
    if d < 2:
        raise ValueError("need at least two documents to resample")

    if refit is None:
        if model_factory is None:
            cls = type(model)

            def model_factory(s, _cls=cls, _k=k):  # noqa: ANN001
                try:
                    return _cls(num_topics=_k, seed=s)
                except TypeError as exc:
                    raise TypeError(
                        f"could not rebuild {_cls.__name__} for the bootstrap; pass "
                        "model_factory=callable(seed)->unfitted model, or "
                        "refit=callable(doc_indices)->fitted model (needed for "
                        "models whose fit takes embeddings)."
                    ) from exc

        def refit(picks, _b_seed=None):  # noqa: ANN001
            m = model_factory(_b_seed)
            m.fit([docs[i] for i in picks], **fit_kwargs)
            return m

    # Decide refit's arity once, by inspecting its signature, rather than calling
    # the 2-arg form and treating any TypeError as "this is a 1-arg hook". A
    # TypeError raised *inside* refit (a bad kwarg, a type error in the hook body)
    # would otherwise be misread as an arity mismatch and silently retried as
    # refit(picks) — running every resample at the default seed and returning SEs
    # computed from mis-seeded refits with no error or warning.
    try:
        takes_seed = True
        inspect.signature(refit).bind(np.empty(0), seed + 1)
    except TypeError:
        takes_seed = False

    rng = np.random.RandomState(seed)
    for b in range(n_boot):
        picks = rng.randint(0, d, size=d)
        boot = refit(picks, seed + b + 1) if takes_seed else refit(picks)
        _, boot_sets = _top_word_strings(boot, topn)
        match, quality, margin = _match_to_reference(ref_sets, boot_sets)
        if tick is not None:
            tick()
        yield picks, boot, match, quality, margin


def standard_errors(
    model,
    corpus=None,
    *,
    of="effect",
    method="composition",
    formula=None,
    data=None,
    X=None,
    feature_names=None,
    nsims=25,
    n_boot=200,
    topn=10,
    ci=0.95,
    seed=0,
    min_alignment=0.5,
    min_margin=0.1,
    model_factory=None,
    refit=None,
    progress=None,
    **fit_kwargs,
):
    """Standard errors for the quantities people publish, with topic-estimation
    uncertainty propagated — one entry point across the model families (issue #15).

    Parameters
    ----------
    model : a fitted tbci model.
    corpus : the ``Corpus`` (or token lists) the model was fit on. Required for
        ``method="composition"`` on a Gibbs model (for document lengths) and for
        ``method="bootstrap"`` (to resample documents).
    of : ``"effect"`` (covariate effects, needs ``formula``/``data`` or ``X``),
        ``"prevalence"`` (each topic's mean proportion), or ``"top_words"``
        (per-topic top-word stability; ``method="bootstrap"`` only).
    method : ``"composition"`` (default) draws theta from the model's posterior and
        pools by Rubin's rules — cheap, no refit, sound for effects/prevalence on
        STM/CTM/LDA/keyATM. ``"bootstrap"`` refits on resampled documents and
        aligns topics across refits — the only route for ``of="top_words"`` and for
        the embedding models, but it flags topics whose alignment is unstable.
    nsims : composition theta draws. n_boot : bootstrap resamples.
    min_alignment : a bootstrap topic whose mean top-word Jaccard with the
        reference falls below this is flagged ``reliable=False`` and its SE is
        suppressed (set to NaN), since a split/merge corrupts the estimate.
    min_margin : a topic is also flagged unreliable when its match is *ambiguous*
        — the best-matching refit topic is less than ``min_margin`` better (in
        Jaccard) than the next-best. This catches the case a high Jaccard misses:
        topics whose top words are not distinct, so the alignment is arbitrary.

    Returns
    -------
    ``of="effect"`` -> ``list[TopicEffect]`` (as :func:`estimate_effect`);
    ``of="prevalence"`` -> ``list[TopicPrevalence]``;
    ``of="top_words"`` -> ``list[TopWordUncertainty]``.
    """
    if of not in ("effect", "prevalence", "top_words"):
        raise ValueError("of must be 'effect', 'prevalence', or 'top_words'")
    if method not in ("composition", "bootstrap"):
        raise ValueError("method must be 'composition' or 'bootstrap'")
    if method == "composition" and of == "top_words":
        raise ValueError(
            "of='top_words' needs method='bootstrap'; the composition method only "
            "propagates theta (document-topic) uncertainty, not topic-word uncertainty."
        )

    z = _z_for(ci)

    if method == "composition":
        if of == "effect":
            Xm, fnames = _resolve_design(X, formula, data)
            draws = composition_theta(model, corpus, nsims=nsims, seed=seed)
            return estimate_effect(
                draws, X=Xm, feature_names=feature_names or fnames, ci=ci
            )
        # of == "prevalence"
        draws = composition_theta(model, corpus, nsims=nsims, seed=seed)
        return _prevalence_composition(draws, _topic_names(model, draws.shape[2]), z)

    names = _topic_names(model, np.asarray(model.topic_word).shape[0])

    # method == "bootstrap"
    docs = corpus.documents() if hasattr(corpus, "documents") else corpus
    if docs is None:
        raise ValueError("method='bootstrap' needs corpus= (a Corpus or token lists)")
    docs = [list(d) for d in docs]
    from .progress import resolve_progress, report

    reporter = resolve_progress(progress, "standard_errors")
    steps = int(n_boot) + 1
    report(reporter, 0, steps)
    done = {"value": 0}

    def tick():
        done["value"] += 1
        report(reporter, done["value"], steps)

    if of == "effect":
        Xm, fnames = _resolve_design(X, formula, data)
        result = _effect_bootstrap(
            model, docs, Xm, feature_names or fnames, names, z, n_boot, topn, seed,
            min_alignment, min_margin, model_factory, refit, tick=tick, **fit_kwargs,
        )
        report(reporter, steps, steps)
        return result
    if of == "prevalence":
        result = _prevalence_bootstrap(
            model, docs, names, z, n_boot, topn, seed, min_alignment, min_margin,
            model_factory, refit, tick=tick, **fit_kwargs,
        )
        report(reporter, steps, steps)
        return result
    result = _top_words_bootstrap(
        model, docs, names, z, n_boot, topn, seed, min_alignment, min_margin,
        model_factory, refit, tick=tick, **fit_kwargs,
    )
    report(reporter, steps, steps)
    return result


def _z_for(ci):

    return _normal_ppf(0.5 + ci / 2.0)


def _topic_names(model, k):
    return list(getattr(model, "topic_names", [])) or [f"topic_{t}" for t in range(k)]


def _prevalence_composition(draws, names, z):
    draws = np.asarray(draws, dtype=np.float64)  # (M, D, K)
    m, d, _ = draws.shape
    per_draw = draws.mean(axis=1)  # (M, K) prevalence per draw
    estimate = per_draw.mean(axis=0)
    between = per_draw.var(axis=0, ddof=1) if m > 1 else np.zeros_like(estimate)
    within = draws.var(axis=1, ddof=1).mean(axis=0) / d  # mean sampling var of the mean
    total = within + (1.0 + 1.0 / m) * between
    se = np.sqrt(np.clip(total, 0.0, None))
    return [
        TopicPrevalence(t, names[t], float(estimate[t]), float(se[t]),
                        float(estimate[t] - z * se[t]), float(estimate[t] + z * se[t]))
        for t in range(len(names))
    ]


def _aligned_theta(boot, match, k):
    """Reorder a refit's doc_topic columns into the reference topic order."""
    theta = np.asarray(boot.doc_topic, dtype=np.float64)
    out = np.full((theta.shape[0], k), np.nan)
    for i in range(k):
        j = match.get(i)
        if j is not None and j < theta.shape[1]:
            out[:, i] = theta[:, j]
    return out


def _prevalence_bootstrap(model, docs, names, z, n_boot, topn, seed, min_alignment,
                          min_margin, model_factory, refit, tick=None, **fit_kwargs):
    k = len(names)
    ref_prev = np.asarray(model.doc_topic, dtype=np.float64).mean(axis=0)
    samples = [[] for _ in range(k)]
    quals, margins = [[] for _ in range(k)], [[] for _ in range(k)]
    for picks, boot, match, quality, margin in _bootstrap_refits(
        model, docs, n_boot=n_boot, topn=topn, seed=seed,
        model_factory=model_factory, refit=refit, tick=tick, **fit_kwargs,
    ):
        th = _aligned_theta(boot, match, k)
        col = th.mean(axis=0)
        for i in range(k):
            if not np.isnan(col[i]):
                samples[i].append(col[i])
            quals[i].append(quality[i])
            margins[i].append(margin[i])
    out = []
    for i in range(k):
        q, mg, reliable = _reliability(quals[i], margins[i], min_alignment, min_margin, len(samples[i]))
        se = float(np.std(samples[i], ddof=1)) if reliable else float("nan")
        est = float(ref_prev[i])
        lo = est - z * se if reliable else float("nan")
        hi = est + z * se if reliable else float("nan")
        out.append(TopicPrevalence(i, names[i], est, se, lo, hi, q, mg, reliable))
    return out


def _reliability(quals, margins, min_alignment, min_margin, n_samples):
    """Mean Jaccard, mean match margin, and whether a bootstrap topic's SE can be
    trusted: the match must be both close (Jaccard) and unambiguous (margin), with
    at least two usable resamples."""
    q = float(np.mean(quals)) if quals else 0.0
    mg = float(np.mean(margins)) if margins else 0.0
    reliable = q >= min_alignment and mg >= min_margin and n_samples >= 2
    return q, mg, reliable


def _top_words_bootstrap(model, docs, names, z, n_boot, topn, seed, min_alignment,
                         min_margin, model_factory, refit, tick=None, **fit_kwargs):
    k = len(names)
    ref_lists, _ = _top_word_strings(model, topn)
    # inclusion[i][w] = count of resamples whose matched topic keeps word w in its top-topn
    counts = [{w: 0 for w in ref_lists[i]} for i in range(k)]
    quals, margins = [[] for _ in range(k)], [[] for _ in range(k)]
    n_used = 0
    for picks, boot, match, quality, margin in _bootstrap_refits(
        model, docs, n_boot=n_boot, topn=topn, seed=seed,
        model_factory=model_factory, refit=refit, tick=tick, **fit_kwargs,
    ):
        boot_lists, _ = _top_word_strings(boot, topn)
        n_used += 1
        for i in range(k):
            quals[i].append(quality[i])
            margins[i].append(margin[i])
            j = match.get(i)
            bset = set(boot_lists[j]) if j is not None and j < len(boot_lists) else set()
            for w in ref_lists[i]:
                if w in bset:
                    counts[i][w] += 1
    out = []
    b = max(n_used, 1)
    for i in range(k):
        q, mg, reliable = _reliability(quals[i], margins[i], min_alignment, min_margin, b)
        words = []
        for w in ref_lists[i]:
            p = counts[i][w] / b
            se = (p * (1.0 - p) / b) ** 0.5
            lo, hi = max(0.0, p - z * se), min(1.0, p + z * se)
            words.append((w, float(p), float(lo), float(hi)))
        out.append(TopWordUncertainty(i, names[i], words, q, mg, reliable))
    return out


def _effect_bootstrap(model, docs, X, feature_names, names, z, n_boot, topn, seed,
                      min_alignment, min_margin, model_factory, refit, tick=None,
                      **fit_kwargs):

    k = len(names)
    X = np.asarray(X, dtype=np.float64)
    # Reference coefficients from the full fit (point theta, OLS). Only the point
    # estimates are used here; the SE comes from the bootstrap spread, so the CI
    # level passed to estimate_effect is irrelevant.
    ref = {e.topic: e for e in estimate_effect(
        np.asarray(model.doc_topic, dtype=np.float64), X=X, feature_names=feature_names,
    )}
    fnames = ref[0].feature_names
    p = len(fnames)
    coefs = [[] for _ in range(k)]  # per topic, list of coef vectors
    quals, margins = [[] for _ in range(k)], [[] for _ in range(k)]
    for picks, boot, match, quality, margin in _bootstrap_refits(
        model, docs, n_boot=n_boot, topn=topn, seed=seed,
        model_factory=model_factory, refit=refit, tick=tick, **fit_kwargs,
    ):
        for i in range(k):
            quals[i].append(quality[i])
            margins[i].append(margin[i])
        th = _aligned_theta(boot, match, k)
        if th.shape[0] != X.shape[0]:
            continue  # a refit that dropped documents would misalign X; skip it
        Xb = X[picks]
        eff = {e.topic: e for e in estimate_effect(th, X=Xb, feature_names=feature_names)}
        for i in range(k):
            e = eff.get(i)
            if e is not None and not np.any(np.isnan(e.coef)):
                coefs[i].append(e.coef)
    out = []
    for i in range(k):
        q, mg, reliable = _reliability(quals[i], margins[i], min_alignment, min_margin, len(coefs[i]))
        est = ref[i].coef
        se = np.std(np.vstack(coefs[i]), axis=0, ddof=1) if (reliable and len(coefs[i]) >= 2) else np.full(p, np.nan)
        with np.errstate(divide="ignore", invalid="ignore"):
            zz = est / se
        msg = ""
        if not reliable:
            reasons = []
            if q < min_alignment:
                reasons.append(f"mean alignment Jaccard {q:.3f} < min_alignment {min_alignment:.3f}")
            if mg < min_margin:
                reasons.append(f"mean match margin {mg:.3f} < min_margin {min_margin:.3f}")
            if len(coefs[i]) < 2:
                reasons.append(f"only {len(coefs[i])} valid resample fits < 2 required")
            msg = "suppressed because " + "; ".join(reasons)
        out.append(TopicEffect(
            topic=i, feature_names=fnames, coef=est, se=se, z=zz,
            ci_low=est - z * se, ci_high=est + z * se, r_squared=float("nan"),
            reliable=reliable, message=msg,
        ))
    return out


@dataclass
class PermutationResult:
    """Result of :func:`permutation_test` for one topic.

    Attributes
    ----------
    topic : int
        Topic index (aligned to the reference model).
    topic_name : str
        Topic label (or ``"topic_t"`` when no labels are set).
    observed : float
        Observed difference in mean prevalence between the two covariate groups.
    null : numpy.ndarray, shape (n_perm,)
        Per-permutation covariate effects (the null distribution).
    pvalue : float
        Two-sided p-value: proportion of permutations whose absolute effect
        equals or exceeds the absolute observed effect.
    """

    topic: int
    topic_name: str
    observed: float
    null: np.ndarray
    pvalue: float

    def as_dict(self) -> dict:
        """Return a plain-dict summary (omits the full null array)."""
        return {
            "topic": self.topic,
            "topic_name": self.topic_name,
            "observed": self.observed,
            "pvalue": self.pvalue,
            "null_mean": float(self.null.mean()),
            "null_std": float(self.null.std(ddof=1)) if len(self.null) > 1 else float("nan"),
        }


def _binary_covariate_effect(theta, covariate):
    """Mean prevalence difference (group1 - group0) for each topic column.

    Parameters
    ----------
    theta : array (num_docs, num_topics)
    covariate : array (num_docs,), binary 0/1

    Returns
    -------
    array (num_topics,) — effect per topic
    """
    c = np.asarray(covariate, dtype=np.float64)
    mask1 = c == 1.0
    mask0 = c == 0.0
    if not mask1.any() or not mask0.any():
        return np.zeros(theta.shape[1])
    return theta[mask1].mean(axis=0) - theta[mask0].mean(axis=0)


def _covariate_kwarg_for(model):
    """Return the keyword name used to pass a prevalence covariate to model.fit().

    Returns a string (the kwarg name) for model families that accept a
    covariate at fit time, or None for covariate-free models (plain LDA, HDP,
    etc.) that should be fitted without one.

    The mapping mirrors each model family's public API:
      - STM / STS: second positional arg named ``prevalence``
      - DMR: second positional arg named ``features``
      - KeyATM: keyword arg ``covariates``
    """
    cls_name = type(model).__name__
    if cls_name in ("STM", "STS"):
        return "prevalence"
    if cls_name == "DMR":
        return "features"
    if cls_name == "KeyATM":
        return "covariates"
    # For any other model, inspect fit() for known covariate parameter names.
    fit_fn = getattr(type(model), "fit", None)
    if fit_fn is not None:
        try:
            params = inspect.signature(fit_fn).parameters
            for name in ("prevalence", "features", "covariates"):
                if name in params:
                    return name
        except (ValueError, TypeError):
            pass
    return None


def permutation_test(
    model,
    corpus,
    covariate,
    *,
    n_perm=100,
    topics=None,
    topn=10,
    seed=0,
    model_factory=None,
    iters=None,
    progress=None,
):
    """Permutation test for a binary prevalence covariate (R ``stm``'s ``permutationTest``).

    Assesses whether a binary document-level covariate genuinely shifts topic
    prevalence, or whether an apparent association could arise by chance. Each
    permutation randomly reassigns the covariate at its empirical rate, refits
    the model from fresh starting values (passing the permuted covariate to the
    model for covariate-aware families), aligns the refit topics to the
    reference (using the Hungarian top-word matcher from
    :func:`~tbci.validation._hungarian`), and records the covariate's effect
    on every topic. The observed effect for each topic is then compared to the
    permutation null to compute a two-sided p-value.

    Parameters
    ----------
    model : a fitted tbci model.
        The reference fit. Its type is used to build each permutation refit
        (``type(model)(num_topics=K, seed=s)``), unless ``model_factory`` is
        given. The model must expose ``doc_topic``, ``topic_word``, and
        ``vocabulary``.
    corpus : list of token lists or a ``Corpus``.
        The documents the model was fit on. Each permutation refits on the
        same documents with a shuffled covariate.
    covariate : array-like (num_docs,), binary (0/1 or True/False).
        The binary prevalence covariate to test. Must have exactly two unique
        values; they are mapped to 0 and 1 in sorted order.
    n_perm : int
        Number of permutation refits. Higher values give more stable p-values;
        100 is enough for a screening test, 500 for publication.
    topics : sequence of int, optional
        Restrict the output to these topic indices. Defaults to all topics.
    topn : int
        Top-word count used for topic alignment across refits.
    seed : int
        Master RNG seed. Permutation seeds are derived as ``seed + perm_index``.
    model_factory : callable(seed) -> unfitted model, optional
        Override the default ``type(model)(num_topics=K, seed=s)`` builder. Use
        this when the model's constructor needs extra arguments (e.g. keyword
        lists for KeyATM, or content covariates for STM).
    iters : int, optional
        Iterations for each permutation refit. When ``None`` the refit's default
        iteration count is used. Pass a smaller value (e.g. ``iters=100``) to
        speed up screening tests.

    Returns
    -------
    list of :class:`PermutationResult`
        One entry per topic (restricted to ``topics`` when given), each with
        the observed effect, the permutation null distribution, and a two-sided
        p-value.

    Notes
    -----
    For covariate-aware models (STM, DMR, KeyATM) the permuted covariate is
    passed directly to each refit so the null model is correctly specified
    (matching R ``stm``'s ``permutationTest`` behaviour). For covariate-free
    models (LDA, HDP, etc.) permuting the labels used only in the effect
    statistic remains a valid null.

    The p-value uses the ``(1 + count) / (1 + n_perm)`` convention, so it is
    never exactly zero. Permutation statistics that are NaN (from unmatched
    topics in variable-K refits such as HDP) are dropped from the null before
    computing the p-value; the effective n is reduced accordingly.
    """
    # --- resolve corpus to token lists ----------------------------------------
    if hasattr(corpus, "documents"):
        docs = corpus.documents()
    else:
        docs = [list(d) for d in corpus]

    n_docs = len(docs)
    theta_ref = np.asarray(model.doc_topic, dtype=np.float64)
    if theta_ref.shape[0] != n_docs:
        raise ValueError(
            f"corpus has {n_docs} documents but model.doc_topic has "
            f"{theta_ref.shape[0]} rows; pass the same documents the model "
            "was fit on"
        )

    # --- validate and normalise the binary covariate --------------------------
    cov_raw = np.asarray(covariate)
    if cov_raw.shape != (n_docs,):
        raise ValueError(
            f"covariate must have shape ({n_docs},); got {cov_raw.shape}"
        )
    unique_vals = np.unique(cov_raw)
    if len(unique_vals) != 2:
        raise ValueError(
            "covariate must be binary (exactly two unique values); "
            f"got {len(unique_vals)}: {unique_vals.tolist()}"
        )
    # Map to 0/1 regardless of the input encoding (bool, {0,1}, {1,2}, …).
    cov = np.where(cov_raw == unique_vals[0], 0.0, 1.0)

    k = theta_ref.shape[1]
    topic_list = list(range(k)) if topics is None else list(topics)
    names = _topic_names(model, k)

    # --- top-word sets for the reference model (for alignment) ----------------
    _, ref_sets = _top_word_strings(model, topn)

    # --- observed effect -------------------------------------------------------
    obs_all = _binary_covariate_effect(theta_ref, cov)  # (k,)

    # --- detect covariate kwarg for this model family -------------------------
    # For covariate-aware models (STM, DMR, KeyATM) the permuted covariate is
    # passed to each refit so the null is correctly specified.  For plain LDA
    # and other covariate-free models this is None and we skip that argument.
    _cov_kwarg = _covariate_kwarg_for(model)

    # --- build the model factory and fit kwargs --------------------------------
    if model_factory is None:
        cls = type(model)

        def model_factory(s, _cls=cls, _k=k):
            try:
                return _cls(num_topics=_k, seed=s)
            except TypeError as exc:
                raise TypeError(
                    f"could not rebuild {_cls.__name__} for the permutation test; "
                    "pass model_factory=callable(seed)->unfitted model"
                ) from exc

    fit_kwargs = {}
    if iters is not None:
        fit_kwargs["iters"] = iters

    # --- permutation loop -----------------------------------------------------
    rng = np.random.RandomState(seed)
    rate = float(cov.mean())  # empirical rate of the positive class

    # null_effects[i] holds one float per permutation for topic i
    null_effects = {t: [] for t in topic_list}
    from .progress import resolve_progress, report

    reporter = resolve_progress(progress, "permutation_test")
    report(reporter, 0, n_perm)

    for perm in range(n_perm):
        perm_seed = seed + perm + 1
        cov_perm = (rng.random(n_docs) < rate).astype(np.float64)

        m_perm = model_factory(perm_seed)
        if _cov_kwarg is not None:
            # Covariate-aware model: pass the permuted covariate so the null
            # is correctly specified (mirrors R stm::permutationTest).
            m_perm.fit(docs, **{_cov_kwarg: cov_perm[:, None], **fit_kwargs})
        else:
            m_perm.fit(docs, **fit_kwargs)

        theta_perm = np.asarray(m_perm.doc_topic, dtype=np.float64)

        # Align permutation topics to the reference.
        _, perm_sets = _top_word_strings(m_perm, topn)
        match, _, _ = _match_to_reference(ref_sets, perm_sets)

        # Reorder perm theta columns into reference topic order.
        theta_aligned = np.full((n_docs, k), np.nan)
        for ref_t in range(k):
            perm_t = match.get(ref_t)
            if perm_t is not None and perm_t < theta_perm.shape[1]:
                theta_aligned[:, ref_t] = theta_perm[:, perm_t]

        # Compute effect for this permutation.
        eff_perm = _binary_covariate_effect(theta_aligned, cov_perm)

        for t in topic_list:
            null_effects[t].append(float(eff_perm[t]))
        report(reporter, perm + 1, n_perm)

    # --- assemble results ------------------------------------------------------
    out = []
    for t in topic_list:
        obs = float(obs_all[t])
        null = np.array(null_effects[t], dtype=np.float64)
        # Drop NaN entries (unmatched topics from variable-K models like HDP).
        null_valid = null[~np.isnan(null)]
        # Two-sided p-value using the (1 + count) / (1 + n) convention so
        # p is never exactly zero regardless of how extreme the observed stat is.
        n_valid = null_valid.size
        if n_valid > 0:
            pval = float((1 + np.sum(np.abs(null_valid) >= abs(obs))) / (1 + n_valid))
        else:
            pval = float("nan")
        out.append(PermutationResult(
            topic=t,
            topic_name=names[t] if t < len(names) else f"topic_{t}",
            observed=obs,
            null=null,
            pvalue=pval,
        ))
    return out


def _hungarian(cost):
    """Optimal min-cost assignment (Hungarian / Kuhn-Munkres). Returns a list of
    ``(row, col)`` pairs. Rectangular costs are padded to square."""
    cost = np.asarray(cost, dtype=np.float64)
    n, m = cost.shape
    size = max(n, m)
    big = (cost.max() * size + 1.0) if cost.size else 1.0
    c = np.full((size, size), big)
    c[:n, :m] = cost
    inf = float("inf")
    u = [0.0] * (size + 1)
    v = [0.0] * (size + 1)
    p = [0] * (size + 1)
    way = [0] * (size + 1)
    for i in range(1, size + 1):
        p[0] = i
        j0 = 0
        minv = [inf] * (size + 1)
        used = [False] * (size + 1)
        while True:
            used[j0] = True
            i0 = p[j0]
            delta = inf
            j1 = -1
            for j in range(1, size + 1):
                if not used[j]:
                    cur = c[i0 - 1][j - 1] - u[i0] - v[j]
                    if cur < minv[j]:
                        minv[j] = cur
                        way[j] = j0
                    if minv[j] < delta:
                        delta = minv[j]
                        j1 = j
            for j in range(size + 1):
                if used[j]:
                    u[p[j]] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while True:
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1
            if j0 == 0:
                break
    out = []
    for j in range(1, size + 1):
        if p[j] != 0 and p[j] - 1 < n and j - 1 < m:
            out.append((p[j] - 1, j - 1))
    return sorted(out)


def _normal_ppf(q: float) -> float:
    """Inverse standard-normal CDF (Acklam's rational approximation)."""
    if not 0.0 < q < 1.0:
        raise ValueError("q must be in (0, 1)")
    a = [-3.969683028665376e01, 2.209460984245205e02, -2.759285104469687e02,
         1.383577518672690e02, -3.066479806614716e01, 2.506628277459239e00]
    b = [-5.447609879822406e01, 1.615858368580409e02, -1.556989798598866e02,
         6.680131188771972e01, -1.328068155288572e01]
    c = [-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e00,
         -2.549732539343734e00, 4.374664141464968e00, 2.938163982698783e00]
    d = [7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e00,
         3.754408661907416e00]
    plow, phigh = 0.02425, 1 - 0.02425
    if q < plow:
        r = (-2 * np.log(q)) ** 0.5
        return (((((c[0]*r+c[1])*r+c[2])*r+c[3])*r+c[4])*r+c[5]) / (
            (((d[0]*r+d[1])*r+d[2])*r+d[3])*r+1)
    if q > phigh:
        r = (-2 * np.log(1 - q)) ** 0.5
        return -(((((c[0]*r+c[1])*r+c[2])*r+c[3])*r+c[4])*r+c[5]) / (
            (((d[0]*r+d[1])*r+d[2])*r+d[3])*r+1)
    r = q - 0.5
    s = r * r
    return (((((a[0]*s+a[1])*s+a[2])*s+a[3])*s+a[4])*s+a[5])*r / (
        ((((b[0]*s+b[1])*s+b[2])*s+b[3])*s+b[4])*s+1)


def _theta_and_names(model_or_theta, topic_names=None):
    """Accept either a fitted model (with ``doc_topic``/``topic_names``) or a raw
    theta array, returning ``(theta, names)``."""
    if hasattr(model_or_theta, "doc_topic"):
        theta = np.asarray(model_or_theta.doc_topic, dtype=np.float64)
        if topic_names is None:
            topic_names = list(getattr(model_or_theta, "topic_names", []))
    else:
        theta = np.asarray(model_or_theta, dtype=np.float64)
    if theta.ndim != 2:
        raise ValueError("doc_topic must be 2-D (num_docs, num_topics)")
    k = theta.shape[1]
    if not topic_names:
        topic_names = [f"topic_{t}" for t in range(k)]
    if len(topic_names) != k:
        raise ValueError(f"topic_names has {len(topic_names)} entries but theta has {k} topics")
    return theta, list(topic_names)


def top_topics(model_or_theta, *, n=2, topic_names=None):
    """The ``n`` most prevalent topics in each document (≈ ``keyATM::top_topics``).

    Returns a list (one per document) of ``(topic_name, proportion)`` pairs,
    sorted by descending document-topic proportion. Pass a fitted
    :class:`~tbci.KeyATM` (topic names are taken from it) or a raw ``theta``
    array.
    """
    theta, names = _theta_and_names(model_or_theta, topic_names)
    if n < 1:
        raise ValueError("n must be >= 1")
    n = min(n, theta.shape[1])
    out = []
    for row in theta:
        idx = np.argsort(row)[::-1][:n]
        out.append([(names[t], float(row[t])) for t in idx])
    return out


def by_strata(model_or_theta, strata, *, ci=0.95, topic_names=None, corpus=None, nsims=None, seed=0):
    """Mean topic prevalence within each level of a document covariate
    (≈ ``keyATM::by_strata_DocTopic``).

    Splits documents by their value in ``strata`` (one label per document) and,
    for each level, reports the mean of each topic's proportion with a
    normal-approximation confidence interval on that mean. This is keyATM's
    descriptive answer to "how does topic prevalence differ across groups".

    With ``nsims`` (and a fitted **model** as the first argument), the interval is
    widened by the **method of composition**: the model's θ posterior is drawn for
    you (logistic-normal for STM/CTM, Dirichlet for the Gibbs models — pass
    ``corpus=`` so document lengths are available) and the per-stratum means are
    pooled by Rubin's rules, so the topic-estimation uncertainty is propagated, not
    just the across-document spread. For a regression with the same propagation use
    :func:`tbci.stm.estimate_effect`.

    Returns a list of :class:`StrataPrevalence`, one per unique stratum (sorted).
    ``[s.as_dict() for s in result]`` builds a table.
    """

    z = _normal_ppf(0.5 + ci / 2.0)
    strata = np.asarray(strata)

    if nsims:

        if not hasattr(model_or_theta, "doc_topic"):
            raise ValueError("by_strata(..., nsims=) needs a fitted model to draw theta")
        names = list(getattr(model_or_theta, "topic_names", [])) or None
        draws = composition_theta(model_or_theta, corpus, nsims=nsims, seed=seed)
        m, d, k = draws.shape
        names = names or [f"topic_{t}" for t in range(k)]
        if strata.shape[0] != d:
            raise ValueError("strata must have one label per document")
        out = []
        for level in sorted(np.unique(strata), key=lambda v: str(v)):
            mask = strata == level
            n = int(mask.sum())
            sub = draws[:, mask, :]                       # (M, n, K)
            per_draw = sub.mean(axis=1)                   # (M, K)
            estimate = per_draw.mean(axis=0)
            between = per_draw.var(axis=0, ddof=1) if m > 1 else np.zeros(k)
            within = sub.var(axis=1, ddof=1).mean(axis=0) / n if n > 1 else np.zeros(k)
            se = np.sqrt(np.clip(within + (1.0 + 1.0 / m) * between, 0.0, None))
            out.append(
                StrataPrevalence(
                    stratum=level.item() if hasattr(level, "item") else level,
                    n=n,
                    topic_names=names,
                    mean=estimate,
                    ci_low=np.clip(estimate - z * se, 0.0, 1.0),
                    ci_high=np.clip(estimate + z * se, 0.0, 1.0),
                )
            )
        return out

    theta, names = _theta_and_names(model_or_theta, topic_names)
    if strata.shape[0] != theta.shape[0]:
        raise ValueError("strata must have one label per document")

    out = []
    for level in sorted(np.unique(strata), key=lambda v: str(v)):
        rows = theta[strata == level]
        n = rows.shape[0]
        mean = rows.mean(axis=0)
        # Standard error of the mean per topic (0 when a single document).
        se = rows.std(axis=0, ddof=1) / np.sqrt(n) if n > 1 else np.zeros_like(mean)
        out.append(
            StrataPrevalence(
                stratum=level.item() if hasattr(level, "item") else level,
                n=int(n),
                topic_names=names,
                mean=mean,
                ci_low=np.clip(mean - z * se, 0.0, 1.0),
                ci_high=np.clip(mean + z * se, 0.0, 1.0),
            )
        )
    return out


def _ln_theta_draws(lam, cov, nsims, seed, uncertainty):
    """Draw theta from a logistic-normal posterior with a softmax over K columns."""
    lam = np.asarray(lam, dtype=np.float64)
    d, km1 = lam.shape
    eye = np.eye(km1)
    if uncertainty == "none":
        full = np.concatenate([lam, np.zeros((d, 1))], axis=1)
        full -= full.max(axis=1, keepdims=True)
        e = np.exp(full)
        theta = e / e.sum(axis=1, keepdims=True)
        return np.broadcast_to(theta, (nsims, d, theta.shape[1])).copy()
    cov = np.asarray(cov, dtype=np.float64)
    rng = np.random.default_rng(seed)
    if uncertainty == "global":
        shared = 0.5 * (cov.mean(axis=0) + cov.mean(axis=0).T) + 1e-10 * eye
        try:
            l_shared = np.linalg.cholesky(shared)
        except np.linalg.LinAlgError:
            w, v = np.linalg.eigh(shared)
            l_shared = v @ np.diag(np.sqrt(np.clip(w, 1e-12, None)))
        z = rng.standard_normal((d, nsims, km1))
        eta = lam[:, None, :] + z @ l_shared.T
    else:
        csym = 0.5 * (cov + cov.transpose(0, 2, 1)) + 1e-10 * eye
        try:
            chol = np.linalg.cholesky(csym)
        except np.linalg.LinAlgError:
            chol = np.empty_like(csym)
            for di in range(d):
                try:
                    chol[di] = np.linalg.cholesky(csym[di])
                except np.linalg.LinAlgError:
                    w, v = np.linalg.eigh(csym[di])
                    chol[di] = v @ np.diag(np.sqrt(np.clip(w, 1e-12, None)))
        z = rng.standard_normal((d, nsims, km1))
        eta = lam[:, None, :] + z @ chol.transpose(0, 2, 1)
    full = np.concatenate([eta, np.zeros((d, nsims, 1))], axis=2)
    full -= full.max(axis=2, keepdims=True)
    e = np.exp(full)
    theta = e / e.sum(axis=2, keepdims=True)
    return theta.transpose(1, 0, 2).copy()


def _gauss_draws(lam, cov, nsims, seed, uncertainty):
    """Draw Gaussian eta samples (S, D, M) from a local/global/none posterior."""
    lam = np.asarray(lam, dtype=np.float64)
    d, m = lam.shape
    if uncertainty == "none":
        return np.broadcast_to(lam, (nsims, d, m)).copy()
    eye = np.eye(m)
    cov = np.asarray(cov, dtype=np.float64)
    rng = np.random.default_rng(seed)
    if uncertainty == "global":
        shared = 0.5 * (cov.mean(axis=0) + cov.mean(axis=0).T) + 1e-10 * eye
        try:
            l_shared = np.linalg.cholesky(shared)
        except np.linalg.LinAlgError:
            w, v = np.linalg.eigh(shared)
            l_shared = v @ np.diag(np.sqrt(np.clip(w, 1e-12, None)))
        z = rng.standard_normal((d, nsims, m))
        eta = lam[:, None, :] + z @ l_shared.T
    else:
        csym = 0.5 * (cov + cov.transpose(0, 2, 1)) + 1e-10 * eye
        try:
            chol = np.linalg.cholesky(csym)
        except np.linalg.LinAlgError:
            chol = np.empty_like(csym)
            for di in range(d):
                try:
                    chol[di] = np.linalg.cholesky(csym[di])
                except np.linalg.LinAlgError:
                    w, v = np.linalg.eigh(csym[di])
                    chol[di] = v @ np.diag(np.sqrt(np.clip(w, 1e-12, None)))
        z = rng.standard_normal((d, nsims, m))
        eta = lam[:, None, :] + z @ chol.transpose(0, 2, 1)
    return eta.transpose(1, 0, 2).copy()


def _eta_mean_cov(model):
    lam = np.asarray(model.eta_mean, dtype=np.float64)
    try:
        cov = np.asarray(model.eta_cov, dtype=np.float64)
    except RuntimeError as exc:
        raise ValueError(
            f"{type(model).__name__} was fit with keep_eta_cov=False; refit with "
            "keep_eta_cov=True to draw posterior samples"
        ) from exc
    return lam, cov


def posterior_theta_samples(model, nsims=25, seed=0, *, uncertainty="local"):
    """Draw `nsims` samples of the document-topic matrix from a logistic-normal posterior."""
    if uncertainty not in ("local", "global", "none"):
        raise ValueError(
            f"uncertainty must be 'local', 'global', or 'none' (got {uncertainty!r})"
        )
    fam = model_family(model)
    if fam != "logistic_normal":
        if fam == "dirichlet":
            raise ValueError(
                f"{type(model).__name__} has a Dirichlet (not logistic-normal) "
                "posterior; use tbci.composition_theta(model, corpus) to draw "
                "theta for method-of-composition, not posterior_theta_samples."
            )
        raise ValueError(
            f"{type(model).__name__} has no posterior over topic proportions, so "
            "theta cannot be sampled. Use standard_errors(model, corpus, "
            "of='effect', method='bootstrap') for uncertainty on this model."
        )
    lam, cov = _eta_mean_cov(model)
    theta = np.asarray(model.doc_topic, dtype=np.float64)
    if theta.ndim != 2:
        raise ValueError("model.doc_topic must be a 2-D array")
    k = theta.shape[1]
    cls_name = type(model).__name__
    if cls_name == "STS":
        if k < 2:
            raise ValueError(
                f"{cls_name} needs at least 2 topics for sentiment draws; "
                f"doc_topic has {k} columns"
            )
        if lam.shape[1] != 2 * k - 1:
            raise ValueError(
                f"{cls_name} eta_mean has {lam.shape[1]} columns but doc_topic has "
                f"{k} columns; expected eta_mean with 2 * doc_topic columns - 1"
            )
        lam = lam[:, : k - 1]
        cov = cov[:, : k - 1, : k - 1]
        return _ln_theta_draws(lam, cov, nsims, seed, uncertainty)
    if lam.shape[1] == k - 1:
        return _ln_theta_draws(lam, cov, nsims, seed, uncertainty)
    if lam.shape[1] == k:
        raise ValueError(
            f"{cls_name} eta_mean has {lam.shape[1]} columns equal to doc_topic "
            f"columns {k}; only STS supports that shape"
        )
    raise ValueError(
        f"{cls_name} eta_mean has {lam.shape[1]} columns, doc_topic has {k} "
        "columns; expected eta_mean columns equal to doc_topic columns - 1"
    )


def _require_sts(model, fn):
    if type(model).__name__ != "STS":
        raise ValueError(
            f"{fn} only accepts STS instances; got {type(model).__name__}"
        )


def sts_theta_samples(model, nsims=25, seed=0, *, uncertainty="local"):
    """Theta draws for an STS model, equal to posterior_theta_samples on STS."""
    _require_sts(model, "sts_theta_samples")
    return posterior_theta_samples(model, nsims=nsims, seed=seed, uncertainty=uncertainty)


def sts_sentiment_samples(model, nsims=25, seed=0, *, uncertainty="local"):
    """Sentiment latent draws for an STS model, shape (S, D, K), no softmax."""
    _require_sts(model, "sts_sentiment_samples")
    if uncertainty not in ("local", "global", "none"):
        raise ValueError(
            f"uncertainty must be 'local', 'global', or 'none' (got {uncertainty!r})"
        )
    lam, cov = _eta_mean_cov(model)
    theta = np.asarray(model.doc_topic, dtype=np.float64)
    k = theta.shape[1]
    if lam.shape[1] != 2 * k - 1:
        raise ValueError(
            f"STS eta_mean has {lam.shape[1]} columns; expected 2 * doc_topic columns - 1"
        )
    lam_s = lam[:, k - 1:]
    cov_s = cov[:, k - 1:, k - 1:]
    return _gauss_draws(lam_s, cov_s, nsims, seed, uncertainty)


def sts_joint_samples(model, nsims=25, seed=0, *, uncertainty="local"):
    """Joint (theta_samples, sentiment_samples) from one STS posterior draw."""
    _require_sts(model, "sts_joint_samples")
    if uncertainty not in ("local", "global", "none"):
        raise ValueError(
            f"uncertainty must be 'local', 'global', or 'none' (got {uncertainty!r})"
        )
    lam, cov = _eta_mean_cov(model)
    theta = np.asarray(model.doc_topic, dtype=np.float64)
    k = theta.shape[1]
    if k < 2:
        raise ValueError(
            f"STS needs at least 2 topics for joint draws; doc_topic has {k} columns"
        )
    if lam.shape[1] != 2 * k - 1:
        raise ValueError(
            f"STS eta_mean has {lam.shape[1]} columns; expected 2 * doc_topic columns - 1"
        )
    full = _gauss_draws(lam, cov, nsims, seed, uncertainty)
    lam_t = full[:, :, : k - 1]
    d = lam_t.shape[1]
    full_t = np.concatenate([lam_t, np.zeros((nsims, d, 1))], axis=2)
    full_t -= full_t.max(axis=2, keepdims=True)
    e = np.exp(full_t)
    theta_s = e / e.sum(axis=2, keepdims=True)
    sentiment_s = full[:, :, k - 1:].copy()
    return theta_s, sentiment_s


ame = average_marginal_effects
