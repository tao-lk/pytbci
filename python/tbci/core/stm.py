"""STM, the structural topic model."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .._tbci import STM as _STM
from ..shared.design import (
    _bs_knots, _bspline_derivs, _bspline_order_bases, _shove_boundary_knots,
    align_corpus, bs, interaction, s, spline,
)
from ..shared.effects import (
    _normal_ppf,
    EffectList, TopicEffect, average_marginal_effects, ame,
    composition_theta, dirichlet_theta_samples, estimate_effect, model_family,
    posterior_theta_samples, predicted_prevalence, PredictedPrevalence,
    prevalence_ci, standard_errors,
)
from ..shared.inspect import topic_correlation

__all__ = ["STM", "TopicCorrelationCI", "transform", "beta_from_reference",
           "topic_correlation_ci"]


def transform(model, docs, *, prevalence=None, data=None, formula=None, X=None):
    """Infer topic proportions for new documents, optionally using prevalence covariates.

    When prevalence information is supplied the per-document prior mean is set
    to ``mu_d = X_d @ gamma`` (where ``gamma = model.prevalence_effects``),
    which mirrors R ``stm``'s ``fitNewDocuments`` behavior. Without covariates
    the covariate-free baseline prior learned at fit time is used, giving the
    same result as ``model.transform(docs)`` directly.

    The topic-word matrix used is always the marginal ``model.topic_word``; a
    content model's per-group beta is not applied here. Documents should first
    be aligned to the fitted vocabulary with :func:`align_corpus` if the new
    corpus may contain out-of-vocabulary tokens.

    Parameters
    ----------
    model : fitted STM
        A fitted ``tbci.STM`` with ``prevalence_effects`` available when
        covariates are supplied.
    docs : list[list[str]] or Corpus
        Token lists (or a Corpus) for the new documents.
    prevalence : array-like (num_docs, F), optional
        Raw covariate matrix for the new documents, without the intercept
        column. An intercept is prepended to match how ``gamma`` was learned.
        Supply either ``prevalence`` or ``X``; they are equivalent.
    data : pandas.DataFrame, optional
        Document-level DataFrame for the new documents. Required when
        ``formula`` is given.
    formula : str, optional
        R-style formula string (e.g. ``"~ party + author"``). When supplied with
        ``data``, the design matrix is built from the formula using the same
        column encoding as at fit time (categorical coding, intercept stripping);
        an intercept is then prepended so the column order matches ``gamma``.
        Formulas with a ``spline()`` term are rejected here, because their knots
        would be recomputed on the new documents rather than reused from fit;
        build the design with ``design_matrix_predict`` and the fit-time knot
        context (as :func:`predicted_prevalence` does) and pass it as ``X=``.
    X : array-like (num_docs, p), optional
        Pre-built design matrix without the intercept column. Alternative to
        ``prevalence``; they are equivalent.

    Returns
    -------
    numpy.ndarray
        Topic proportions, shape ``(num_docs, num_topics)``.
    """
    # Accept prevalence= or X= as aliases for the raw matrix path.
    raw_x = prevalence if prevalence is not None else X

    if formula is not None or raw_x is not None:
        # Retrieve gamma from the model (raises RuntimeError if not fitted with
        # prevalence covariates).
        gamma = np.asarray(model.prevalence_effects, dtype=np.float64)  # (F, K-1)

        if formula is not None:
            if data is None:
                raise ValueError("formula= requires data= (a pandas DataFrame).")
            if "spline(" in formula:
                # A spline term's knots are placed from the training data at fit
                # time. Rebuilding the design from a bare formula here would
                # recompute knots on the new data, giving a silently miscalibrated
                # prior. Until the model retains its fit-time knot context, route
                # spline prevalence designs through the pre-built X path: build
                # X_new with design_matrix_predict and the training knot context
                # (as predicted_prevalence does), then pass it as X=.
                raise ValueError(
                    "formula= with a spline() term is not supported in transform "
                    "(its knots would be recomputed on the new documents rather "
                    "than reused from fit). Build the design matrix with "
                    "design_matrix_predict using the fit-time knot context and "
                    "pass it as X=."
                )
            from ..shared.formulas import design_matrix
            X_raw, _ = design_matrix(formula, data)
            X_raw = np.asarray(X_raw, dtype=np.float64)
        else:
            X_raw = np.asarray(raw_x, dtype=np.float64)
            if X_raw.ndim == 1:
                X_raw = X_raw[:, None]

        n = X_raw.shape[0]
        # Prepend intercept column to match how gamma was learned.
        X_full = np.hstack([np.ones((n, 1)), X_raw])  # (n, F)

        if X_full.shape[1] != gamma.shape[0]:
            raise ValueError(
                f"Design matrix (with intercept) has {X_full.shape[1]} columns "
                f"but gamma has {gamma.shape[0]} rows. Check that the number of "
                f"covariate columns matches the fitted model."
            )

        eta_prior_mean = X_full @ gamma  # (n, K-1)
        return model.transform(docs, eta_prior_mean=eta_prior_mean)

    # No covariates: fall back to the baseline prior.
    return model.transform(docs)


def beta_from_reference(beta, ref_vocab, target, *, floor=1e-8):
    """Align an externally-fit topic-word matrix to tbci's vocabulary, ready to
    seed :meth:`STM.fit` via ``beta_init=`` for exact replication of another fit.

    tbci's spectral init and R ``stm``'s converge to *different, equally valid*
    topic solutions (R's default anchor recovery is a non-converging iteration that
    depends on floating-point order, so it is not a portably reproducible target;
    see issue #871). To
    reproduce a *specific* R ``stm`` fit's basin, take its topic-word matrix and
    inject it as the initialization:

    .. code-block:: r

        # in R, on the same prepped documents:
        fit  <- stm(documents, vocab, K = 20, prevalence = ~ ..., data = meta)
        beta <- exp(fit$beta$logbeta[[1]])          # K x V, over `vocab`
        write.csv(beta, "beta.csv"); writeLines(vocab, "vocab.txt")

    .. code-block:: python

        beta = np.loadtxt("beta.csv", delimiter=",", skiprows=1)
        ref_vocab = open("vocab.txt").read().split()
        binit = tbci.stm.beta_from_reference(beta, ref_vocab, corpus)
        m = tbci.STM(20).fit(corpus, prevalence=X, beta_init=binit)  # lands in R's basin

    Parameters
    ----------
    beta : array-like, shape (K, V_ref) or (V_ref, K)
        The reference topic-word matrix on the probability scale (rows = topics),
        for example R's ``exp(fit$beta$logbeta[[1]])``. Transposed input is
        detected and fixed from ``ref_vocab``'s length, except when ``K`` equals
        ``V_ref``, where the matrix is taken as ``(K, V_ref)``.
    ref_vocab : sequence[str]
        The reference model's vocabulary, in the column order of ``beta``. Must
        not contain duplicates.
    target : Corpus, fitted model with ``.vocabulary``, or sequence[str]
        Supplies tbci's target vocabulary and its order.
    floor : float, default 1e-8
        Probability floor for target words absent from ``ref_vocab`` (rows are
        renormalized after alignment).

    Returns
    -------
    numpy.ndarray, shape (K, V_target)
        A row-normalized topic-word matrix over tbci's vocabulary, for
        ``STM.fit(beta_init=...)``. Emits a warning if reference/target vocabulary
        overlap is low (the injected init would be mostly floor).
    """
    import warnings as _warnings

    beta = np.asarray(beta, dtype=np.float64)
    ref_vocab = list(ref_vocab)
    if beta.ndim != 2:
        raise ValueError("beta must be 2-D (K x V_ref)")
    if not np.all(np.isfinite(beta)):
        raise ValueError("beta contains NaN or infinite values")
    if np.any(beta < 0):
        raise ValueError(
            "beta has negative entries; it must be on the probability scale. "
            "If it came from R stm's fit$beta$logbeta, pass exp() of it."
        )
    if len(set(ref_vocab)) != len(ref_vocab):
        raise ValueError("ref_vocab contains duplicate words")
    if beta.shape[1] != len(ref_vocab):
        if beta.shape[0] == len(ref_vocab):
            beta = beta.T  # given as (V_ref, K); topics must be rows
        else:
            raise ValueError(
                f"beta has shape {beta.shape} but ref_vocab has {len(ref_vocab)} "
                "words; one axis must match ref_vocab."
            )
    k = beta.shape[0]
    if np.any(beta.sum(axis=1) <= 0):
        raise ValueError("beta has an all-zero topic row")

    if hasattr(target, "vocabulary"):
        target_vocab = list(target.vocabulary)
    else:
        target_vocab = list(target)
    ref_index = {w: i for i, w in enumerate(ref_vocab)}

    out = np.full((k, len(target_vocab)), floor, dtype=np.float64)
    hit = 0
    for j, w in enumerate(target_vocab):
        i = ref_index.get(w)
        if i is not None:
            col = beta[:, i]
            out[:, j] = np.where(col > 0, col, floor)
            hit += 1
    coverage = hit / max(len(target_vocab), 1)
    if coverage < 0.5:
        _warnings.warn(
            f"beta_from_reference: only {coverage:.0%} of tbci's vocabulary is "
            "present in ref_vocab; the injected init is mostly floor. Check that "
            "both were built from the same prepped documents.",
            stacklevel=2,
        )
    out /= out.sum(axis=1, keepdims=True)
    return np.ascontiguousarray(out)


def _theta_correlation(theta):
    """Across-document correlation of a doc-topic matrix ``theta`` (D, K) -> (K, K),
    matching the core ``topic_correlation`` (biased covariance, unit diagonal, zero
    where a topic has no variance)."""
    cov = np.cov(np.asarray(theta, dtype=np.float64), rowvar=False, bias=True)
    cov = np.atleast_2d(cov)
    d = np.sqrt(np.clip(np.diag(cov), 0.0, None))
    den = np.outer(d, d)
    with np.errstate(invalid="ignore", divide="ignore"):
        cor = np.where(den > 0.0, cov / den, 0.0)
    np.fill_diagonal(cor, 1.0)
    return cor


def topic_correlation_ci(model, *, nsims=200, ci=0.9, seed=0):
    """Credible interval on an STM/CTM topic-correlation matrix.

    ``model.topic_correlation`` is the across-document correlation of the
    *posterior-mean* doc-topic matrix. This propagates the model's logistic-normal
    posterior into that statistic: it draws ``nsims`` doc-topic matrices from the
    per-document posterior ``η_d ~ N(λ_d, ν_d)`` (via
    :func:`posterior_theta_samples`), recomputes the correlation on each draw, and
    reports the per-cell posterior mean, SD, and percentile interval. A cell whose
    interval straddles zero is not a reliably signed topic relationship.

    The returned ``estimate`` is the posterior *mean* of the across-draw
    correlations, so the interval is centered on it. This is deliberately distinct
    from ``model.topic_correlation``: the latter correlates the posterior means and
    so ignores within-document posterior variance, which makes it more extreme than
    the uncertainty-aware draw-based estimate here (adding per-document posterior
    noise attenuates an across-document correlation). Use ``estimate`` with its
    interval when you need well-calibrated uncertainty; ``model.topic_correlation`` remains
    the conventional point summary.

    Reuses the same posterior draws as method-of-composition effect estimation, so
    it adds no new model state. Only logistic-normal models (STM/CTM/STS, which
    carry ``eta_mean``/``eta_cov``) are supported.

    Parameters
    ----------
    model : STM or CTM
        A fitted logistic-normal topic model.
    nsims : int
        Number of posterior draws.
    ci : float
        Central interval mass (default 0.9 for a 90% interval).
    seed : int
        Seed for the posterior draws.

    Returns
    -------
    TopicCorrelationCI
        ``(estimate, se, ci_low, ci_high)``, each ``(num_topics, num_topics)``.
    """
    cls = type(model)
    if not (hasattr(cls, "eta_mean") and hasattr(cls, "eta_cov")):
        raise TypeError(
            "topic_correlation_ci requires a logistic-normal model (STM/CTM/STS) "
            "with eta_mean/eta_cov; this model exposes neither"
        )
    draws = posterior_theta_samples(model, nsims=nsims, seed=seed)  # (nsims, D, K)
    cors = np.stack([_theta_correlation(draws[s]) for s in range(draws.shape[0])])
    estimate = cors.mean(axis=0)
    np.fill_diagonal(estimate, 1.0)
    lo_q, hi_q = (1.0 - ci) / 2.0, 1.0 - (1.0 - ci) / 2.0
    ci_low = np.quantile(cors, lo_q, axis=0)
    ci_high = np.quantile(cors, hi_q, axis=0)
    se = cors.std(axis=0, ddof=1) if cors.shape[0] > 1 else np.zeros_like(estimate)
    return TopicCorrelationCI(estimate, se, ci_low, ci_high)


@dataclass
class TopicCorrelationCI:
    """A topic-correlation matrix with a credible interval per cell.

    ``estimate``/``se``/``ci_low``/``ci_high`` are each ``(num_topics,
    num_topics)`` arrays: the point estimate (the model's ``topic_correlation``),
    the posterior standard deviation, and the lower/upper credible bounds.
    """

    estimate: np.ndarray
    se: np.ndarray
    ci_low: np.ndarray
    ci_high: np.ndarray


class STM(_STM):
    """Structural Topic Model — a correlated topic model whose per-document topic
    prior mean is a regression on document covariates (prevalence).

    This wraps the compiled core to add an R-``stm``-style **formula** interface at
    fit time. Fit one of two ways:

    - **Raw design** — ``STM(K).fit(corpus, prevalence=X)`` with a covariate matrix
      you built yourself (via :func:`tbci.design.one_hot`, :func:`bs`, :func:`s`,
      :func:`spline`, ...). This is the compiled-core path.
    - **Formula** — ``STM(K).fit(corpus, formula="~ rating + s(day)", data=meta)``
      with an R-style formula and a per-document DataFrame. The prevalence design is
      built for you via :func:`tbci.design.design_matrix`, and a continuous
      covariate wrapped in ``s(...)`` gets R ``stm``'s smooth B-spline basis
      (:func:`s`), so ``tbci.STM`` is a fair full-strength comparator to R ``stm``.
      This mirrors R's ``stm(documents, vocab, prevalence = ~ rating + s(day),
      data = meta)``. Pass the **identical** ``formula`` and ``data`` to
      :func:`estimate_effect` / :func:`predicted_prevalence`; they rebuild the same
      design (the spline knots are a deterministic function of ``data``, so the same
      frame reproduces the fitted basis exactly). A different formula or frame there
      answers a different question than the model, so keep them in step.

    **Continuous prevalence covariates enter linearly unless you wrap them.** A bare
    ``~ depth`` term is a *weaker* model than R ``stm``'s default, which smooths
    continuous terms. Use ``s(depth)`` (R ``stm``'s ``s()``, B-spline, df=min(10,
    n_unique-1)) for parity, or ``spline(depth, df=k)`` for tbci's restricted
    natural cubic spline.

    All other constructor and fit arguments are exactly the compiled core's; see
    :meth:`fit`.
    """

    def fit(
        self,
        corpus,
        prevalence=None,
        *,
        formula=None,
        data=None,
        prevalence_names=None,
        content=None,
        content_names=None,
        content_time=None,
        content_smooth=1.0,
        content_prior_var=0.5,
        content_prior="l2",
        iters=500,
        convergence_tol=1e-5,
        gamma_prior="pooled",
        gamma_enet=1.0,
        beta_init=None,
        em_tol=None,
        covariates=None,
        keep_eta_cov=True,
        num_threads=None,
        spectral_projection_threshold=10000,
        spectral_anchor_min_doc_frac=0.003,
        restarts=1,
        progress=None,
    ):
        """Fit the model. Same arguments as the compiled core (``prevalence``,
        ``content``, ``iters``, ``gamma_prior``, ... — see the type stub or
        ``help``) plus an R-``stm``-style formula path:

        corpus : Corpus or list[list[str]]
            The documents. (The compiled core names this argument ``data``; here it
            is ``corpus`` so ``data=`` can carry the metadata frame, matching R
            ``stm`` and :func:`estimate_effect`. Pass it positionally as usual.)
        formula : str, optional
            R-style prevalence formula, e.g. ``"~ rating + s(day)"``. Built into the
            prevalence design via :func:`tbci.design.design_matrix` (needs the
            optional ``tbci[formula]`` extra). Continuous covariates wrapped in
            ``s(...)`` get R ``stm``'s smooth B-spline; bare terms stay linear.
            Mutually exclusive with ``prevalence=`` / ``covariates=``.
        data : pandas.DataFrame, optional
            One row per document, holding the columns ``formula`` references.
            Required when ``formula`` is given, ignored otherwise.
        spectral_anchor_min_doc_frac : float, default 0.003
            Floor on spectral anchor words: a word can anchor a topic only if it
            appears in at least this fraction of documents (issue #874). Without it,
            large thin-document corpora anchor on near-singleton words and the
            spectral init lands in a poor optimum. The default leaves the anchors
            unchanged on the gadarian and Poliblog parity corpora; ``0.0``
            reproduces R ``stm``'s unfloored anchors exactly.
        restarts : int, default 1
            Number of independently-seeded EM restarts. With ``restarts=1`` (the
            default) a single fit runs from the configured init. With ``restarts=N``
            the model is fit ``N`` times (restart 0 from the configured init,
            spectral by default, and the rest from fresh random seeds) and the fit
            with the best variational bound is returned. On some corpora a single
            init can land in a catastrophic local optimum; those optima carry the
            worst bound, so keeping the best of ``N`` avoids them (#871). ``restarts>1`` returns the best model, so
            capture the return value (``model = STM(K).fit(corpus, restarts=8)``);
            it is incompatible with a fixed ``beta_init``.
        """
        if formula is not None:
            if prevalence is not None or covariates is not None:
                raise ValueError(
                    "pass either formula= or prevalence=/covariates=, not both."
                )
            if data is None:
                raise ValueError(
                    "formula= requires data= (a per-document DataFrame with the "
                    "columns the formula references)."
                )
            from ..shared.formulas import design_matrix

            # No knot capture needed at fit: fit does not predict, and the knots
            # are a deterministic function of `data`, so estimate_effect /
            # predicted_prevalence reproduce this exact basis from the same frame.
            prevalence, names = design_matrix(formula, data)
            if prevalence_names is None:
                prevalence_names = names

        fit_kwargs = dict(
            prevalence_names=prevalence_names,
            content=content,
            content_names=content_names,
            content_time=content_time,
            content_smooth=content_smooth,
            content_prior_var=content_prior_var,
            content_prior=content_prior,
            iters=iters,
            convergence_tol=convergence_tol,
            gamma_prior=gamma_prior,
            gamma_enet=gamma_enet,
            beta_init=beta_init,
            em_tol=em_tol,
            covariates=covariates,
            keep_eta_cov=keep_eta_cov,
            num_threads=num_threads,
            spectral_projection_threshold=spectral_projection_threshold,
            spectral_anchor_min_doc_frac=spectral_anchor_min_doc_frac,
        )

        if isinstance(restarts, bool) or not isinstance(restarts, (int, np.integer)):
            raise TypeError(f"restarts must be an int >= 1, got {restarts!r}")
        if restarts < 1:
            raise ValueError(f"restarts must be >= 1, got {restarts}")
        if restarts > 1:
            # Multi-start EM (#871): on some corpora any single init (spectral or
            # random) can fall into a catastrophic basin, and those basins carry
            # the worst variational bound, so we keep the best-bound restart.
            # Restart 0 uses the configured init; the rest use fresh random seeds.
            # Returns the best-bound model, so callers must use the return value.
            if beta_init is not None:
                raise ValueError(
                    "restarts>1 is for the default spectral/random init path; a "
                    "fixed beta_init leaves every restart identical. Drop beta_init "
                    "or use restarts=1."
                )
            # ``settings`` holds the constructor arguments (the core fixes seed and
            # init at construction), so each restart is a fresh, reseeded model.
            base = dict(self.settings)
            best, best_bound = None, float("-inf")
            for i in range(restarts):
                args = dict(base)
                args["seed"] = base["seed"] + i
                if i > 0:
                    args["init"] = "random"
                cand = type(self)(**args)
                _STM.fit(cand, corpus, prevalence, progress=progress, **fit_kwargs)
                b = float(cand.bound)
                if b > best_bound:
                    best_bound, best = b, cand
            return best

        return _STM.fit(self, corpus, prevalence, progress=progress, **fit_kwargs)