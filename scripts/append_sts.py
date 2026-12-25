NEW_SAMPLERS = r'''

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
        if lam.shape[1] != k - 1:
            raise ValueError(
                f"{cls_name} eta_mean has {lam.shape[1]} columns but doc_topic has "
                f"{k} columns; expected eta_mean with doc_topic columns - 1"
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
'''

p = r"F:\pytbci\python\tbci\shared\effects.py"
with open(p, "a", encoding="utf-8", newline="\n") as f:
    f.write(NEW_SAMPLERS)
print("appended samplers")