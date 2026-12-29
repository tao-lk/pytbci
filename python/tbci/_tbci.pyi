from __future__ import annotations


from typing import Any, Callable, Iterable, Mapping, Optional, Sequence, Union, overload


import numpy


import numpy.typing


DEFAULT_TOKEN_REGEX: str


__version__: str


def tokenize(
    text: str,
    *,
    lowercase: bool = True,
    stopwords: Iterable[str] | None = None,
    token_regex: str | None = None,
    min_length: int = 1,
) -> list[str]:
    """Tokenize a string with the corpus loader's regex; lowercase, drop short
    tokens and stopwords. `stopwords` is any iterable of strings (list, set, or
    `tbci.ENGLISH_STOPWORDS`). Convenience for building list[list[str]] input."""
    ...


def tokenize_many(
    texts: Sequence[str],
    *,
    lowercase: bool = True,
    stopwords: Iterable[str] | None = None,
    token_regex: str | None = None,
    min_length: int = 1,
    progress: Callable[[int, int, dict], object] | None = None,
) -> list[list[str]]:
    """Tokenize many strings in parallel, byte-identical to calling `tokenize` on
    each. Compiles the regex and builds the stopword set once (not per document)
    and runs multi-core with the GIL released, so it is far faster than a Python
    loop over `tokenize` on large corpora; this is the fast path `from_dataframe`
    uses when no custom tokenizer is given. `progress`, if given, is called as
    `progress(done, total, {})` between chunks."""
    ...


def inspect_frex_scores(
    beta: list[list[float]],
    word_counts: list[int],
    w: float = 0.5,
) -> list[list[float]]:
    """stm-faithful FREX score matrix (K x V) from tbci-core's `inspect` (internal).

    `word_counts` (length V) enables stm's James-Stein exclusivity shrinkage when
    non-empty; pass [] to skip it. Backs the cross-language FREX parity check
    against the pure-Python tbci.inspect.frex.
    """
    ...


def inspect_lift_scores(
    beta: list[list[float]],
    word_counts: list[int],
) -> list[list[float]]:
    """stm-faithful lift matrix (K x V): log(beta) - log(empirical word freq) (internal)."""
    ...


def inspect_score_scores(beta: list[list[float]]) -> list[list[float]]:
    """stm-faithful score matrix (K x V): beta * (log beta - mean_k log beta) (internal)."""
    ...


def inspect_exclusivity(
    beta: list[list[float]],
    m: int,
    frexw: float = 0.7,
) -> list[float]:
    """stm-faithful per-topic exclusivity (FREX summary over top-m words) (internal)."""
    ...


def inspect_semantic_coherence(
    beta: list[list[float]],
    docs: list[list[int]],
    m: int,
) -> list[float]:
    """stm-faithful per-topic semantic coherence (semCoh1beta) over top-m words (internal)."""
    ...


def inspect_residual_dispersion(
    beta: list[list[float]],
    theta: list[list[float]],
    docs: list[list[int]],
    tol: float = 0.01,
) -> tuple[float, float, float, float, float]:
    """stm-faithful multinomial residual dispersion (checkResiduals / Taddy 2012).

    Returns ``(dispersion, df, num_params, statistic, nhat)`` (internal).
    """
    ...


def window_cooccurrence(
    docs: list[list[int]],
    num_relevant: int,
    pairs: list[tuple[int, int]],
    window: int,
) -> tuple[list[float], list[float], float]:
    """Window/document co-occurrence counts for coherence scoring (internal).

    docs holds relevant-word ids per token, 4294967295 marks a non-relevant
    token; pairs are (a, b) with a < b; window=0 requests document-level
    co-occurrence. Returns (occ, co, n_windows). Used by tbci.evaluate.coherence.
    """
    ...


class CorpusBuilder:
    """Incremental corpus builder that interns tokens into one global table."""

    def __init__(self, *, stopwords: list[str] | None = None) -> None: ...
    def add_documents(
        self,
        documents: list[list[str]],
        *,
        doc_names: list[str] | None = None,
        doc_labels: list[str] | None = None,
    ) -> int: ...
    def add_token_file(
        self, path: str, *, progress: object | None = None, chunk_docs: int = 2048
    ) -> int: ...
    def finish(
        self,
        *,
        min_doc_freq: int = 1,
        max_doc_fraction: float = 1.0,
        min_cf: int = 0,
        rm_top: int = 0,
        max_features: int | None = None,
        vocabulary: list[str] | None = None,
    ) -> Corpus: ...
    @property
    def num_documents(self) -> int: ...
    @property
    def num_tokens(self) -> int: ...
    @property
    def vocabulary_size(self) -> int: ...


class Corpus:
    """A preprocessed token corpus for LDA training."""

    @property
    def preprocessing(self) -> dict | None:
        """The vocabulary-filtering parameters Topica applied when this corpus was
        built (min_doc_freq/max_doc_fraction/min_cf/rm_top/max_features, plus a
        ``vocabulary`` flag for a fixed-vocabulary build), or None after load."""
        ...

    @staticmethod
    def from_documents(
        documents: list[list[str]],
        *,
        doc_names: list[str] | None = None,
        doc_labels: list[str] | None = None,
        stopwords: list[str] | None = None,
        min_doc_freq: int = 1,
        max_doc_fraction: float = 1.0,
        min_cf: int = 0,
        rm_top: int = 0,
        max_features: int | None = None,
        vocabulary: list[str] | None = None,
    ) -> Corpus:
        """Build a Corpus from a list of token lists.

        A document left with no tokens by pruning is dropped, so ``num_docs`` can
        be smaller than ``len(documents)``; the surviving original indices are in
        ``kept_indices`` (realign external covariates with ``X[corpus.kept_indices]``).
        ``min_cf`` drops words whose corpus frequency is below the threshold.
        ``rm_top`` removes the top-N most frequent words before any other pruning.
        ``max_features`` then caps the vocabulary to the N most frequent surviving
        terms (scikit-learn's ``CountVectorizer(max_features=)``); None is unbounded.
        ``vocabulary`` pins the vocabulary to a fixed, ordered term list
        (scikit-learn's ``vocabulary=``): out-of-vocabulary tokens are dropped and
        the frequency filters are not applied, so it cannot be combined with them.
        To vectorize held-out documents against an existing corpus, use
        :meth:`transform`.
        """
        ...

    def transform(
        self,
        documents: list[list[str]],
        *,
        doc_names: list[str] | None = None,
        doc_labels: list[str] | None = None,
    ) -> Corpus:
        """Vectorize new documents against this corpus's vocabulary.

        Returns a Corpus sharing this one's vocabulary exactly (same terms, order,
        and ids, at full width), so a model fitted here keeps its ``topic_word``
        columns aligned. Out-of-vocabulary tokens are dropped; documents left with
        no in-vocabulary token are dropped, with the survivors' indices in the
        result's ``kept_indices``. scikit-learn's ``vectorizer.transform`` /
        gensim's ``doc2bow`` on held-out text. Raises if no document survives.
        """
        ...

    @staticmethod
    def from_shards(
        paths: list[str],
        *,
        stopwords: list[str] | None = None,
        min_doc_freq: int = 1,
        max_doc_fraction: float = 1.0,
        min_cf: int = 0,
        rm_top: int = 0,
        max_features: int | None = None,
        vocabulary: list[str] | None = None,
        progress: object | None = None,
        chunk_docs: int = 2048,
    ) -> Corpus:
        """Build a Corpus by streaming pre-tokenized shard files.

        Each line is one document and whitespace separates tokens. A blank line
        denotes an empty document; terminate an empty final document with a
        newline so it forms its own line. Tokens are interned into one global
        string table and stored as integer ids. Results are identical to
        :meth:`from_documents` on the concatenated token lists.
        """
        ...

    @staticmethod
    def from_text_file(
        path: str,
        *,
        format: str = "plain",
        id_field: bool = False,
        id_column: int = 0,
        label_column: int | None = 1,
        text_column: int = 2,
        token_regex: str | None = None,
        stopwords: list[str] | None = None,
        min_doc_freq: int = 1,
        max_doc_fraction: float = 1.0,
    ) -> Corpus:
        """Build a Corpus by reading and tokenizing a text file."""
        ...

    @staticmethod
    def load(path: str) -> Corpus:
        """Load a binary corpus previously saved by .save() or the preprocess CLI."""
        ...

    def save(self, path: str) -> None:
        """Serialize the corpus to a binary file."""
        ...

    @property
    def num_docs(self) -> int:
        """Number of documents in the corpus."""
        ...

    def __len__(self) -> int:
        """Number of documents, the same value as :attr:`num_docs`."""
        ...

    @property
    def num_words(self) -> int:
        """Vocabulary size (number of unique word types)."""
        ...

    @property
    def total_tokens(self) -> int:
        """Total number of tokens across all documents."""
        ...

    @property
    def doc_lengths(self) -> numpy.typing.NDArray[numpy.int64]:
        """Tokens per document in the pruned vocabulary, parallel to a model's
        ``doc_topic`` rows. The N_d that ``dirichlet_theta_samples`` needs. A numpy
        array, so ``.mean()``/``.sum()`` work directly."""
        ...

    @property
    def word_counts(self) -> numpy.typing.NDArray[numpy.int64]:
        """Total occurrences of each vocabulary term across all documents, parallel
        to ``vocabulary``. The empirical P(w) for stm's lift / FREX shrinkage. A
        numpy array, so ``.mean()``/``.sum()`` work directly."""
        ...

    @property
    def vocabulary(self) -> list[str]:
        """Ordered list of vocabulary terms."""
        ...
    def documents(self) -> list[list[str]]:
        """The corpus as token lists (one per document), the inverse of
        from_documents."""
        ...

    @property
    def kept_indices(self) -> list[int]:
        """Original document indices that survived pruning, parallel to the rows
        of this corpus. Use to realign an external covariate array/DataFrame:
        ``X = X[corpus.kept_indices]`` (see :func:`tbci.align`)."""
        ...
    @property
    def dropped_documents(self) -> bool | None:
        """Whether building this Corpus dropped any input document: True, False,
        or None when unknown (loaded from disk or read from a text file). A Corpus
        derived from one that dropped documents (prep_documents) reports True."""
        ...
    def _mark_pruned_upstream(self) -> None: ...
    def _mark_history_unknown(self) -> None: ...

    metadata: object | None
    """Optional per-document metadata aligned to the surviving rows (a pandas
    DataFrame, set by :func:`tbci.from_dataframe`, or assigned directly)."""

    @property
    def doc_names(self) -> list[str]:
        """Document identifiers, one per document."""
        ...

    @property
    def doc_labels(self) -> list[str]:
        """Document labels, one per document."""
        ...

    def __repr__(self) -> str: ...


class DMR:
    """Dirichlet-Multinomial Regression topic model (Mimno & McCallum 2008).

    Like LDA, but the per-document topic prior is log-linear in document
    features: alpha_{d,t} = exp(lambda_t . x_d) + alpha_epsilon. The lambda prior
    is centered at log(alpha) on the intercept, so with a null covariate the model
    reduces to LDA with symmetric prior `alpha` (matching tomotopy's DMR default
    0.1). After fitting, the learned weights are in `feature_effects`.
    """
    @property
    def settings(self) -> dict:
        """The constructor configuration as a JSON-serialisable dict,
        keyword-named to match ``__init__`` (issue #400)."""
        ...


    @property
    def seed(self) -> int:
        """The random seed the model was constructed with."""
        ...

    def __init__(
        self,
        num_topics: int,
        *,
        beta: float = 0.01,
        optimize_interval: int = 50,
        burn_in: int = 200,
        seed: int = 13,
        alpha: float = 0.1,
        prior_variance: float = 1.0,
        alpha_epsilon: float = 1e-10,
        lbfgs_iters: int = 20,
        sampler: str = "sparse",
        num_threads: int = 1,
    ) -> None:
        """Create an unfitted DMR model. prior_variance is the Gaussian prior
        variance on the feature weights; lbfgs_iters caps L-BFGS steps per round.

        sampler selects the inference backend: "sparse" (default) is the
        SparseLDA collapsed-Gibbs sweep with the per-document DMR prior; "warp"
        is the WarpLDA cache-efficient sampler (per-document-α doc phase), whose
        per-sweep cost is flat in K; "cvb0" is deterministic collapsed
        variational Bayes (per-document α; the soft expected counts feed the λ
        optimizer directly), the quality choice at the cost of O(K)-per-token
        compute. As with plain LDA, warp is flat in K and overtakes sparse on
        speed around K~=50 (dominating at large K), while sparse keeps a small-K
        coherence edge and a convergence trace; the "warp"/"cvb0" paths record no
        convergence trace, so convergence_tol has no effect there.

        num_threads > 1 runs MALLET-style approximate-parallel Gibbs on the
        default sparse backend (partition documents, sample against per-worker
        count copies, merge; deterministic for a fixed num_threads+seed); 1 is the
        exact serial path. It is ignored by the warp/cvb0 backends and can be
        overridden per call via fit(num_threads=)."""
        ...

    def fit(
        self,
        data: Corpus | Sequence[Sequence[str]],
        features: numpy.typing.NDArray[numpy.float64] | Sequence[Sequence[float]] | None = None,
        *,
        feature_names: list[str] | None = None,
        iters: int = 1000,
        num_samples: int = 5,
        sample_interval: int = 25,
        progress: object | None = None,
        progress_interval: int = 50,
        keep_theta_draws: bool = True,
        num_theta_draws: int = 25,
        convergence_tol: float = 0.0,
        check_every: int = 10,
        covariates: Optional[numpy.typing.NDArray[numpy.float64]] = None,
        offset: Optional[numpy.typing.NDArray[numpy.float64]] = None,
        num_threads: int | None = None,
    ) -> "DMR":
        """Fit by collapsed Gibbs with the per-document Dirichlet prior
        alpha_{d,t} = exp(lambda_t . x_d + offset[d, t]). `features` (or
        `covariates`, a symmetric alias) is required: an (num_docs, F) covariate
        matrix (no intercept column — one is prepended), with feature_names naming
        the F columns. `offset` is an optional fixed (num_docs, num_topics) term
        added inside the exponent (e.g. a constant log(alpha) to set the baseline
        concentration); it shifts the predictor but is not itself estimated. The
        L-BFGS optimization of lambda runs every optimize_interval sweeps after
        burn_in; topic-word phi is averaged over num_samples samples taken every
        sample_interval sweeps."""
        ...

    @property
    def topic_word(self) -> numpy.typing.NDArray[numpy.float64]:
        """phi matrix of shape (num_topics, num_words)."""
        ...

    @property
    def doc_topic(self) -> numpy.typing.NDArray[numpy.float64]:
        """theta matrix of shape (num_docs, num_topics); rows sum to 1."""
        ...

    @property
    def alpha(self) -> numpy.typing.NDArray[numpy.float64]:
        """The baseline document-topic Dirichlet prior alpha, shape (num_topics,):
        exp(lambda_intercept), the per-topic prior at covariates = 0."""
        ...

    @property
    def theta_draws(self) -> numpy.typing.NDArray[numpy.float32] | None:
        """Thinned MCMC theta draws, shape (num_draws, num_docs, num_topics), float32,
        or None when keep_theta_draws=False."""
        ...

    @property
    def doc_lengths(self) -> list[int]:
        """Number of tokens in each training document."""
        ...

    @property
    def feature_effects(self) -> numpy.typing.NDArray[numpy.float64]:
        """Learned feature weights lambda, shape (num_topics, num_features). Column
        0 is the intercept; positive entries raise that topic's prevalence as the
        feature increases."""
        ...

    @property
    def feature_effect_se(self) -> numpy.typing.NDArray[numpy.float64] | None:
        """Standard error of each feature weight lambda, shape (num_topics,
        num_features), from the observed information of the penalized
        Dirichlet-multinomial likelihood evaluated at the counts lambda was last
        optimized against. Aligned to feature_effects; an effect more than ~2 SEs
        from zero is the usual significance cue. None when lambda was never
        optimized to a stationary point (e.g. optimize_interval=0, burn_in>=iters,
        lbfgs_iters=0, or L-BFGS did not converge), since the observed information
        is only a valid covariance at an optimum; also None for models saved before
        this was added."""
        ...

    @property
    def feature_names(self) -> list[str]:
        """Feature names aligned with feature_effects columns ('intercept' first)."""
        ...

    @property
    def vocabulary(self) -> list[str]: ...
    @property
    def doc_names(self) -> list[str]: ...
    @property
    def num_topics(self) -> int: ...
    @property
    def topic_names(self) -> list[str]: ...
    @topic_names.setter
    def topic_names(self, value: list[str]) -> None: ...

    @overload
    def top_words(self, n: int = ..., *, topic: int, weights: bool = ...) -> list[str]: ...
    @overload
    def top_words(self, n: int = ..., *, topic: None = ..., weights: bool = ...) -> list[list[str]]: ...
    def top_words(
        self, n: int = 10, *, topic: int | None = None, weights: bool = False
    ) -> list[str] | list[list[str]] | list[tuple[str, float]] | list[list[tuple[str, float]]]:
        """Top n words for one or all topics. Returns bare word strings by
        default; pass weights=True for (word, probability) pairs."""
        ...

    def coherence(self, n: int = 10, *, coherence_type: str = "u_mass", texts: "Corpus | Sequence[Sequence[str]] | None" = None) -> numpy.typing.NDArray[numpy.float64]:
        """UMass topic coherence per topic, shape (num_topics,)."""
        ...

    def transform(
        self,
        data: Corpus | Sequence[Sequence[str]],
        features: numpy.typing.NDArray[numpy.float64] | None = None,
        *,
        iters: int = 100,
        burn_in: int = 10,
        num_samples: int = 10,
        sample_interval: int = 5,
        seed: int | None = None,
        iterations: int | None = None,
    ) -> numpy.typing.NDArray[numpy.float64]:
        """Infer document-topic theta for new documents by collapsed Gibbs
        against the fitted topic-word matrix. `features` (optional, no intercept)
        sets each document's Dirichlet prior alpha_d = exp(Xgamma); if omitted
        the intercept-only baseline is used. Shape (num_new_docs, num_topics).
        `iterations` is deprecated; use `iters` instead."""
        ...

    def save(self, path: str) -> None:
        """Persist the fitted model to path. Reload with DMR.load."""
        ...

    @staticmethod
    def load(path: str) -> "DMR":
        """Load a model previously written by save."""
        ...

    @property
    def fit_history(self) -> list[tuple[int, float]]:
        """Per-iteration ``(iteration, objective)`` trace recorded every
        ``check_every`` sweeps during :meth:`fit` (empty when ``check_every=0``)."""
        ...
    @property
    def early_stopped(self) -> bool:
        """Alias of :attr:`converged` under the name that says what it
        means: True only if the fit early-stopped on ``convergence_tol``;
        False when the full ``iters`` ran (issue #755)."""
        ...
    @property
    def converged(self) -> bool:
        """True if fit early-stopped because the relative change in the objective
        fell below ``convergence_tol``; False when the full ``iters`` ran (the
        default, opt-in early stopping)."""
        ...
    def __repr__(self) -> str: ...


class CTM:
    """Correlated Topic Model (Blei & Lafferty; STM's logistic-normal core).
    Topics drawn from a logistic-normal prior with full covariance, so they can
    correlate (unlike LDA's Dirichlet). Fit by variational EM (STM's Laplace
    E-step)."""
    @property
    def initialization(self) -> str | None:
        """The initialization route the fit took (#410): 'spectral',
        'random-fallback', or 'random'; None before fit."""
        ...

    @property
    def settings(self) -> dict:
        """The constructor configuration as a JSON-serialisable dict,
        keyword-named to match ``__init__`` (issue #400)."""
        ...


    @property
    def seed(self) -> int:
        """The random seed the model was constructed with."""
        ...

    def __init__(
        self,
        num_topics: int,
        *,
        sigma_shrink: float = 0.0,
        seed: int = 13,
        init: str = "spectral",
        variational: str = "laplace",
    ) -> None:
        """num_topics >= 2. sigma_shrink in [0,1] shrinks topic covariance toward
        diagonal. init is "spectral" (default; deterministic anchor-word init,
        matching STM's default — seed is then irrelevant) or "random" (seeded).
        variational is "laplace" (default; full posterior covariance nu = H^-1)
        or "diagonal" (mean-field nu = diag(1/H_ii); faster at high K, drops the
        off-diagonal posterior covariance)."""
        ...

    def fit(
        self,
        data: Corpus | Sequence[Sequence[str]],
        *,
        iters: int = 500,
        convergence_tol: float = 1e-5,
        inference: str = "batch",
        batch_size: int = 256,
        tau: float = 64.0,
        kappa: float = 0.7,
        beta_init: numpy.typing.NDArray[numpy.float64] | Sequence[Sequence[float]] | None = None,
        em_tol: Optional[float] = None,
        keep_eta_cov: bool = True,
        num_threads: Optional[int] = None,
        spectral_projection_threshold: int = 10000,
        spectral_anchor_min_doc_frac: float = 0.003,
        progress: Callable[[int, int, dict], object] | None = None,
    ) -> "CTM":
        """EM stops once the relative change in the variational bound falls below
        convergence_tol or after iters iterations, whichever comes first. Pass
        convergence_tol=0 to always run iters steps. Check converged and bound
        afterward.

        inference selects the backend: "batch" (default, full variational EM) or
        "svi" (stochastic/online VB, Hoffman et al. 2013) for very large corpora.
        Under "svi", iters is the number of epochs (passes over the data), and the
        global parameters update from minibatches of batch_size docs with a Robbins-
        Monro step rho_t = (tau + t)^(-kappa). tau (>= 0) and kappa in (0.5, 1] set
        the learning-rate schedule. convergence_tol early-stops on the relative
        epoch-to-epoch change in the running training ELBO (each epoch's per-minibatch
        bounds summed; a streaming monitoring signal, not a fixed-parameter corpus
        bound), and fit_history reports that per-epoch trace; pass convergence_tol=0 to
        run the full epoch budget.

        beta_init (K x num_words) overrides the spectral/random topic-word
        initialization with a caller-supplied base beta -- the warm-start hook for
        reproducing an external fit (e.g. R stm's exact spectral beta). Batch only
        (not supported with inference="svi").

        keep_eta_cov=False skips storing the per-document variational covariance (nu),
        saving O(N*K^2) memory. The fit is bit-identical. Use _recompute_eta_cov() or
        posterior_theta_samples() (which falls back automatically) to regenerate nu.

        em_tol is a deprecated alias for convergence_tol."""
        ...

    @property
    def topic_word(self) -> numpy.typing.NDArray[numpy.float64]: ...
    @property
    def bound(self) -> float:
        """Final variational bound (approximate ELBO) at convergence."""
        ...
    @property
    def bound_history(self) -> list[float]:
        """Variational bound after each EM iteration (length = iterations run)."""
        ...
    @property
    def early_stopped(self) -> bool:
        """Alias of :attr:`converged` under the name that says what it
        means: True only if the fit early-stopped on ``convergence_tol``;
        False when the full ``iters`` ran (issue #755)."""
        ...
    @property
    def converged(self) -> bool:
        """True if EM met em_tol; False if it hit the iters cap."""
        ...
    @property
    def variational(self) -> str:
        """Variational-covariance mode: "laplace" (full nu = H^-1) or "diagonal"
        (mean-field nu = diag(1/H_ii))."""
        ...
    @property
    def fit_history(self) -> list[tuple[int, float]]:
        """Per-iteration variational bound trace: list of (iteration, bound) pairs."""
        ...
    @property
    def doc_topic(self) -> numpy.typing.NDArray[numpy.float64]: ...
    def posterior_doc_topic(
        self, *, n_samples: int = 400, seed: int = 13
    ) -> numpy.typing.NDArray[numpy.float64]:
        """Posterior-predictive ``E[softmax(η)]`` per document (D×K): a Monte-Carlo average over the
        full logistic-normal variational posterior, symmetric with ``TreeFieldTM.posterior_doc_topic``.
        Unlike the plug-in ``doc_topic`` it integrates the posterior covariance ν (needs
        ``keep_eta_cov=True``); the hedged θ to score held-out tokens with (#840). Deterministic
        given ``seed``."""
        ...
    @property
    def topic_correlation(self) -> numpy.typing.NDArray[numpy.float64]:
        """Topic-correlation matrix (num_topics, num_topics) from theta across docs."""
        ...
    @property
    def eta_mean(self) -> numpy.typing.NDArray[numpy.float64]:
        """Variational posterior means lambda, shape (num_docs, num_topics-1)."""
        ...
    @property
    def eta_cov(self) -> numpy.typing.NDArray[numpy.float32]:
        """Variational posterior covariances nu, shape (num_docs, K-1, K-1).
        Stored as float32 to halve memory; cast with np.asarray(model.eta_cov, dtype=np.float64) if needed.
        Raises RuntimeError if the model was fit with keep_eta_cov=False."""
        ...
    def _recompute_eta_cov(self) -> numpy.typing.NDArray[numpy.float32]:
        """Recompute the per-document variational covariance nu on demand.
        Use when the model was fit with keep_eta_cov=False. Returns the same
        (num_docs, K-1, K-1) float32 array as eta_cov."""
        ...
    @property
    def topic_covariance(self) -> numpy.typing.NDArray[numpy.float64]:
        """The fitted logistic-normal prior covariance Sigma over eta, shape
        (K-1, K-1); the last topic is the softmax reference. The model's own topic
        covariance (cf. topic_correlation, an across-document theta correlation)."""
        ...
    @property
    def vocabulary(self) -> list[str]: ...
    @property
    def doc_names(self) -> list[str]: ...
    @property
    def num_topics(self) -> int: ...
    @property
    def topic_names(self) -> list[str]: ...
    @topic_names.setter
    def topic_names(self, value: list[str]) -> None: ...

    @overload
    def top_words(self, n: int = ..., *, topic: int, weights: bool = ...) -> list[str]: ...
    @overload
    def top_words(self, n: int = ..., *, topic: None = ..., weights: bool = ...) -> list[list[str]]: ...
    def top_words(
        self, n: int = 10, *, topic: int | None = None, weights: bool = False
    ) -> list[str] | list[list[str]] | list[tuple[str, float]] | list[list[tuple[str, float]]]: ...

    def coherence(self, n: int = 10, *, coherence_type: str = "u_mass", texts: "Corpus | Sequence[Sequence[str]] | None" = None) -> numpy.typing.NDArray[numpy.float64]: ...
    def transform(
        self, data: Corpus | Sequence[Sequence[str]]
    ) -> numpy.typing.NDArray[numpy.float64]:
        """Infer document-topic theta for new documents by the variational
        E-step against the fitted globals. Shape (num_new_docs, num_topics)."""
        ...

    def save(self, path: str) -> None:
        """Persist the fitted model to path. Reload with CTM.load."""
        ...

    @staticmethod
    def load(path: str) -> "CTM":
        """Load a model previously written by save."""
        ...

    def __repr__(self) -> str: ...


class STM:
    """Structural Topic Model (Roberts, Stewart & Tingley): the correlated-topic
    core (CTM) plus prevalence covariates — the prior topic mean is a regression
    on document covariates (mu_d = X_d gamma)."""
    @property
    def initialization(self) -> str | None:
        """The initialization route the fit took (#410): 'spectral',
        'random-fallback', or 'random'; None before fit."""
        ...

    @property
    def settings(self) -> dict:
        """The constructor configuration as a JSON-serialisable dict,
        keyword-named to match ``__init__`` (issue #400)."""
        ...


    @property
    def seed(self) -> int:
        """The random seed the model was constructed with."""
        ...

    def __init__(
        self,
        num_topics: int,
        *,
        sigma_shrink: float = 0.0,
        seed: int = 13,
        init: str = "spectral",
        variational: str = "laplace",
    ) -> None:
        """init is "spectral" (default; deterministic anchor-word init matching
        STM's default) or "random" (seeded). With a content model the per-group
        beta is always random. variational is "laplace" (default; full posterior
        covariance nu = H^-1) or "diagonal" (mean-field nu = diag(1/H_ii); faster
        at high K, drops the off-diagonal posterior covariance)."""
        ...

    def fit(
        self,
        data: Corpus | Sequence[Sequence[str]],
        prevalence: numpy.typing.NDArray[numpy.float64] | Sequence[Sequence[float]] | None = None,
        *,
        prevalence_names: list[str] | None = None,
        content: Sequence[str] | Sequence[int] | None = None,
        content_names: list[str] | None = None,
        content_time: Sequence[str] | Sequence[int] | None = None,
        content_smooth: float = 1.0,
        content_prior_var: float = 0.5,
        content_prior: str = "l2",
        iters: int = 500,
        convergence_tol: float = 1e-5,
        gamma_prior: str = "pooled",
        gamma_enet: float = 1.0,
        beta_init: numpy.typing.NDArray[numpy.float64] | Sequence[Sequence[float]] | None = None,
        em_tol: Optional[float] = None,
        covariates: Optional[numpy.typing.NDArray[numpy.float64]] = None,
        keep_eta_cov: bool = True,
        num_threads: Optional[int] = None,
        spectral_projection_threshold: int = 10000,
        spectral_anchor_min_doc_frac: float = 0.003,
        progress: Callable[[int, int, dict], object] | None = None,
    ) -> "STM":
        """Fit. prevalence (or covariates, a symmetric alias) is (num_docs, F)
        covariates driving topic proportions (mu_d = X_d gamma; intercept
        prepended). content is one group label per document, making topic-word
        distributions vary by group (SAGE). At least one of
        prevalence/content must be given.

        EM stops once the relative change in the variational bound falls below
        convergence_tol (R stm's emtol) or after iters iterations, whichever
        comes first. Pass convergence_tol=0 to always run iters steps. Check
        converged and bound afterward.

        gamma_prior controls the prevalence-coefficient regression in the M-step:
        "pooled" (default) uses ridge regression; "l1" uses an elastic-net path
        with AIC-selected penalty, recommended for high-dimensional prevalence
        designs. gamma_enet is the elastic-net mix (1.0 = pure lasso, values in
        (0,1) add ridge; R stm's gamma.enet). Ignored when gamma_prior="pooled".

        beta_init (K x num_words) overrides the spectral/random topic-word
        initialization with a caller-supplied base beta -- the warm-start hook for
        reproducing an external fit (e.g. R stm's exact spectral beta).

        keep_eta_cov=False skips storing the per-document variational covariance (nu),
        saving O(N*K^2) memory. The fit is bit-identical. Use _recompute_eta_cov() or
        posterior_theta_samples() (which falls back automatically) to regenerate nu.

        em_tol is a deprecated alias for convergence_tol."""
        ...

    @property
    def topic_word(self) -> numpy.typing.NDArray[numpy.float64]: ...
    @property
    def bound(self) -> float:
        """Final variational bound (approximate ELBO) at convergence — R stm's
        convergence$bound."""
        ...
    @property
    def bound_history(self) -> list[float]:
        """Variational bound after each EM iteration (length = iterations run)."""
        ...
    @property
    def early_stopped(self) -> bool:
        """Alias of :attr:`converged` under the name that says what it
        means: True only if the fit early-stopped on ``convergence_tol``;
        False when the full ``iters`` ran (issue #755)."""
        ...
    @property
    def converged(self) -> bool:
        """True if EM met em_tol; False if it hit the iters cap."""
        ...
    @property
    def variational(self) -> str:
        """Variational-covariance mode: "laplace" (full nu = H^-1) or "diagonal"
        (mean-field nu = diag(1/H_ii))."""
        ...
    @property
    def fit_history(self) -> list[tuple[int, float]]:
        """Per-iteration variational bound trace: list of (iteration, bound) pairs."""
        ...
    @property
    def doc_topic(self) -> numpy.typing.NDArray[numpy.float64]: ...
    def posterior_doc_topic(
        self, *, n_samples: int = 400, seed: int = 13
    ) -> numpy.typing.NDArray[numpy.float64]:
        """Posterior-predictive ``E[softmax(η)]`` per document (D×K): a Monte-Carlo average over the
        full logistic-normal variational posterior, symmetric with ``TreeFieldTM.posterior_doc_topic``.
        Unlike the plug-in ``doc_topic`` it integrates the posterior covariance ν (needs
        ``keep_eta_cov=True``); the hedged θ to score held-out tokens with (#840). Deterministic
        given ``seed``."""
        ...
    @property
    def topic_correlation(self) -> numpy.typing.NDArray[numpy.float64]: ...
    @property
    def num_base_groups(self) -> int: ...
    @property
    def num_time_periods(self) -> int: ...
    @property
    def eta_mean(self) -> numpy.typing.NDArray[numpy.float64]:
        """Variational posterior means lambda, shape (num_docs, num_topics-1).
        With eta_cov, the logistic-normal posterior for method-of-composition."""
        ...
    @property
    def eta_cov(self) -> numpy.typing.NDArray[numpy.float32]:
        """Variational posterior covariances nu, shape (num_docs, K-1, K-1).
        Stored as float32 to halve memory; cast with np.asarray(model.eta_cov, dtype=np.float64) if needed.
        Raises RuntimeError if the model was fit with keep_eta_cov=False."""
        ...
    def _recompute_eta_cov(self) -> numpy.typing.NDArray[numpy.float32]:
        """Recompute the per-document variational covariance nu on demand.
        Use when the model was fit with keep_eta_cov=False. Returns the same
        (num_docs, K-1, K-1) float32 array as eta_cov."""
        ...
    @property
    def topic_covariance(self) -> numpy.typing.NDArray[numpy.float64]:
        """The fitted logistic-normal prior covariance Sigma over eta, shape
        (K-1, K-1); the last topic is the softmax reference. The model's own topic
        covariance (cf. topic_correlation, an across-document theta correlation)."""
        ...
    @property
    def prevalence_effects(self) -> numpy.typing.NDArray[numpy.float64]:
        """gamma, shape (num_features, num_topics-1). RuntimeError if no
        prevalence. Prefer tbci.stm.estimate_effect for inference."""
        ...
    @property
    def feature_names(self) -> list[str]: ...
    @property
    def topic_word_by_group(self) -> numpy.typing.NDArray[numpy.float64]:
        """Per-group topic-word, shape (num_topics, num_groups, num_words).
        RuntimeError if fit without content covariates."""
        ...
    @property
    def content_kappa(self) -> dict[str, numpy.typing.NDArray[numpy.float64]]:
        """The SAGE content-model kappa decomposition as a dict: 'm' (num_words,),
        'kappa_topic' (num_topics, num_words), 'kappa_cov' (num_groups, num_words),
        'kappa_interaction' (num_topics, num_groups, num_words). Per-group
        log-probabilities are m + kappa_topic + kappa_cov + kappa_interaction
        (softmax over words). These are the additive parts R stm's sageLabels()
        ranks words by; the per-group beta alone does not identify them.
        RuntimeError if fit without content covariates."""
        ...
    @property
    def groups(self) -> list[str]:
        """Content group names (axis-1 of topic_word_by_group). RuntimeError if
        fit without content covariates."""
        ...
    @property
    def vocabulary(self) -> list[str]: ...
    @property
    def doc_names(self) -> list[str]: ...
    @property
    def num_topics(self) -> int: ...
    @property
    def topic_names(self) -> list[str]: ...
    @topic_names.setter
    def topic_names(self, value: list[str]) -> None: ...

    @overload
    def top_words(self, n: int = ..., *, topic: int, weights: bool = ...) -> list[str]: ...
    @overload
    def top_words(self, n: int = ..., *, topic: None = ..., weights: bool = ...) -> list[list[str]]: ...
    def top_words(
        self, n: int = 10, *, topic: int | None = None, weights: bool = False
    ) -> list[str] | list[list[str]] | list[tuple[str, float]] | list[list[tuple[str, float]]]: ...

    def word_contrast(
        self, topic: int, group_a: str | int, group_b: str | int, n: int = 10
    ) -> list[tuple[str, float]]:
        """Words most distinguishing how `topic` is worded in group_a vs group_b
        (log word-prob ratio; positive favours group_a). Requires content.

        Caveat: a named actor (person/place name) present in only one group — a
        legislator's surname under content=party, say — tops the contrast as
        speaker identity, not framing. Strip actor names from the vocabulary
        before a content covariate that correlates with the actor (issue #743)."""
        ...

    def coherence(self, n: int = 10, *, coherence_type: str = "u_mass", texts: "Corpus | Sequence[Sequence[str]] | None" = None) -> numpy.typing.NDArray[numpy.float64]: ...
    def transform(
        self,
        data: Corpus | Sequence[Sequence[str]],
        *,
        eta_prior_mean: numpy.typing.NDArray[numpy.float64] | None = None,
    ) -> numpy.typing.NDArray[numpy.float64]:
        """Infer document-topic theta for new documents by the variational
        E-step against the fitted globals (beta and the logistic-normal prior).
        Shape (num_new_docs, num_topics).

        When eta_prior_mean is None (default), the covariate-free baseline mu
        is used for every document. When eta_prior_mean is a
        (num_docs, num_topics-1) array, row d is the prior mean for document d.
        The ergonomic covariate path is tbci.stm.transform."""
        ...

    def save(self, path: str) -> None:
        """Persist the fitted model to path. Reload with STM.load."""
        ...

    @staticmethod
    def load(path: str) -> "STM":
        """Load a model previously written by save."""
        ...

    def __repr__(self) -> str: ...


class STS:
    """Structural Topic and Sentiment-Discourse model (Chen & Mankad 2024): STM
    plus a per-document, per-topic continuous sentiment-discourse latent that
    modulates the topic-word distribution, with both prevalence and sentiment
    driven by document covariates. Fit by Laplace variational EM."""
    @property
    def initialization(self) -> str | None:
        """The initialization route the fit took (#410): 'spectral',
        'random-fallback', or 'random'; None before fit."""
        ...

    @property
    def settings(self) -> dict:
        """The constructor configuration as a JSON-serialisable dict,
        keyword-named to match ``__init__`` (issue #400)."""
        ...


    @property
    def seed(self) -> int:
        """The random seed the model was constructed with."""
        ...

    def __init__(
        self,
        num_topics: int,
        *,
        seed: int = 13,
        init: str = "spectral",
    ) -> None:
        """init is "spectral" (default; deterministic anchor-word init) or
        "random" (seeded)."""
        ...

    def fit(
        self,
        data: Corpus | Sequence[Sequence[str]],
        sentiment_seed: Sequence[float],
        prevalence: numpy.typing.NDArray[numpy.float64] | Sequence[Sequence[float]] | None = None,
        *,
        prevalence_names: list[str] | None = None,
        iters: int = 30,
        convergence_tol: float = 1e-5,
        kappa_estimation: str | None = None,
        kappa_ridge: float = 1e-3,
        em_tol: Optional[float] = None,
        covariates: Optional[numpy.typing.NDArray[numpy.float64]] = None,
        keep_eta_cov: bool = True,
        reference: str = "none",
        progress: Callable[[int, int, dict], object] | None = None,
    ) -> "STS":
        """Fit. sentiment_seed (required, one value per document) defines the
        aggregation groups for the topic-word (kappa) Poisson M-step and seeds the
        initial sentiment — e.g. a star rating the sentiment should track.
        prevalence (or covariates, a symmetric alias) is (num_docs, F) covariates
        driving both topic prevalence and sentiment-discourse (alpha_d ~ N(X_d
        Gamma, Sigma); intercept prepended).

        EM stops once the relative change in the variational bound falls below
        convergence_tol or after iters iterations. kappa_estimation chooses the
        topic-word estimator: None (default) uses "lasso" -- R STS.R's default --
        unless a reference profile overrides it; "lasso" (an L1 Poisson path with
        AIC-selected penalty, the reference opt.kappa.R glmnet default), "ridge"
        (tbci-native ridge-penalized Poisson; kappa_ridge sets the ridge, an opt-in
        for large-K regimes where it is faster), or "adjusted" (the CRAN sts public
        default: the same L1/AIC solve with a phi-mass-weighted sentiment aggregation).

        reference selects a reference-fidelity profile: "none" (default: the
        reference STS.R init -- prevalence latents at 0 and prior covariance diag(20)
        -- honoring kappa_estimation, so the default lasso fit reproduces the
        reference), "paper" (Chen & Mankad 2024: their stm(max.em.its=0)
        seed -- prevalence latents at 0 and prior covariance diag(20) -- the "lasso"
        estimator, no kappa damping), or "cran" (CRAN sts: same init, the "adjusted"
        estimator, reference half-step kappa damping). A reference profile forces its own estimator, so
        pairing it with any explicit kappa_estimation that differs (including an
        explicit "ridge") raises.

        keep_eta_cov=False skips storing the per-document variational covariance
        (nu), saving O(N*(2K-1)^2) memory. The fit is bit-identical. Use
        _recompute_eta_cov() to regenerate on demand.

        em_tol is a deprecated alias for convergence_tol."""
        ...

    @property
    def topic_word(self) -> numpy.typing.NDArray[numpy.float64]:
        """Baseline topic-word matrix beta at neutral sentiment, (num_topics, V)."""
        ...
    def topic_word_at(self, level: float) -> numpy.typing.NDArray[numpy.float64]:
        """Topic-word matrix beta at sentiment level `level` (applied to every
        topic), (num_topics, V). Pass percentiles of `sentiment` to inspect the
        wording at positive vs. negative sentiment."""
        ...
    @property
    def doc_topic(self) -> numpy.typing.NDArray[numpy.float64]:
        """Document-topic prevalence matrix theta, (num_docs, num_topics)."""
        ...
    @property
    def sentiment(self) -> numpy.typing.NDArray[numpy.float64]:
        """Per-document topic sentiment-discourse alpha^(s), (num_docs, num_topics)."""
        ...
    @property
    def prevalence_effects(self) -> numpy.typing.NDArray[numpy.float64]:
        """Prevalence regression coefficients, (num_features, num_topics-1).
        Requires a prevalence design at fit time."""
        ...
    @property
    def sentiment_effects(self) -> numpy.typing.NDArray[numpy.float64]:
        """Sentiment-discourse regression coefficients, (num_features, num_topics).
        Requires a prevalence design at fit time."""
        ...
    @property
    def eta_mean(self) -> numpy.typing.NDArray[numpy.float64]:
        """Per-document variational posterior means of the logistic-normal latent
        eta = [alpha^(p)_{1..K-1}, alpha^(s)_{1..K}], (num_docs, 2*num_topics-1).
        With eta_cov, the joint prevalence/sentiment posterior."""
        ...
    @property
    def eta_cov(self) -> numpy.typing.NDArray[numpy.float32]:
        """Per-document variational posterior covariances of eta,
        (num_docs, 2*num_topics-1, 2*num_topics-1).
        Stored as float32 to halve memory; cast with np.asarray(model.eta_cov, dtype=np.float64) if needed.
        Raises RuntimeError if the model was fit with keep_eta_cov=False."""
        ...
    def _recompute_eta_cov(self) -> numpy.typing.NDArray[numpy.float32]:
        """Recompute the per-document variational covariance nu on demand.
        Use when the model was fit with keep_eta_cov=False. Returns the same
        (num_docs, 2*num_topics-1, 2*num_topics-1) float32 array as eta_cov."""
        ...
    @property
    def doc_names(self) -> list[str]:
        """Document labels (row order of doc_topic); default index strings."""
        ...
    def transform(
        self, data: Corpus | Sequence[Sequence[str]]
    ) -> numpy.typing.NDArray[numpy.float64]:
        """Infer topic prevalence theta for new documents by the Laplace E-step
        against the fitted globals (kappa, m, Sigma) with a zero prior mean.
        Out-of-vocabulary tokens are dropped. Returns (num_docs, num_topics)."""
        ...
    def save(self, path: str) -> None:
        """Save the fitted model to path. Reload with STS.load."""
        ...
    @staticmethod
    def load(path: str) -> STS:
        """Load a model previously written by save."""
        ...
    @property
    def bound(self) -> float: ...
    @property
    def bound_history(self) -> list[float]: ...
    @property
    def early_stopped(self) -> bool:
        """Alias of :attr:`converged` under the name that says what it
        means: True only if the fit early-stopped on ``convergence_tol``;
        False when the full ``iters`` ran (issue #755)."""
        ...
    @property
    def converged(self) -> bool: ...
    @property
    def fit_history(self) -> list[tuple[int, float]]: ...
    @property
    def feature_names(self) -> list[str]: ...
    @property
    def vocabulary(self) -> list[str]: ...
    @property
    def num_topics(self) -> int: ...
    def top_words(
        self, n: int = 10, *, topic: int | None = None, weights: bool = False
    ) -> list[str] | list[list[str]] | list[tuple[str, float]] | list[list[tuple[str, float]]]:
        """Top n words per topic (or one topic) at neutral sentiment. Bare word
        strings by default; pass weights=True for (word, probability) pairs."""
        ...
    def coherence(self, n: int = 10, *, coherence_type: str = "u_mass", texts: "Corpus | Sequence[Sequence[str]] | None" = None) -> numpy.typing.NDArray[numpy.float64]: ...
    topic_names: list[str]


class DTM:
    """Dynamic Topic Model (Blei & Lafferty 2006): topics whose word
    distributions evolve across time slices via a Gaussian state-space model.
    Fit variationally with Kalman smoothing (a port of Blei's C dtm /
    gensim's LdaSeqModel). Query a topic's distribution at a slice with
    topic_word(time) and a word's trajectory with word_evolution(topic, word).

    Topics are shared across slices, so it also exposes per-document topic
    proportions via `doc_topic` (the final-iteration variational gammas,
    row-normalized); the topic-word distributions are what evolve (#494)."""
    @property
    def initialization(self) -> str | None:
        """The initialization route the fit took (#410): 'spectral',
        'random-fallback', or 'random'; None before fit."""
        ...

    @property
    def settings(self) -> dict:
        """The constructor configuration as a JSON-serialisable dict,
        keyword-named to match ``__init__`` (issue #400)."""
        ...


    @property
    def seed(self) -> int:
        """The random seed the model was constructed with."""
        ...

    def __init__(
        self,
        num_topics: int,
        *,
        alpha: float = 0.01,
        chain_variance: float = 0.005,
        obs_variance: float = 0.5,
        seed: int = 13,
        init: str = "random",
    ) -> None:
        """num_topics >= 2. chain_variance controls how much a topic may drift
        between adjacent slices (larger = freer). alpha, chain_variance,
        obs_variance must be > 0. init is "random" (default; a seeded static-LDA
        seed, matching gensim's LdaSeqModel) or "spectral" (the deterministic
        anchor-word seed shared with STM/CTM/STS, reproducible across seeds;
        choose it when you want a single deterministic fit)."""
        ...

    def fit(
        self,
        data: Corpus | Sequence[Sequence[str]],
        times: Sequence[int],
        *,
        iters: int = 20,
        progress: Callable[[int, int, dict], object] | None = None,
    ) -> "DTM":
        """Fit by variational EM. `times` is each document's integer time-slice
        index (0-based, contiguous); the slice count is max(times)+1."""
        ...

    def topic_word(self, time: int) -> numpy.typing.NDArray[numpy.float64]:
        """Topic-word matrix at `time`, shape (num_topics, num_words); rows sum to 1."""
        ...

    @property
    def doc_topic(self) -> numpy.typing.NDArray[numpy.float64]:
        """Per-document topic proportions, shape (num_docs, num_topics); rows
        sum to 1 (#494). The final-iteration variational gammas (gensim's
        self.gammas), row-normalized. Topics are shared across slices."""
        ...

    def word_evolution(
        self, topic: int, word: str | int
    ) -> numpy.typing.NDArray[numpy.float64]:
        """A word's probability in `topic` across slices, shape (num_times,)."""
        ...

    def top_words(
        self, topic: int, time: int, n: int = 10, *, weights: bool = False
    ) -> list[str] | list[tuple[str, float]]:
        """Top n words for `topic` at slice `time`. Bare word strings by default;
        pass weights=True for (word, probability) pairs."""
        ...

    def word_drift(
        self, topic: int, *, n: int = 10, from_time: int = 0, to_time: int | None = None
    ) -> dict[str, list[tuple[str, float]]]:
        """Words inside `topic` whose probability changed most between two slices
        (default first and last). Returns {"rising": [(word, delta)], "falling":
        [(word, delta)]} — what makes the topic's vocabulary evolve."""
        ...

    @property
    def num_topics(self) -> int: ...
    @property
    def num_times(self) -> int: ...
    @property
    def bound(self) -> float:
        """The final variational bound (ELBO) reached during fitting."""
        ...
    @property
    def fit_history(self) -> list[tuple[int, float]]:
        """Per-iteration trace: list of (iteration, objective) pairs. Empty for DTM."""
        ...
    @property
    def early_stopped(self) -> bool:
        """Alias of :attr:`converged` under the name that says what it
        means: True only if the fit early-stopped on ``convergence_tol``;
        False when the full ``iters`` ran (issue #755)."""
        ...
    @property
    def converged(self) -> bool:
        """Always False; DTM has no early-stop criterion."""
        ...
    @property
    def vocabulary(self) -> list[str]: ...
    @property
    def topic_names(self) -> list[str]: ...
    @topic_names.setter
    def topic_names(self, value: list[str]) -> None: ...

    def save(self, path: str) -> None:
        """Persist the fitted model to path. Reload with DTM.load."""
        ...

    @staticmethod
    def load(path: str) -> "DTM":
        """Load a model previously written by save."""
        ...

    def __repr__(self) -> str: ...


class DETM:
    """Dynamic Embedded Topic Model (Dieng, Ruiz & Blei 2019): ETM extended to
    time-stamped corpora. The topic embeddings (alpha) and the per-time topic prior
    (eta) each follow a Gaussian random walk, so a topic's words drift smoothly
    across time slices. Fit by minibatch Adam on the ELBO with hand-coded gradients
    (structured amortized variational inference; q(eta) is the reference's multi-layer
    LSTM over the per-time bag of words, with hand-coded backprop-through-time). You
    supply the word embeddings rho like ETM. The headline output is the time-varying
    topic-word tensor beta_over_time (num_times, num_topics, vocab); topic_word is its
    mean over time."""
    @property
    def settings(self) -> dict:
        """The constructor configuration as a JSON-serialisable dict,
        keyword-named to match ``__init__`` (issue #400)."""
        ...


    @property
    def seed(self) -> int:
        """The random seed the model was constructed with."""
        ...

    def __init__(
        self,
        num_topics: int,
        *,
        delta: float = 0.005,
        hidden_size: int = 800,
        eta_hidden_size: int = 200,
        eta_nlayers: int = 3,
        batch_size: int = 1000,
        lr: float = 0.005,
        wdecay: float = 1.2e-6,
        grad_clip: float | None = None,
        convergence_tol: float = 0.0,
        seed: int = 13,
    ) -> None:
        """num_topics >= 2. delta is the random-walk variance knob on the
        topic-embedding and topic-prior trajectories (the prior variance for a step
        is delta; the reference sets the prior log-variance to log(delta); smaller =
        smoother drift).
        hidden_size is the document encoder width; eta_hidden_size/eta_nlayers size the
        LSTM that amortizes the per-time topic prior q(eta) (reference defaults 200/3);
        batch_size/lr/wdecay drive Adam; convergence_tol stops on the relative change
        in the epoch ELBO (0 disables). grad_clip is an optional global gradient-norm
        clip (the reference's --clip), off by default (None); set a positive float to
        rescale each minibatch's gradients to that global L2 norm before the Adam step,
        which stabilizes training on large vocabularies at higher learning rates. The
        variational log-variances are additionally clamped before every exp for
        numerical stability (internal; never reached on a well-behaved fit)."""
        ...

    def fit(
        self,
        data: Corpus | Sequence[Sequence[str]],
        word_embeddings: numpy.typing.ArrayLike,
        vocabulary: Sequence[str],
        *,
        times: Sequence[int] | None = None,
        timestamps: Sequence[int] | None = None,
        iters: int = 100,
        convergence_tol: float | None = None,
        progress: Callable[[int, int, dict], object] | None = None,
    ) -> "DETM":
        """Fit on `data` with `word_embeddings` (len(vocabulary), L) aligned to
        `vocabulary`. `times` is each document's integer time-slice index (0-based,
        contiguous; `timestamps` is the accepted alias). `iters` is the epoch count."""
        ...

    def topic_word_at(self, t: int) -> numpy.typing.NDArray[numpy.float64]:
        """Topic-word matrix at a single time slice, shape (num_topics, vocab)."""
        ...

    def top_words(
        self, n: int = 10, *, topic: int | None = None, weights: bool = False
    ) -> list[str] | list[list[str]] | list[tuple[str, float]] | list[list[tuple[str, float]]]:
        """Top n words per topic from the time-collapsed topic_word. Bare word
        strings by default; pass weights=True for (word, probability) pairs."""
        ...

    def top_words_at(
        self, t: int, n: int = 10, *, topic: int | None = None, weights: bool = False
    ) -> list[str] | list[list[str]] | list[tuple[str, float]] | list[list[tuple[str, float]]]:
        """Top n words for the topics at a single time slice t. Bare word strings
        by default; pass weights=True for (word, probability) pairs."""
        ...

    def coherence(self, n: int = 10, *, coherence_type: str = "u_mass", texts: "Corpus | Sequence[Sequence[str]] | None" = None) -> numpy.typing.NDArray[numpy.float64]:
        """UMass coherence for each topic's top-n words (time-collapsed)."""
        ...

    @property
    def num_topics(self) -> int: ...
    @property
    def num_times(self) -> int: ...
    @property
    def topic_word(self) -> numpy.typing.NDArray[numpy.float64]:
        """Time-collapsed topic-word matrix (num_topics, vocab): mean of beta over
        time. Rows sum to 1."""
        ...
    @property
    def beta_over_time(self) -> numpy.typing.NDArray[numpy.float64]:
        """Time-varying topic-word tensor (num_times, num_topics, vocab)."""
        ...
    @property
    def topic_word_over_time(self) -> numpy.typing.NDArray[numpy.float64]:
        """Alias of beta_over_time (num_times, num_topics, vocab)."""
        ...
    @property
    def doc_topic(self) -> numpy.typing.NDArray[numpy.float64]:
        """Document-topic proportions theta (num_docs, num_topics)."""
        ...
    @property
    def alpha(self) -> numpy.typing.NDArray[numpy.float64]:
        """Topic-embedding trajectories (num_times, num_topics, L)."""
        ...
    @property
    def eta(self) -> numpy.typing.NDArray[numpy.float64]:
        """Time-varying topic prevalence prior (num_times, num_topics)."""
        ...
    @property
    def bound(self) -> float:
        """The final ELBO reached during fitting."""
        ...
    @property
    def early_stopped(self) -> bool:
        """Alias of :attr:`converged` under the name that says what it
        means: True only if the fit early-stopped on ``convergence_tol``;
        False when the full ``iters`` ran (issue #755)."""
        ...
    @property
    def converged(self) -> bool: ...
    @property
    def fit_history(self) -> list[tuple[int, float]]:
        """Per-epoch trace: list of (epoch, ELBO) pairs."""
        ...
    @property
    def vocabulary(self) -> list[str]: ...
    @property
    def doc_names(self) -> list[str]: ...
    @property
    def topic_names(self) -> list[str]: ...
    @topic_names.setter
    def topic_names(self, value: list[str]) -> None: ...

    def save(self, path: str) -> None:
        """Persist the fitted model to path. Reload with DETM.load."""
        ...

    @staticmethod
    def load(path: str) -> "DETM":
        """Load a model previously written by save."""
        ...

    def __repr__(self) -> str: ...


class SupervisedLDA:
    """Supervised LDA (Blei & McAuliffe 2007): LDA where each document has a
    real-valued response y_d ~ N(eta^T zbar_d, sigma^2) regressed on its topic
    usage. Topics are shaped to predict the response; `coefficients` (eta) report
    how each topic moves y. `predict` scores new docs.

    inference="variational" (default) is the original Blei & McAuliffe (2007)
    variational EM; inference="gibbs" is the collapsed Gibbs sampler used by
    tomotopy."""
    @property
    def settings(self) -> dict:
        """The constructor configuration as a JSON-serialisable dict,
        keyword-named to match ``__init__`` (issue #400)."""
        ...


    @property
    def seed(self) -> int:
        """The random seed the model was constructed with."""
        ...

    @property
    def inference(self) -> str:
        """The inference backend ("variational" or "gibbs")."""
        ...

    def __init__(
        self,
        num_topics: int,
        *,
        alpha: float = 0.1,
        seed: int = 13,
        inference: str = "variational",
    ) -> None:
        """num_topics >= 2. alpha is the Dirichlet concentration on doc-topic
        proportions; both must be > 0. inference is "variational" (Blei &
        McAuliffe variational EM) or "gibbs" (tomotopy-style collapsed Gibbs)."""
        ...

    def fit(
        self,
        data: Corpus | Sequence[Sequence[str]],
        y: Sequence[float],
        *,
        iters: int = 25,
        var_iters: int = 15,
        keep_theta_draws: bool = True,
        num_theta_draws: int = 25,
        convergence_tol: float = 0.0,
        check_every: int = 1,
        num_threads: int | None = None,
        progress: Callable[[int, int, dict], object] | None = None,
    ) -> "SupervisedLDA":
        """Fit the model. `y` is the per-document response (length = number of
        documents). With inference="variational", `iters` is EM iterations and
        `var_iters` the per-document E-step iterations. With inference="gibbs",
        `iters` is the number of collapsed-Gibbs sweeps (use more, e.g. 1000) and
        `var_iters`/`convergence_tol` do not apply."""
        ...

    def predict(
        self,
        data: Corpus | Sequence[Sequence[str]],
        *,
        var_iters: int = 20,
        return_std: bool = False,
    ) -> (
        numpy.typing.NDArray[numpy.float64]
        | tuple[numpy.typing.NDArray[numpy.float64], numpy.typing.NDArray[numpy.float64]]
    ):
        """Predict y-hat for new documents. Out-of-vocabulary words are ignored.

        With return_std=False (default) returns a 1-D array of predictions. With
        return_std=True returns (mean, std), where std propagates the new document's
        variational topic uncertainty through the regression plus the residual
        variance sigma^2. This is a conditional predictive spread (it holds the
        fitted beta, eta, sigma^2 fixed and uses the mean-field Cov(zbar)), not a
        full Bayesian posterior-predictive interval; mean +/- 1.96 * std is a
        Gaussian approximation under those conditions."""
        ...

    @property
    def topic_word(self) -> numpy.typing.NDArray[numpy.float64]: ...
    @property
    def doc_topic(self) -> numpy.typing.NDArray[numpy.float64]: ...
    @property
    def alpha(self) -> numpy.typing.NDArray[numpy.float64]:
        """The symmetric document-topic Dirichlet prior alpha, shape (num_topics,)."""
        ...
    @property
    def theta_draws(self) -> numpy.typing.NDArray[numpy.float32] | None:
        """Theta draws sampled from Dirichlet(gamma_d) at fit end, shape
        (num_draws, num_docs, num_topics), or None when keep_theta_draws=False."""
        ...
    @property
    def doc_lengths(self) -> list[int]:
        """Number of tokens in each training document."""
        ...
    @property
    def coefficients(self) -> numpy.typing.NDArray[numpy.float64]:
        """Regression coefficients eta, shape (num_topics,) — how each topic
        moves the response per unit of topic frequency."""
        ...
    @property
    def coefficient_se(self) -> numpy.typing.NDArray[numpy.float64] | None:
        """Standard error of each regression coefficient eta, shape (num_topics,),
        from the OLS covariance sigma^2 * M^-1 where M = sum_d E[zbar zbar^T] is the
        normal-equations matrix the fit solves for eta. This is a conditional
        approximation — it treats the fitted topics, beta, and the variational
        moments as fixed, so it does not propagate topic/beta uncertainty. Read
        |eta| > ~2*SE as an informal importance cue under those assumptions, not a
        calibrated significance test. Aligned to coefficients. None for models saved
        before this was added."""
        ...
    @property
    def sigma2(self) -> float:
        """The fitted response variance sigma^2."""
        ...
    @property
    def num_topics(self) -> int: ...
    @property
    def vocabulary(self) -> list[str]: ...
    @property
    def doc_names(self) -> list[str]: ...
    @property
    def topic_names(self) -> list[str]: ...
    @topic_names.setter
    def topic_names(self, value: list[str]) -> None: ...

    @overload
    def top_words(self, n: int = ..., *, topic: int, weights: bool = ...) -> list[str]: ...
    @overload
    def top_words(self, n: int = ..., *, topic: None = ..., weights: bool = ...) -> list[list[str]]: ...
    def top_words(
        self, n: int = 10, *, topic: int | None = None, weights: bool = False
    ) -> list[str] | list[list[str]] | list[tuple[str, float]] | list[list[tuple[str, float]]]: ...

    def coherence(self, n: int = 10, *, coherence_type: str = "u_mass", texts: "Corpus | Sequence[Sequence[str]] | None" = None) -> numpy.typing.NDArray[numpy.float64]: ...
    def transform(
        self,
        data: Corpus | Sequence[Sequence[str]],
        *,
        iters: int = 100,
        burn_in: int = 10,
        num_samples: int = 10,
        sample_interval: int = 5,
        seed: int | None = None,
        iterations: int | None = None,
    ) -> numpy.typing.NDArray[numpy.float64]:
        """Infer document-topic theta for new documents by collapsed Gibbs
        against the fitted topic-word matrix (the response is not used). Shape
        (num_new_docs, num_topics). Predict the response with transform @ eta.
        `iterations` is deprecated; use `iters` instead."""
        ...
    def save(self, path: str) -> None:
        """Persist the fitted model to path. Reload with SupervisedLDA.load."""
        ...

    @staticmethod
    def load(path: str) -> "SupervisedLDA":
        """Load a model previously written by save."""
        ...

    @property
    def fit_history(self) -> list[tuple[int, float]]:
        """Per-iteration ``(iteration, objective)`` trace recorded every
        ``check_every`` sweeps during :meth:`fit` (empty when ``check_every=0``)."""
        ...
    @property
    def early_stopped(self) -> bool:
        """Alias of :attr:`converged` under the name that says what it
        means: True only if the fit early-stopped on ``convergence_tol``;
        False when the full ``iters`` ran (issue #755)."""
        ...
    @property
    def converged(self) -> bool:
        """True if fit early-stopped because the relative change in the objective
        fell below ``convergence_tol``; False when the full ``iters`` ran (the
        default, opt-in early stopping)."""
        ...
    def __repr__(self) -> str: ...


class SAGE:
    """Content-covariate topic model (SAGE / the STM content model). Topics are
    shared but each topic's word distribution varies by a document-level group
    covariate, so you can read how a topic is worded differently across groups."""
    @property
    def settings(self) -> dict:
        """The constructor configuration as a JSON-serialisable dict,
        keyword-named to match ``__init__`` (issue #400)."""
        ...


    @property
    def seed(self) -> int:
        """The random seed the model was constructed with."""
        ...

    def __init__(
        self,
        num_topics: int,
        *,
        alpha: float = 0.1,
        prior: str = "laplace",
        prior_variance: float = 1.0,
        optimize_interval: int = 50,
        burn_in: int = 200,
        seed: int = 13,
        lbfgs_iters: int = 20,
    ) -> None: ...
    @property
    def prior(self) -> str:
        """The prior on the κ content deviations (``"laplace"``, ``"gaussian"``,
        or ``"jeffreys"``)."""
        ...
    @property
    def content_kappa(self) -> dict:
        """The fitted content deviations κ as a dict of numpy arrays: ``"topic"``
        (K×V), ``"group"`` (G×V), and ``"interaction"`` (K·G×V). Under a sparse
        ``prior`` most entries are ~0."""
        ...

    def fit(
        self,
        data: Corpus | Sequence[Sequence[str]],
        groups: Sequence[str] | Sequence[int],
        *,
        group_names: list[str] | None = None,
        iters: int = 1000,
        num_samples: int = 5,
        sample_interval: int = 25,
        progress: Optional[object] = None,
        progress_interval: int = 50,
        keep_theta_draws: bool = True,
        num_theta_draws: int = 25,
        convergence_tol: float = 0.0,
        check_every: int = 10,
    ) -> "SAGE":
        """Fit. groups is one group label per document (strings or ints);
        group_names fixes group order (default: sorted union)."""
        ...

    @property
    def topic_word(self) -> numpy.typing.NDArray[numpy.float64]:
        """Per-group topic-word, shape (num_topics, num_groups, num_words)."""
        ...

    @property
    def topic_word_marginal(self) -> numpy.typing.NDArray[numpy.float64]:
        """Group-neutral topic-word, shape (num_topics, num_words): the per-group
        beta averaged with equal weight over groups (a uniform group prior), a
        deliberate group-neutral summary of each topic. Not the empirical marginal
        sum_g P(g|z=k) beta_{k,g}, which would tilt toward more prevalent groups;
        use topic_word for the full per-group distributions."""
        ...

    @property
    def doc_topic(self) -> numpy.typing.NDArray[numpy.float64]:
        """theta, shape (num_docs, num_topics); rows sum to 1."""
        ...

    @property
    def alpha(self) -> numpy.typing.NDArray[numpy.float64]:
        """The symmetric document-topic Dirichlet prior alpha, shape (num_topics,).
        SAGE's sparse additive parameterization is on the word side; the document
        side is an ordinary Dirichlet."""
        ...

    @property
    def theta_draws(self) -> numpy.typing.NDArray[numpy.float32] | None:
        """Thinned MCMC theta draws, shape (num_draws, num_docs, num_topics), float32,
        or None when keep_theta_draws=False."""
        ...

    @property
    def doc_lengths(self) -> list[int]:
        """Number of tokens in each training document."""
        ...

    @property
    def groups(self) -> list[str]:
        """Group names, in the index order of topic_word's second axis."""
        ...

    @property
    def vocabulary(self) -> list[str]: ...
    @property
    def doc_names(self) -> list[str]: ...
    @property
    def num_topics(self) -> int: ...
    @property
    def num_groups(self) -> int: ...
    @property
    def topic_names(self) -> list[str]: ...
    @topic_names.setter
    def topic_names(self, value: list[str]) -> None: ...

    @overload
    def top_words(self, n: int = ..., *, topic: int, group: str | int | None = ..., weights: bool = ...) -> list[str]: ...
    @overload
    def top_words(self, n: int = ..., *, topic: None = ..., group: str | int | None = ..., weights: bool = ...) -> list[list[str]]: ...
    def top_words(
        self, n: int = 10, *, topic: int | None = None, group: str | int | None = None, weights: bool = False
    ) -> list[str] | list[list[str]] | list[tuple[str, float]] | list[list[tuple[str, float]]]:
        """Top n words. `topic=None` (default) returns a list of lists, one per
        topic. `topic=k` returns that topic's list. `group` (name or index)
        selects a group-specific distribution; None uses the group-averaged
        distribution. Bare word strings by default; pass weights=True for
        (word, prob) pairs."""
        ...

    def word_contrast(
        self, topic: int, group_a: str | int, group_b: str | int, n: int = 10
    ) -> list[tuple[str, float]]:
        """Words most distinguishing how `topic` is worded in group_a vs group_b,
        by log word-probability ratio (positive favours group_a)."""
        ...

    def coherence(self, n: int = 10, *, coherence_type: str = "u_mass", texts: "Corpus | Sequence[Sequence[str]] | None" = None) -> numpy.typing.NDArray[numpy.float64]: ...

    def transform(
        self,
        data: Corpus | Sequence[Sequence[str]],
        *,
        iters: int = 100,
        burn_in: int = 10,
        num_samples: int = 10,
        sample_interval: int = 5,
        seed: int | None = None,
        iterations: int | None = None,
    ) -> numpy.typing.NDArray[numpy.float64]:
        """Infer document-topic theta for new documents by collapsed Gibbs against
        the fitted group-averaged topic-word matrix. The group-specific word
        distributions are held fixed and averaged; no group covariate is needed for
        held-out documents. Shape (num_new_docs, num_topics); rows sum to 1.
        `iterations` is deprecated; use `iters` instead."""
        ...

    def save(self, path: str) -> None: ...
    @staticmethod
    def load(path: str) -> "SAGE": ...
    @property
    def doc_names(self) -> list[str]: ...
    @property
    def fit_history(self) -> list[tuple[int, float]]:
        """Per-iteration ``(iteration, objective)`` trace recorded every
        ``check_every`` sweeps during :meth:`fit` (empty when ``check_every=0``)."""
        ...
    @property
    def early_stopped(self) -> bool:
        """Alias of :attr:`converged` under the name that says what it
        means: True only if the fit early-stopped on ``convergence_tol``;
        False when the full ``iters`` ran (issue #755)."""
        ...
    @property
    def converged(self) -> bool:
        """True if fit early-stopped because the relative change in the objective
        fell below ``convergence_tol``; False when the full ``iters`` ran (the
        default, opt-in early stopping)."""
        ...
    def __repr__(self) -> str: ...


class LDA:
    """Sparse LDA topic model (MALLET's algorithm) implemented in Rust."""
    @property
    def settings(self) -> dict:
        """The constructor configuration as a JSON-serialisable dict,
        keyword-named to match ``__init__`` (issue #400)."""
        ...


    @property
    def seed(self) -> int:
        """The random seed the model was constructed with."""
        ...

    def __init__(
        self,
        num_topics: int,
        *,
        alpha_sum: float | None = None,
        beta: float = 0.01,
        optimize_interval: int = 50,
        burn_in: int = 200,
        seed: int = 13,
        num_threads: int = 1,
        sampler: str = "sparse",
        mh_steps: int = 2,
        use_symmetric_alpha: bool = False,
        init: str = "random",
    ) -> None:
        """Create an LDA model. alpha_sum defaults to num_topics if None.

        use_symmetric_alpha mirrors MALLET's --use-symmetric-alpha: when True,
        hyperparameter optimization learns only the alpha concentration and
        keeps every per-topic alpha equal, instead of learning an asymmetric
        per-topic prior (the default). The asymmetric-alpha update reproduces
        MALLET's Wallach/Minka fixed-point step (Dirichlet.learnParameters, one
        step, Gamma(1.001, 1.0) hyperprior) to numerical precision. The
        concentration updates for symmetric alpha and for beta iterate a
        corrected, convergent fixed point rather than MALLET's
        learnSymmetricConcentration, whose denominator accumulates across
        observation lengths and damps the estimate; beta optimization runs
        whenever optimize_interval > 0, as in MALLET.

        num_threads > 1 enables MALLET-style approximate parallel Gibbs
        sampling in fit() (faster on multicore; results differ from the exact
        single-threaded path but remain deterministic for a fixed
        num_threads + seed). num_threads=1 is the exact serial SparseLDA
        sampler: tbci faithfully ports MALLET's SparseLDA collapsed Gibbs (the
        s/r/q bucket decomposition) and is byte-deterministic for a fixed seed,
        but it is not byte-identical to the Java MALLET CLI, which draws from a
        different RNG stream.

        sampler selects the inference backend: "sparse" (default) is MALLET's
        SparseLDA collapsed Gibbs sampler; "lightlda" is the alias-table
        Metropolis-Hastings sampler of Yuan et al. (2015); "warp" is the
        cache-efficient two-pass MH sampler of Chen et al. (2016, WarpLDA),
        whose per-sweep cost is flat in K; "cvb0" is collapsed variational
        Bayes, zeroth-order (Asuncion et al. 2009) -- deterministic, non-MCMC
        inference that tends to give higher topic coherence at moderate-to-large
        K, at the cost of O(K)-per-token compute (slower, not faster). On speed,
        "warp" is flat in K while "sparse" grows with it, so warp overtakes sparse
        around K~=50 and wins by several-fold at large K (measured on poliblog:
        warp ~13 ms/sweep at every K; sparse 16 ms at K=10 rising to 28 ms at
        K=200). "sparse" remains the default because it is the exact collapsed-Gibbs
        posterior and records a convergence trace warp/cvb0 do not; the topic
        coherence of the two is close and seed- and K-dependent (in a 3-seed
        poliblog check warp was marginally ahead at K=10 and sparse at K=20, both
        within about one standard deviation), so it is not a robust reason to
        prefer one. Rules of thumb: "sparse" for the trace or the exact posterior;
        "warp" when per-sweep speed dominates
        (large K, or K>=~50 with the trace not needed); "cvb0" for the best
        coherence when fit time is not the constraint. CVB0 produces no MCMC theta
        draws (theta_draws is None).
        mh_steps is the number of MH proposals per token (lightlda only).

        init selects the initial token-topic assignment: "random" (default,
        MALLET-compatible) draws each token's topic uniformly; "spectral" seeds
        it from a deterministic anchor-word topic-word matrix (the same spectral
        recovery STM/CTM use). Spectral init does not speed convergence, but it
        improves topic coherence at larger K (roughly K >= 50; it is a wash at
        small K) and falls back to the random draw when the corpus is too small
        for anchor recovery. The default leaves tbci's same-seed determinism
        unchanged.
        """
        ...

    def fit(
        self,
        data: Corpus | Sequence[Sequence[str]],
        *,
        iters: int = 1000,
        num_samples: int = 5,
        sample_interval: int = 25,
        progress: Optional[object] = None,
        progress_interval: int = 50,
        keep_theta_draws: bool = True,
        num_theta_draws: int = 25,
        convergence_tol: float = 0.0,
        check_every: int = 10,
        num_threads: Optional[int] = None,
        turbo_merge_every: int = 1,
    ) -> "LDA":
        """Run Gibbs sampling to fit the model on data.

        With ``keep_theta_draws`` (default on), the last ``num_theta_draws``
        thinned MCMC theta snapshots are retained as :attr:`theta_draws` for
        ``composition_theta`` standard errors. Set ``keep_theta_draws=False`` to
        save memory (``num_theta_draws x num_docs x num_topics`` f32).

        ``check_every`` controls how often (in iterations) the log-likelihood is
        recorded in :attr:`fit_history`. Set ``check_every=0`` to disable tracing.
        ``convergence_tol > 0`` enables early stopping: training halts when the
        relative change in log-likelihood across two consecutive check points falls
        below ``convergence_tol``. The default (0.0) disables early stopping and
        reproduces the historical fit bit-for-bit.

        ``num_threads`` overrides the constructor's num_threads for this fit call
        only (None = use constructor value).

        ``turbo_merge_every`` (default 1, exact) is an opt-in approximate-speed
        knob for multi-threaded runs. With ``m > 1`` each worker runs ``m`` sweeps
        against its own counts before the shared topic-word table is reconciled,
        so the per-sweep merge -- the thread-scaling ceiling -- happens once per
        ``m`` sweeps instead of every sweep. Results differ from the exact path
        and are not bit-reproducible against it; ``m = 1`` (or single-threaded, or
        the lightlda/warp/cvb0 samplers) runs the exact per-sweep path unchanged.
        On a large wide-vocabulary corpus (30k docs, 30k vocabulary, K=400, 8
        threads), ``m = 3`` ran 1.55x faster for a 0.010 drop in c_npmi
        coherence. The win appears only when the merge dominates (large corpus,
        wide vocabulary, high K, many threads); on smaller corpora it does not
        help and can run slower. Recommended range when it helps: 3 to 4.
        """
        ...

    @property
    def topic_word(self) -> numpy.typing.NDArray[numpy.float64]:
        """phi matrix of shape (num_topics, num_words)."""
        ...

    @property
    def doc_topic(self) -> numpy.typing.NDArray[numpy.float64]:
        """theta matrix of shape (num_docs, num_topics); rows sum to 1."""
        ...

    @property
    def theta_draws(self) -> Optional[numpy.typing.NDArray[numpy.float32]]:
        """Thinned MCMC theta draws, shape (num_draws, num_docs, num_topics), or
        None when fit with keep_theta_draws=False. Real cross-sweep posterior
        samples that composition_theta prefers over the Dirichlet approximation."""
        ...

    @property
    def doc_lengths(self) -> list[int]:
        """Per-document token counts (length num_docs), in doc_topic row order.
        Lets composition_theta recover N_d without re-threading the Corpus."""
        ...

    @property
    def vocabulary(self) -> list[str]:
        """Vocabulary list; column order matches topic_word."""
        ...

    @property
    def doc_names(self) -> list[str]:
        """Document names; row order matches doc_topic."""
        ...

    @property
    def alpha(self) -> numpy.typing.NDArray[numpy.float64]:
        """Per-topic alpha (Dirichlet prior), shape (num_topics,)."""
        ...

    @property
    def beta(self) -> float:
        """Scalar beta hyperparameter."""
        ...

    @property
    def num_topics(self) -> int:
        """Number of topics (available before fit)."""
        ...
    @property
    def topic_names(self) -> list[str]: ...
    @topic_names.setter
    def topic_names(self, value: list[str]) -> None: ...

    @overload
    def top_words(
        self, n: int = ..., *, topic: int, weights: bool = ...
    ) -> list[str]: ...

    @overload
    def top_words(
        self, n: int = ..., *, topic: None = ..., weights: bool = ...
    ) -> list[list[str]]: ...

    def top_words(
        self, n: int = 10, *, topic: int | None = None, weights: bool = False
    ) -> list[str] | list[list[str]] | list[tuple[str, float]] | list[list[tuple[str, float]]]:
        """Return top n words for one or all topics. Bare word strings by
        default; pass weights=True for (word, probability) pairs."""
        ...

    def log_likelihood(self) -> float:
        """MALLET-formula model log-likelihood of the final sampler state (in-sample)."""
        ...

    @property
    def log_likelihood_history(self) -> list[tuple[int, float]]:
        """Per-iteration log-likelihood trace: list of (iteration, log_likelihood) pairs,
        recorded every ``check_every`` iterations. Empty when ``check_every=0``.
        Alias of fit_history for LDA."""
        ...

    @property
    def fit_history(self) -> list[tuple[int, float]]:
        """Per-iteration log-likelihood trace: list of (iteration, log_likelihood) pairs,
        recorded every ``check_every`` iterations. Empty when ``check_every=0``."""
        ...

    @property
    def early_stopped(self) -> bool:
        """Alias of :attr:`converged` under the name that says what it
        means: True only if the fit early-stopped on ``convergence_tol``;
        False when the full ``iters`` ran (issue #755)."""
        ...
    @property
    def converged(self) -> bool:
        """True if early stopping fired (``convergence_tol > 0`` and the relative
        change in log-likelihood fell below the tolerance). False by default."""
        ...

    def evaluate(
        self,
        data: Corpus | Sequence[Sequence[str]],
        *,
        num_particles: int = 10,
        seed: int | None = None,
    ) -> dict[str, Union[float, int]]:
        """Held-out evaluation via the Wallach (2009) left-to-right estimator.

        Returns a dict with `log_likelihood`, `perplexity`, `num_tokens`, `num_oov`.
        Out-of-vocabulary tokens (not seen in training) are dropped and counted.
        """
        ...

    def perplexity(
        self,
        data: Corpus | Sequence[Sequence[str]],
        *,
        num_particles: int = 10,
        seed: int | None = None,
    ) -> float:
        """Held-out perplexity (lower is better); convenience wrapper over evaluate()."""
        ...

    def coherence(self, n: int = 10, *, coherence_type: str = "u_mass", texts: "Corpus | Sequence[Sequence[str]] | None" = None) -> numpy.typing.NDArray[numpy.float64]:
        """UMass topic coherence per topic, shape (num_topics,). Higher (nearer 0) is better."""
        ...

    def diagnostics(self, n: int = 10) -> list[dict[str, Any]]:
        """Per-topic diagnostics (MALLET-style), one dict per topic.

        Keys: topic, tokens, coherence, exclusivity, effective_words,
        document_entropy, uniform_dist, corpus_dist, rank1_docs, alpha,
        top_words. Suitable for pandas.DataFrame(...).
        """
        ...

    def transform(
        self,
        data: Corpus | Sequence[Sequence[str]],
        *,
        iters: int = 100,
        burn_in: int = 10,
        num_samples: int = 10,
        sample_interval: int = 5,
        seed: int | None = None,
        iterations: int | None = None,
    ) -> numpy.typing.NDArray[numpy.float64]:
        """Infer document-topic distributions for new, unseen documents under
        the fitted model. Returns shape (num_new_docs, num_topics); rows sum to 1.
        `iterations` is deprecated; use `iters` instead."""
        ...

    def top_documents(self, topic: int, n: int = 10) -> list[tuple[str, float]]:
        """The n training documents most associated with `topic`, as
        (doc_name, weight) pairs sorted by descending theta."""
        ...

    @property
    def topic_divergence(self) -> numpy.typing.NDArray[numpy.float64]:
        """Pairwise Jensen-Shannon divergence between topic-word distributions,
        shape (num_topics, num_topics), base 2 in [0, 1]; 0 on the diagonal."""
        ...

    def similar_documents(self, doc: int, n: int = 10) -> list[tuple[str, float]]:
        """The n training documents most similar to document `doc` (by index),
        as (doc_name, divergence) pairs sorted by ascending JS divergence."""
        ...

    def save_topic_word(self, path: str) -> None:
        """Write topic-word matrix to a TSV file (topic, word, probability)."""
        ...

    def save_doc_topic(self, path: str) -> None:
        """Write doc-topic matrix to a TSV file (doc[, label], topic_0, ...)."""
        ...

    def save_state(self, path: str) -> None:
        """Write the token-level Gibbs state to a gzipped file in MALLET's
        --output-state format: a header, #alpha/#beta lines, then one row per
        token (doc source pos typeindex type topic) giving the final topic
        assignment of every token in the training corpus. Use it to feed custom
        visualizations (e.g. pyLDAvis) or corpus metrics."""
        ...

    @staticmethod
    def load_state(path: str) -> "LDA":
        """Reconstruct a fitted LDA from a MALLET-format Gibbs state file (the
        inverse of save_state; MALLET --input-state). The file may be gzipped or
        plain text. Vocabulary, documents, per-token topic assignments, and the
        #alpha/#beta hyperparameters are restored, so the model supports the
        read-only surface (topic_word, doc_topic, top_words, ...) and transform
        on new documents."""
        ...

    def save(self, path: str) -> None:
        """Persist the fitted model (topic-word state, hyperparameters, and the
        training corpus) to `path`. Reload with `LDA.load` to run `transform`
        inference later without retraining (MALLET --output-model)."""
        ...

    @staticmethod
    def load(path: str) -> "LDA":
        """Load a model written by `save`, ready for `transform` inference on new
        documents (MALLET --input-model / --inferencer-filename)."""
        ...

    def __repr__(self) -> str: ...


class Scholar:
    """SCHOLAR (Card, Tan & Smith 2018) with prior (prevalence) covariates. A
    ProdLDA/AVITM VAE whose document-topic prior mean is shifted by document
    metadata, ``mu_0 = W . covariates``: a covariate that co-occurs with a topic
    raises that topic's prevalence, the neural analog of STM/DMR prevalence
    covariates, learned jointly with the topics (not post-hoc). ``covariate_effects``
    is the fitted covariate-by-topic prevalence matrix. Covariates also enter the
    encoder. Built on tbci's ProdLDA backbone. Reference implementation:
    dallascard/scholar (Apache-2.0)."""
    @property
    def settings(self) -> dict:
        """The constructor configuration as a JSON-serialisable dict,
        keyword-named to match ``__init__`` (issue #400)."""
        ...


    @property
    def seed(self) -> int:
        """The random seed the model was constructed with."""
        ...

    def __init__(
        self,
        num_topics: int,
        *,
        covariates: object | None = None,
        covariate_names: list[str] | None = None,
        content: object | None = None,
        content_names: list[str] | None = None,
        interactions: bool = False,
        alpha: float = 1.0,
        hidden_size: int = 100,
        dropout: float = 0.2,
        batch_size: int = 200,
        lr: float = 0.002,
        l2_prior_reg: float = 0.0,
        l1_content_reg: float = 0.0,
        convergence_tol: float = 0.0,
        seed: int = 13,
    ) -> None:
        """``covariates`` (prevalence) and ``content`` (topic-covariate) numeric
        matrices may be given here or at fit(). ``interactions`` adds topic-covariate
        interaction deviations; ``l2_prior_reg``/``l1_content_reg`` regularize the
        covariate/content weights."""
        ...
    def fit(
        self,
        data: Corpus | Sequence[Sequence[str]],
        *,
        covariates: object | None = None,
        labels: object | None = None,
        content: object | None = None,
        iters: int | None = None,
        convergence_tol: Optional[float] = None,
        progress: Callable[[int, int, dict], object] | None = None,
    ) -> "Scholar":
        """Fit on a Corpus or list of token lists with prior ``covariates``, supervised
        ``labels`` (str/int, one per document), and/or topic-covariate ``content``. At
        least one of covariates, labels, or content must be given."""
        ...
    @property
    def num_topics(self) -> int: ...
    @property
    def topic_word(self) -> numpy.typing.NDArray[numpy.float64]: ...
    @property
    def doc_topic(self) -> numpy.typing.NDArray[numpy.float64]: ...
    @property
    def covariate_effects(self) -> numpy.typing.NDArray[numpy.float64]:
        """Covariate-by-topic prevalence effects, shape (n_covars, num_topics)."""
        ...
    @property
    def covariate_names(self) -> list[str]: ...
    @property
    def content_effects(self) -> numpy.typing.NDArray[numpy.float64]:
        """Content (topic-covariate) word deviations, shape (n_content, vocab)."""
        ...
    @property
    def content_names(self) -> list[str]: ...
    @property
    def classes(self) -> list[str]:
        """Sorted class labels (predict_proba column order); empty if fit without labels."""
        ...
    @property
    def model_family(self) -> str: ...
    @property
    def bound(self) -> float: ...
    @property
    def bound_history(self) -> list[float]: ...
    @property
    def early_stopped(self) -> bool:
        """Alias of :attr:`converged` under the name that says what it
        means: True only if the fit early-stopped on ``convergence_tol``;
        False when the full ``iters`` ran (issue #755)."""
        ...
    @property
    def converged(self) -> bool: ...
    @property
    def fit_history(self) -> list[tuple[int, float]]: ...
    @property
    def epochs_run(self) -> int: ...
    @property
    def topic_names(self) -> list[str]: ...
    @topic_names.setter
    def topic_names(self, value: list[str]) -> None: ...
    @property
    def vocabulary(self) -> list[str]: ...
    @property
    def doc_names(self) -> list[str]: ...
    def top_words(
        self, n: int = 10, *, topic: int | None = None, weights: bool = False
    ) -> list[str] | list[list[str]] | list[tuple[str, float]] | list[list[tuple[str, float]]]: ...
    def coherence(self, n: int = 10, *, coherence_type: str = "u_mass", texts: "Corpus | Sequence[Sequence[str]] | None" = None) -> numpy.typing.NDArray[numpy.float64]: ...
    def transform(
        self,
        data: Corpus | Sequence[Sequence[str]],
        covariates: object | None = None,
        content: object | None = None,
    ) -> numpy.typing.NDArray[numpy.float64]: ...
    def predict_proba(
        self,
        data: Corpus | Sequence[Sequence[str]],
        covariates: object | None = None,
        content: object | None = None,
    ) -> numpy.typing.NDArray[numpy.float64]:
        """Class probabilities (num_docs, n_classes), columns in `classes` order.
        Requires a label-trained model."""
        ...
    def predict(
        self,
        data: Corpus | Sequence[Sequence[str]],
        covariates: object | None = None,
        content: object | None = None,
    ) -> list[str]:
        """Predicted class label per document. Requires a label-trained model."""
        ...
    def save(self, path: str) -> None: ...
    @staticmethod
    def load(path: str) -> Scholar: ...
    def __repr__(self) -> str: ...


class TopicsOverTime:
    """TopicsOverTime (ToT; Wang & McCallum, "Topics over Time: A Non-Markov
    Continuous-Time Model of Topical Trends," KDD 2006). LDA with a per-topic Beta
    density over each document's (normalized) timestamp: a topic carries both a word
    distribution and a temporal profile, and the timestamp influences topic assignment
    jointly with the words. Collapsed Gibbs (LDA conditional times a per-topic Beta
    time-likelihood, computed in log space); the per-topic Beta parameters are estimated
    by method of moments from the timestamps of each topic's assigned tokens, once per
    sweep. Unlike DTM/DETM (discrete time slices, drifting vocabulary), the topic
    vocabulary is fixed and time is continuous — this is descriptive continuous-time
    prevalence. No single maintained reference library; validated by planted
    continuous-time recovery and a numerical Beta reference."""
    @property
    def settings(self) -> dict:
        """The constructor configuration as a JSON-serialisable dict (issue #400)."""
        ...
    @property
    def seed(self) -> int: ...
    def __init__(
        self,
        num_topics: int,
        *,
        alpha: float | None = None,
        beta: float = 0.1,
        seed: int = 13,
    ) -> None:
        """num_topics is K. alpha is the symmetric doc-topic Dirichlet concentration
        (default 50/K, the paper's value); beta is the symmetric topic-word Dirichlet
        (default 0.1, the paper's value). seed is the RNG seed."""
        ...
    def fit(
        self,
        data: Sequence[Sequence[str]] | Corpus,
        times: Sequence[float] | None = None,
        *,
        timestamps: Sequence[float] | None = None,
        iters: int = 1000,
        progress: Callable[[int, int, dict], object] | None = None,
    ) -> "TopicsOverTime":
        """Fit on documents plus per-document numeric timestamps. times is the canonical
        argument (any numeric scale — year, decade, ordinal date, unix time); timestamps
        is an accepted alias (pass exactly one). Timestamps are min-max normalized to
        [0,1] internally; the original range is kept so peaks/means report in the input
        units. A constant-timestamp corpus reduces to LDA (the Beta collapses to uniform,
        with a warning). iters is the number of collapsed-Gibbs sweeps (default 1000)."""
        ...
    @property
    def num_topics(self) -> int: ...
    @property
    def topic_word(self) -> numpy.typing.NDArray[numpy.float64]:
        """(num_topics, vocab) topic-word matrix. Rows sum to 1."""
        ...
    @property
    def doc_topic(self) -> numpy.typing.NDArray[numpy.float64]:
        """(num_docs, num_topics) document-topic matrix, smoothed. Rows sum to 1."""
        ...
    @property
    def topic_time(self) -> numpy.typing.NDArray[numpy.float64]:
        """(num_topics, 2) per-topic Beta parameters (psi1, psi2) over normalized [0,1]
        time. Both psi>1: a single interior peak. Exactly one psi<1: a monotone
        rising/falling topic (peak at a boundary). Both psi<1: a U-shaped topic with mass
        at both ends and NO single peak (topic_time_peak is NaN). psi1=psi2=1 is the
        explicit uniform fallback for a topic with no usable temporal signal."""
        ...
    @property
    def topic_time_peak(self) -> numpy.typing.NDArray[numpy.float64]:
        """(num_topics,) per-topic peak time in the ORIGINAL timestamp units: the Beta
        mode where one exists (both psi>1), the earliest/latest date for a monotone
        (rising/falling) topic, and NaN for a U-shaped or uniform topic with no single
        peak. Prefer this over the mean for "when did this topic peak"."""
        ...
    @property
    def topic_time_mean(self) -> numpy.typing.NDArray[numpy.float64]:
        """(num_topics,) per-topic Beta mean psi1/(psi1+psi2) in the ORIGINAL timestamp
        units. Always defined (a uniform/no-signal topic falls back to the range
        midpoint). IMPORTANT: when topic_time_peak is NaN, this mean is NOT a peak — do
        not report it as when the topic peaked; inspect topic_time and the topic's
        document dates. For a skewed but single-peaked topic, prefer topic_time_peak."""
        ...
    @property
    def time_range(self) -> tuple[float, float]:
        """The (min, max) of the input timestamps, the range peaks/means report on."""
        ...
    @property
    def vocabulary(self) -> list[str]: ...
    @property
    def topic_names(self) -> list[str]: ...
    @topic_names.setter
    def topic_names(self, names: Sequence[str]) -> None: ...
    @property
    def doc_names(self) -> list[str]: ...
    @property
    def fit_history(self) -> list[tuple[int, float]]:
        """List of (iteration, held-in log-likelihood) pairs — column 0 is the sweep
        number, column 1 the log-likelihood — logged roughly every iters/25 sweeps
        (length ~25, not iters). converged is always False (Gibbs runs the full budget)."""
        ...
    @property
    def early_stopped(self) -> bool:
        """Alias of :attr:`converged` under the name that says what it
        means: True only if the fit early-stopped on ``convergence_tol``;
        False when the full ``iters`` ran (issue #755)."""
        ...
    @property
    def converged(self) -> bool: ...
    def top_words(
        self, n: int = 10, *, topic: int | None = None, weights: bool = False
    ) -> list | list[list]:
        """Top words per topic. Bare word strings by default; pass weights=True
        for (word, prob) pairs."""
        ...
    def coherence(self, n: int = 10, *, coherence_type: str = "u_mass", texts: "Corpus | Sequence[Sequence[str]] | None" = None) -> numpy.typing.NDArray[numpy.float64]:
        """Per-topic UMass coherence over the top n words, shape (num_topics,)."""
        ...
    def save(self, path: str) -> None: ...
    @staticmethod
    def load(path: str) -> TopicsOverTime: ...
    def __repr__(self) -> str: ...


class KeyATM:
    """Keyword-Assisted Topic Model (keyATM Base; Eshima, Imai & Sasaki 2024).
    Some topics carry a keyword list; a token in a keyword topic comes either from
    a distribution over only that topic's keywords or from its full distribution,
    anchoring keyword topics to their keywords. `num_topics` may exceed the number
    of keyword topics to add regular, no-keyword topics."""
    @property
    def settings(self) -> dict:
        """The constructor configuration as a JSON-serialisable dict,
        keyword-named to match ``__init__`` (issue #400)."""
        ...


    @property
    def seed(self) -> int:
        """The random seed the model was constructed with."""
        ...

    def __init__(
        self,
        keywords: dict[str, Sequence[str]],
        *,
        num_topics: int | None = None,
        alpha: float | None = None,
        beta: float = 0.01,
        beta_keyword: float = 0.1,
        gamma1: float = 1.0,
        gamma2: float = 1.0,
        seed: int = 13,
        estimate_alpha: bool = True,
        sampler: str = "sparse",
        num_threads: int = 1,
    ) -> None:
        """estimate_alpha (default True, matching R keyATM) slice-samples an
        asymmetric document-topic prior alpha each sweep. Set it False for a
        fixed symmetric alpha: a faster fit (it skips the dominant non-sweep
        cost) at the price of the R-matching asymmetric prior. The base model
        only; the covariate and dynamic models always learn their priors.

        sampler selects inference: "sparse" (default) is the collapsed-Gibbs
        sampler validated against R keyATM; "cvb0" is deterministic collapsed
        variational Bayes over the (topic, keyword-switch) states. CVB0 is an
        opt-in alternative for the base model only (it errors with covariates,
        timestamps, or a prior_offset) and does NOT preserve R-parity -- it is a
        different, deterministic estimator with no MCMC theta_draws, useful when
        you want reproducibility/quality over R-faithfulness.

        num_threads > 1 enables approximate parallel Gibbs (AD-LDA-style);
        can be overridden per-call in fit()."""
        ...
    @staticmethod
    def weighted_lda(
        num_topics: int,
        *,
        alpha: float = 0.1,
        beta: float = 0.01,
        seed: int = 13,
    ) -> "KeyATM":
        """keyATM's weightedLDA: a keyword-free model (no keyword topics) — plain
        LDA fit with keyATM's token weighting and estimated asymmetric alpha. Fit
        it like a KeyATM; keyword outputs (keyword_rate, pi_history) are empty."""
        ...
    def fit(
        self,
        data: Corpus | Sequence[Sequence[str]],
        *,
        iters: int = 1500,
        covariates: numpy.typing.NDArray[numpy.float64] | Sequence[Sequence[float]] | None = None,
        feature_names: list[str] | None = None,
        times: Sequence[float] | Sequence[str] | None = None,
        timestamps: Sequence[float] | Sequence[str] | None = None,
        num_states: int = 5,
        weights: str = "information-theory",
        num_threads: Optional[int] = None,
        optimize_interval: int = 50,
        burn_in: int = 200,
        prior_variance: float = 1.0,
        lbfgs_iters: int = 20,
        progress_interval: int = 0,
        prior_offset: Optional[float] = None,
        keep_theta_draws: bool = True,
        num_theta_draws: int = 25,
        convergence_tol: float = 0.0,
        report_interval: Optional[int] = None,
        turbo_alpha_stride: int = 1,
        progress: Any = None,
    ) -> "KeyATM":
        """Fit by collapsed Gibbs. Pass `covariates` (num_docs x F) for the
        covariate keyATM: the document-topic prior becomes a DMR,
        alpha_{d,k} = exp(x_d . lambda_k) (an intercept is prepended), and the
        learned lambda is exposed as `feature_effects`.

        Pass `timestamps` (one per document) for the dynamic keyATM: a Chib (1998)
        change-point HMM lets topic prevalence shift over `num_states` regimes.
        The smoothed path is exposed as `time_prevalence` (aligned with
        `time_labels`) and the per-segment regime as `time_state`. `timestamps`
        and `covariates` are mutually exclusive.

        `weights` is keyATM's token weighting: 'information-theory' (default,
        each token counts by its word's surprisal in bits), 'inv-freq', or
        'none' (unweighted). Weighting downweights frequent words and applies to
        every variant (base, covariate, dynamic).

        `num_threads` overrides the constructor's num_threads for this fit call
        only (None = use constructor value).

        The covariate model's lambda is re-estimated by L-BFGS:
        `optimize_interval` sweeps between updates, starting after `burn_in`
        sweeps, `lbfgs_iters` L-BFGS steps per update, under a Gaussian prior of
        variance `prior_variance` on lambda. `prior_offset` (an optional
        (num_docs, num_topics) array) adds a fixed per-document log-prior offset.
        These apply to the covariate variant only and are ignored otherwise.

        `keep_theta_draws` (default True) retains `num_theta_draws` thinned MCMC
        theta snapshots in `theta_draws` (the cross-sweep posterior samples
        `composition_theta` prefers over the Dirichlet approximation); set it
        False to save memory.

        `progress_interval` sets how often model_fit is recorded for
        `log_likelihood_history` (keyATM's model_fit / plot_modelfit): 0
        (default) records ~50 evenly spaced points across the run; a positive
        value records every that-many sweeps.

        `convergence_tol` (default 0.0, disabled) enables opt-in early stopping
        on the recorded model_fit trace: the Gibbs sweep stops once the relative
        change in the log-likelihood between two recorded points falls below the
        tolerance, setting `converged` to True (the relative-bound criterion R
        stm uses; 0.0 runs the full `iters`, the field convention for collapsed
        samplers). Applies to the base/covariate/dynamic Gibbs backends; ignored
        by the CVB0 backend, which keeps no trace.

        report_interval is a deprecated alias for progress_interval.

        turbo_alpha_stride (default 1, exact) is an opt-in approximate speedup
        for the base model's asymmetric-alpha slice sampler, the dominant
        non-sweep cost on large corpora. With a stride s > 1 the slice sampler
        evaluates its Dirichlet-multinomial data term over every s-th document
        (fixed stride in corpus order) and scales that sum up by s. This is not
        unbiased: the slice sampler then targets the subsampled posterior rather
        than the full-data one, and because the subset is deterministic the bias
        also depends on document order. It changes the estimated alpha (and
        therefore the fit), so it is off by default; use stride=1 for the exact
        alpha. It applies to the base model only (it errors with covariates or
        timestamps) and only when estimate_alpha is True."""
        ...
    @property
    def topic_word(self) -> numpy.typing.NDArray[numpy.float64]: ...
    @property
    def log_likelihood_history(self) -> list[tuple[int, float, float]]:
        """Convergence trace: (iteration, log_likelihood, perplexity) triples —
        the three columns of keyATM's model_fit / plot_modelfit. The
        log-likelihood is the collapsed marginal and perplexity is
        exp(-loglik / total_weighted_tokens), both on R keyATM's scale. Empty if
        tracing was disabled."""
        ...
    @property
    def alpha_history(self) -> list[tuple[int, list[float]]]:
        """Trace of the estimated document-topic prior alpha: (iteration, alpha)
        pairs (alpha length K) — keyATM's plot_alpha / values_iter$alpha_iter.
        Base model only; empty for covariate (traces lambda) and dynamic."""
        ...
    @property
    def pi_history(self) -> list[tuple[int, list[float]]]:
        """Trace of the per-topic keyword switch rate pi: (iteration, pi) pairs
        (pi length K, 0 for regular topics) — keyATM's plot_pi /
        values_iter$pi_iter. Empty for a keyword-free model."""
        ...
    @property
    def doc_topic(self) -> numpy.typing.NDArray[numpy.float64]: ...
    @property
    def theta_draws(self) -> Optional[numpy.typing.NDArray[numpy.float32]]:
        """Thinned MCMC theta draws, shape (num_draws, num_docs, num_topics), or
        None when fit with keep_theta_draws=False. Real cross-sweep posterior
        samples that composition_theta prefers over the Dirichlet approximation.
        Collected for the base, covariate, and dynamic variants."""
        ...
    @property
    def doc_lengths(self) -> list[int]:
        """Per-document token counts (length num_docs), in doc_topic row order."""
        ...
    @property
    def feature_effects(self) -> numpy.typing.NDArray[numpy.float64]:
        """Covariate model: learned lambda, shape (num_topics, F+1); column 0 is
        the intercept. These are the log-alpha regression coefficients
        (alpha_dk = exp(x_d . lambda_k)), NOT differences in topic proportions:
        the sign gives direction, but for the effect on the topic-share scale use
        tbci.effects.predicted_prevalence. lambda is MAP-estimated (not keyATM's
        per-sweep MCMC). Raises if fit without covariates."""
        ...
    @property
    def feature_effect_se(self) -> numpy.typing.NDArray[numpy.float64] | None:
        """Covariate model: standard errors of feature_effects (lambda), same
        shape and column order, on the original covariate scale. Asymptotic SE (a
        tbci construct), NOT keyATM's posterior SD: tbci MAP-estimates lambda,
        so the SE is the observed information of the penalized Dirichlet-multinomial
        in the standardized fit space mapped back by the standardization Jacobian
        (issue #316). Prefer predicted_prevalence for significance on the
        topic-proportion scale. NaN where the standardized lambda hit the +/-5
        bound. None when lambda was never optimized to a stationary point
        (optimize_interval past iters, burn_in>=iters, lbfgs_iters=0, or
        non-convergence), since the observed information is only a valid covariance
        at an optimum (#418). Raises if fit without covariates."""
        ...
    @property
    def feature_names(self) -> list[str]:
        """Covariate model: names for feature_effects columns ('intercept' first)."""
        ...
    @property
    def keyword_rate(self) -> numpy.typing.NDArray[numpy.float64]:
        """Per-topic keyword switch rate (0 for regular topics)."""
        ...
    @property
    def alpha(self) -> numpy.typing.NDArray[numpy.float64]:
        """The document-topic Dirichlet prior alpha, shape (num_topics,). Base model:
        the estimated asymmetric prior; covariate/dynamic models fall back to the
        symmetric base value."""
        ...
    @property
    def time_prevalence(self) -> numpy.typing.NDArray[numpy.float64]:
        """Dynamic model: smoothed topic prevalence per time segment, shape
        (T, num_topics), aligned with `time_labels`. This is the per-state
        normalized alpha (the learned Dirichlet prior mean per HMM state), not R
        keyATM's period-mean of the posterior theta; they track each other but are
        different estimators. Raises if fit without `timestamps`."""
        ...
    @property
    def time_state(self) -> list[int]:
        """Dynamic model: latent HMM regime of each time segment (length T).
        Empty for non-dynamic models."""
        ...
    @property
    def time_labels(self) -> list[str]:
        """Dynamic model: sorted distinct timestamp labels, one per time segment.
        Empty for non-dynamic models."""
        ...
    @property
    def transition_matrix(self) -> numpy.typing.NDArray[numpy.float64]:
        """Dynamic model: left-to-right state transition matrix, shape
        (num_states, num_states). Raises if fit without `timestamps`."""
        ...
    @property
    def num_topics(self) -> int: ...
    @property
    def topic_names(self) -> list[str]: ...
    @topic_names.setter
    def topic_names(self, value: list[str]) -> None: ...
    @property
    def vocabulary(self) -> list[str]: ...
    @property
    def doc_names(self) -> list[str]: ...
    def top_words(
        self, n: int = 10, *, topic: int | None = None, weights: bool = False
    ) -> list[str] | list[list[str]] | list[tuple[str, float]] | list[list[tuple[str, float]]]: ...
    def coherence(self, n: int = 10, *, coherence_type: str = "u_mass", texts: "Corpus | Sequence[Sequence[str]] | None" = None) -> numpy.typing.NDArray[numpy.float64]: ...
    def transform(
        self,
        data: Corpus | Sequence[Sequence[str]],
        *,
        iters: int = 100,
        burn_in: int = 10,
        num_samples: int = 10,
        sample_interval: int = 5,
        seed: int | None = None,
        iterations: int | None = None,
    ) -> numpy.typing.NDArray[numpy.float64]:
        """Infer document-topic theta for new documents by collapsed Gibbs against the
        fitted effective topic-word matrix. The effective P(w|topic) already marginalizes
        over the keyword switch; held-out inference does not re-estimate the switch for
        new tokens. Uses the estimated asymmetric alpha when available. Shape
        (num_new_docs, num_topics); rows sum to 1.
        `iterations` is deprecated; use `iters` instead."""
        ...
    def save(self, path: str) -> None: ...
    @staticmethod
    def load(path: str) -> "KeyATM": ...
    @property
    def fit_history(self) -> list[tuple[int, float]]:
        """Per-iteration log-likelihood trace: list of (iteration, log_likelihood) pairs."""
        ...
    @property
    def early_stopped(self) -> bool:
        """Alias of :attr:`converged` under the name that says what it
        means: True only if the fit early-stopped on ``convergence_tol``;
        False when the full ``iters`` ran (issue #755)."""
        ...
    @property
    def converged(self) -> bool:
        """True if the Gibbs run early-stopped because the relative change in the
        recorded model_fit log-likelihood fell below `convergence_tol`; False when
        the full `iters` ran (the default; always False for the CVB0 backend)."""
        ...
    def __repr__(self) -> str: ...

def fisher_z_batch(
    corr: numpy.typing.ArrayLike,
    n: int,
    queries: Sequence[tuple[int, int, Sequence[int]]],
) -> numpy.typing.NDArray[numpy.float64]:
    """Two-sided Fisher-z p-values for a batch of partial-correlation tests
    evaluated from one correlation matrix. Matches the pure NumPy branch of
    ``tbci.empirical.fisher_z_pvalues`` within floating-point tolerance."""
    ...


def pc_skeleton(
    corr: numpy.typing.ArrayLike,
    n: int,
    alpha: float,
    max_k: int,
    forbidden: Sequence[tuple[int, int]] = (),
    required: Sequence[tuple[int, int]] = (),
) -> tuple[numpy.typing.NDArray[numpy.int64], list[tuple[int, int, list[int]]]]:
    """PC-stable adjacency skeleton and separating sets computed in Rust.
    ``max_k`` is the largest conditioning-set size to test; ``forbidden`` and
    ``required`` are symmetric endpoint pairs. Returns the adjacency matrix
    and the list of ``(i, j, separating_set)`` tuples."""
    ...
