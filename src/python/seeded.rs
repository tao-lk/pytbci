//! Adapted PyO3 bindings.
use super::*;

#[derive(serde::Serialize, serde::Deserialize)]
struct SeededState {
    num_topics: usize,
    alpha: f64,
    beta: f64,
    weight: f64,
    seed: u64,
    fitted: bool,
    topic_names: Vec<String>,
    phi: Option<Arr2>,
    theta: Option<Arr2>,
    corpus: Option<corpus::Corpus>,
    #[serde(default)]
    log_likelihood_history: Vec<(usize, f64)>,
    #[serde(default)]
    converged: bool,
    // Seed metadata: persisted so load() restores the model faithfully.
    // seed_names / seed_words allow re-fit without re-supplying the keyword dict;
    // residual is the count of unseeded fallback topics.
    #[serde(default)]
    seed_names: Vec<String>,
    #[serde(default)]
    seed_words: Vec<Vec<String>>,
    #[serde(default)]
    residual: usize,
    // Seed-prior construction ("frequency" | "uniform"). An older save predates
    // this field and used the uniform fixed-mass scheme, so default to "uniform".
    #[serde(default = "seeded_prior_legacy_default")]
    seed_prior: String,
    // Seed-to-vocabulary matcher. Older saves predate these and used exact literal,
    // case-sensitive matching, so default to "fixed" / case-sensitive.
    #[serde(default = "seeded_match_legacy_default")]
    seed_match: String,
    #[serde(default)]
    case_insensitive: bool,
    // Sampler backend flags.
    #[serde(default)]
    warp: bool,
    #[serde(default)]
    cvb0: bool,
    // Thinned MCMC theta draws (num_draws, num_docs, num_topics), f32.
    #[serde(default)]
    theta_draws: Option<Arr3f32>,
}
fn seeded_prior_legacy_default() -> String {
    "uniform".to_string()
}
fn seeded_match_legacy_default() -> String {
    "fixed".to_string()
}
#[pyclass(module = "tbci")]
pub struct SeededLDA {
    seed_names: Vec<String>,
    seed_words: Vec<Vec<String>>,
    residual: usize,
    alpha: f64,
    beta: f64,
    weight: f64,
    // Seed-prior construction: "frequency" (the seededlda package default —
    // each seed word's pseudocount scales with its corpus frequency,
    // count·weight·100, tokens initialised at random) or "uniform" (every seed
    // word gets the same weight·100 mass, seed-word tokens anchored at init).
    seed_prior: String,
    // How seed patterns are matched to the vocabulary: "fixed" (exact, default),
    // "glob" (quanteda-style `*`/`?` wildcards), or "regex". `case_insensitive`
    // folds case in the match (quanteda's default is case-insensitive).
    seed_match: String,
    case_insensitive: bool,
    seed: u64,
    // WarpLDA cache-efficient sampler (seeded word phase) instead of the default
    // SparseLDA seeded sweep. Recommended for large K.
    warp: bool,
    // CVB0 deterministic collapsed-variational inference (seeded β).
    cvb0: bool,
    // Default worker count for the default sparse seeded-Gibbs fit. `1` is the
    // exact serial path; `>1` runs AD-LDA partition-and-merge (deterministic for a
    // fixed num_threads+seed). Ignored by the warp/cvb0 backends.
    num_threads: usize,
    fitted: bool,
    topic_names: Vec<String>,
    phi: Option<Array2<f64>>,
    theta: Option<Array2<f64>>,
    // Thinned MCMC θ snapshots (num_draws, num_docs, num_topics), f32; None when
    // keep_theta_draws=False. Feeds composition_theta's cross-sweep uncertainty.
    theta_draws: Option<Array3<f32>>,
    corpus: Option<corpus::Corpus>,
    log_likelihood_history: Vec<(usize, f64)>,
    converged: bool,
}

impl SeededLDA {
    fn require_fitted(&self) -> PyResult<()> {
        if self.fitted {
            Ok(())
        } else {
            Err(PyRuntimeError::new_err(
                "model is not fitted yet; call fit() first",
            ))
        }
    }
    fn num_topics_val(&self) -> usize {
        self.seed_names.len() + self.residual
    }
}

#[pymethods]
impl SeededLDA {
    /// The constructor configuration as a JSON-serialisable dict, keyword-named
    /// to match ``__init__`` (issue #400). The ``seed_words`` guidance is data,
    /// not a hyperparameter, so it is not reported here.
    #[getter]
    fn settings<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let d = PyDict::new_bound(py);
        d.set_item("residual", self.residual)?;
        d.set_item("alpha", self.alpha)?;
        d.set_item("beta", self.beta)?;
        d.set_item("weight", self.weight)?;
        d.set_item("seed_prior", &self.seed_prior)?;
        d.set_item("seed_match", &self.seed_match)?;
        d.set_item("case_insensitive", self.case_insensitive)?;
        d.set_item("seed", self.seed)?;
        let sampler = if self.warp {
            "warp"
        } else if self.cvb0 {
            "cvb0"
        } else {
            "sparse"
        };
        d.set_item("sampler", sampler)?;
        d.set_item("num_threads", self.num_threads)?;
        Ok(d)
    }

    /// The random seed the model was constructed with.
    #[getter]
    fn seed(&self) -> u64 {
        self.seed
    }

    /// Create an unfitted model. `seed_words` is ``{topic_name: [words]}``;
    /// `residual` adds that many extra unseeded topics. `weight` (default 0.01,
    /// matching the seededlda package) scales the seed prior. `alpha` (default
    /// 0.5) is the per-topic Dirichlet and `beta` (default 0.1) the base
    /// topic-word smoothing — the seededlda package defaults.
    ///
    /// `seed_prior` chooses how each seed word's prior pseudocount is built:
    /// ``"frequency"`` (default) reproduces the seededlda package —
    /// pseudocount = corpus-frequency(word) · weight · 100, and tokens are
    /// initialised at random. ``"uniform"`` is topica's original scheme — every
    /// seed word gets the same weight · 100 pseudocount and seed-word tokens are
    /// anchored to their seed topic at initialisation.
    ///
    /// `sampler` selects the inference backend: ``"sparse"`` (default), ``"warp"``
    /// (WarpLDA), or ``"cvb0"`` (deterministic collapsed variational Bayes).
    /// `num_threads` ``>1`` runs the default sparse backend as MALLET-style
    /// approximate-parallel (AD-LDA) seeded Gibbs (partition documents, sample
    /// against per-worker count copies, merge; deterministic for a fixed
    /// `num_threads`+`seed`); ``1`` is the exact serial path. It is ignored by the
    /// warp/cvb0 backends. `fit(num_threads=)` overrides it per call.
    ///
    /// `seed_match` chooses how each seed pattern is matched to the vocabulary:
    /// ``"fixed"`` (default) is exact literal equality; ``"glob"`` reads `*`/`?`
    /// wildcards anchored to the whole token (e.g. ``"tax*"`` seeds tax, taxes,
    /// taxation); ``"regex"`` matches a regular expression anywhere in the token.
    /// These mirror quanteda's dictionary ``valuetype``, the matcher the seededlda
    /// package uses; an expanding pattern seeds every matched word (each once).
    /// `case_insensitive` (default False) folds case in the match — set it True
    /// with ``seed_match="glob"`` to reproduce quanteda's dictionary defaults.
    /// The ``"regex"`` dialect is Rust's linear-time `regex` crate, not R's
    /// ICU/stringi: common syntax (alternation, anchors, classes) matches
    /// identically, but backreferences and lookaround are unsupported.
    #[new]
    #[pyo3(signature = (seed_words, *, residual=0, alpha=0.5, beta=0.1, weight=0.01, seed=13,
                        seed_prior="frequency", sampler="sparse", seed_match="fixed",
                        case_insensitive=false, num_threads=1))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        seed_words: &Bound<'_, PyDict>,
        residual: usize,
        alpha: f64,
        beta: f64,
        weight: f64,
        seed: u64,
        seed_prior: &str,
        sampler: &str,
        seed_match: &str,
        case_insensitive: bool,
        num_threads: usize,
    ) -> PyResult<Self> {
        let (names, words) = parse_seed_dict(seed_words)?;
        if !finite_pos(alpha) || !finite_pos(beta) {
            return Err(PyValueError::new_err("alpha and beta must be > 0"));
        }
        // Validate seed_match up front so a typo fails at construction, not fit.
        SeedMatch::parse(seed_match)?;
        // `weight` scales the seed pseudocount; an unvalidated value silently
        // corrupted the fit — a negative weight yields negative topic-word
        // probabilities and NaN/inf yield non-finite ones. The seededlda package
        // restricts it to [0, 1], which topica claims to match (#456).
        if !weight.is_finite() || !(0.0..=1.0).contains(&weight) {
            return Err(PyValueError::new_err(
                "weight must be finite and in [0, 1] (as in the seededlda package)",
            ));
        }
        if !matches!(seed_prior, "frequency" | "uniform") {
            return Err(PyValueError::new_err(format!(
                "seed_prior must be \"frequency\" or \"uniform\", got {seed_prior:?}"
            )));
        }
        if names.len() + residual < 2 {
            return Err(PyValueError::new_err(
                "need at least 2 topics (seeded + residual)",
            ));
        }
        let (warp, cvb0) = match sampler {
            "sparse" => (false, false),
            "warp" | "warplda" => (true, false),
            "cvb0" | "cvb" => (false, true),
            other => {
                return Err(PyValueError::new_err(format!(
                    "unknown sampler {other:?}; expected \"sparse\", \"warp\", or \"cvb0\""
                )))
            }
        };
        Ok(SeededLDA {
            seed_names: names,
            seed_words: words,
            residual,
            alpha,
            beta,
            weight,
            seed_prior: seed_prior.to_string(),
            seed_match: seed_match.to_string(),
            case_insensitive,
            seed,
            warp,
            cvb0,
            num_threads: num_threads.max(1),
            fitted: false,
            topic_names: Vec::new(),
            phi: None,
            theta: None,
            theta_draws: None,
            corpus: None,
            log_likelihood_history: Vec::new(),
            converged: false,
        })
    }

    /// Fit by collapsed Gibbs for `iters` sweeps. Seeded topics come first (in
    /// the order given), then the residual topics.
    ///
    /// `doc_topic_prior` (optional, `(num_docs, num_topics)`) supplies a
    /// per-document asymmetric Dirichlet prior `α_{d,k}` that replaces the
    /// symmetric `alpha`, biasing each document's topic mixture toward chosen
    /// topics (e.g. from a document embedding). It is a prior, so the sampler
    /// can still move a document away from it.
    ///
    /// `convergence_tol` (default 0.0, disabled) enables early stopping: after
    /// each `check_every` sweeps the relative change in the log-likelihood is
    /// compared; if it falls below `convergence_tol` the loop stops and
    /// :attr:`converged` is set to ``True``. When 0 (default), the full `iters`
    /// run exactly as before.
    /// `keep_theta_draws` (default True) retains `num_theta_draws` thinned MCMC θ
    /// snapshots in `theta_draws`, the cross-sweep posterior samples
    /// `composition_theta` prefers over the Dirichlet approximation; set it False to
    /// save memory.
    /// `num_threads` overrides the constructor's worker count for this fit only
    /// (`None` = constructor value); `>1` runs the sparse seeded-Gibbs sweep as
    /// approximate-parallel AD-LDA (deterministic for a fixed `num_threads`+`seed`),
    /// `1` is the exact serial path, and it is ignored by the warp/cvb0 backends.
    /// `progress` is an optional `(iteration, total, info)` callback for a live
    /// progress bar (see `tbci.progress`); omitted, a bar shows in an interactive terminal.
    #[pyo3(signature = (data, *, iters=2000, doc_topic_prior=None,
                        keep_theta_draws=true, num_theta_draws=25,
                        convergence_tol=0.0_f64, check_every=10_usize, num_threads=None,
                        progress=None))]
    fn fit(
        mut slf: PyRefMut<'_, Self>,
        py: Python<'_>,
        data: &Bound<'_, PyAny>,
        iters: usize,
        doc_topic_prior: Option<&Bound<'_, PyAny>>,
        keep_theta_draws: bool,
        num_theta_draws: usize,
        convergence_tol: f64,
        check_every: usize,
        num_threads: Option<usize>,
        progress: Option<PyObject>,
    ) -> PyResult<Py<Self>> {
        ensure_finite_nonneg("convergence_tol", convergence_tol)?;
        // num_threads: fit()-level value overrides the constructor default; the
        // sparse seeded-Gibbs sweep runs AD-LDA partition-and-merge when >1.
        let num_threads = num_threads.unwrap_or(slf.num_threads).max(1);
        let corpus: corpus::Corpus = if let Ok(c) = data.extract::<Corpus>() {
            c.inner
        } else {
            let docs: Vec<Vec<String>> = data.extract().map_err(|_| {
                PyValueError::new_err("fit() expects a Corpus or a list of token lists")
            })?;
            build_corpus_from_docs(
                docs,
                None,
                None,
                std::collections::HashSet::new(),
                1,
                1.0,
                0,
                0,
            )?
            .0
        };
        if corpus.num_docs() == 0 {
            return Err(PyValueError::new_err("corpus contains no documents"));
        }
        let num_topics = slf.num_topics_val();
        let num_types = corpus.num_types();
        let seed_match = SeedMatch::parse(&slf.seed_match)?;
        let seeds = seed_word_ids(
            &slf.seed_words,
            &corpus.id_to_word,
            num_topics,
            seed_match,
            slf.case_insensitive,
        )?;
        let (alpha, beta) = (slf.alpha, slf.beta);

        // Build the per-(topic, seed word) prior mass, aligned to `seeds`.
        //   "frequency" (seededlda package): mass = corpus_freq(word) · weight · 100
        //                (the `seededlda::tfm` construction), tokens init at random.
        //   "uniform":   mass = weight · 100 for every seed word, tokens anchored.
        // weight == 0 means no seed matrix (plain LDA) and, like the reference,
        // an unbiased random initialisation.
        let freq_scaled = slf.seed_prior == "frequency";
        let word_freq: Vec<f64> = if freq_scaled {
            let mut f = vec![0.0f64; num_types];
            for doc in &corpus.docs {
                for &w in doc {
                    f[w as usize] += 1.0;
                }
            }
            f
        } else {
            Vec::new()
        };
        let seed_masses: Vec<Vec<f64>> = seeds
            .iter()
            .map(|topic_seeds| {
                topic_seeds
                    .iter()
                    .map(|&w| {
                        let base = if freq_scaled { word_freq[w] } else { 1.0 };
                        base * slf.weight * 100.0
                    })
                    .collect()
            })
            .collect();
        // The frequency scheme (the seededlda package) always initialises at
        // random; the uniform scheme anchors seed tokens at init even when
        // weight == 0 (topica's original behaviour). weight == 0 already zeroes
        // every mass, so a frequency fit with weight == 0 is plain random LDA.
        let random_init = freq_scaled;

        let doc_alpha: Option<Vec<Vec<f64>>> = match doc_topic_prior {
            Some(p) => {
                let rows = parse_features(p)?;
                if rows.len() != corpus.num_docs() {
                    return Err(PyValueError::new_err(format!(
                        "doc_topic_prior has {} rows but corpus has {} documents",
                        rows.len(),
                        corpus.num_docs()
                    )));
                }
                if rows.iter().any(|r| r.len() != num_topics) {
                    return Err(PyValueError::new_err(
                        "each doc_topic_prior row must have num_topics entries",
                    ));
                }
                // `a <= 0.0` is false for NaN and +inf, so a non-finite prior would
                // slip through and contaminate sampling/output. Require finite and
                // positive (#456, same non-finite class as #472/#473).
                if rows.iter().any(|r| r.iter().any(|&a| !finite_pos(a))) {
                    return Err(PyValueError::new_err(
                        "doc_topic_prior entries must be finite and > 0",
                    ));
                }
                Some(rows)
            }
            None => None,
        };

        let check_every = if check_every == 0 {
            0
        } else if convergence_tol > 0.0 {
            check_every.max(1)
        } else {
            check_every
        };
        let draws_opts = keyatm::ThetaDrawOpts::new(keep_theta_draws, num_theta_draws, iters);
        warn_theta_draw_memory(
            py,
            keep_theta_draws,
            num_theta_draws,
            corpus.num_docs(),
            num_topics,
        )?;
        let mut rng = Pcg64Mcg::seed_from_u64(slf.seed);

        if slf.cvb0 {
            // CVB0 seeded path: deterministic, asymmetric β via set_seeds. The
            // per-document prior is not threaded through CVB0's θ output yet.
            if doc_alpha.is_some() {
                return Err(PyValueError::new_err(
                    "sampler=\"cvb0\" does not support doc_topic_prior yet; use sampler=\"sparse\"",
                ));
            }
            let (phi_tw, theta_dk, corpus) = py.allow_threads(move || {
                let alpha0 = vec![alpha; num_topics];
                let mut cv = cvb0::Cvb0::new(&corpus, num_topics, &alpha0, beta, &mut rng);
                cv.set_seeds(&seeds, &seed_masses);
                for _ in 0..iters {
                    cv.sweep();
                }
                (cv.topic_word(), cv.doc_topic(), corpus)
            });
            slf.phi = Some(vecs_to_arr2(&phi_tw));
            slf.theta = Some(vecs_to_arr2(&theta_dk));
            slf.theta_draws = None;
            let mut names = slf.seed_names.clone();
            for i in 0..slf.residual {
                names.push(format!("residual_{}", i + 1));
            }
            slf.topic_names = names;
            slf.corpus = Some(corpus);
            slf.log_likelihood_history = Vec::new();
            slf.converged = false;
            slf.fitted = true;
            return Ok(slf.into());
        }

        if slf.warp {
            // WarpLDA seeded path. The per-document prior (doc_topic_prior) is not
            // yet wired through the warp θ output, so require the symmetric case.
            if doc_alpha.is_some() {
                return Err(PyValueError::new_err(
                    "sampler=\"warp\" does not support doc_topic_prior yet; use sampler=\"sparse\"",
                ));
            }
            let num_docs = corpus.num_docs();
            let (phi_tw, theta_dk, theta_draw_buf, corpus) = py.allow_threads(move || {
                let alpha0 = vec![alpha; num_topics];
                let mut ws = warplda::WarpLda::new(&corpus, num_topics, &alpha0, beta, &mut rng);
                ws.set_seeds(&seeds, &seed_masses);
                let mut theta_draw_buf: Vec<Vec<Vec<f32>>> = Vec::new();
                for iter in 1..=iters {
                    ws.sweep(&corpus, &mut rng);
                    if draws_opts.thin > 0 && iter % draws_opts.thin == 0 {
                        let mut tmp = vec![vec![0.0f64; num_topics]; num_docs];
                        ws.theta_into(&corpus, &mut tmp);
                        let snap = tmp
                            .iter()
                            .map(|r| r.iter().map(|&v| v as f32).collect())
                            .collect();
                        push_capped(&mut theta_draw_buf, snap, draws_opts.cap);
                    }
                }
                let phi_tw = ws.topic_word();
                let mut theta_dk = vec![vec![0.0f64; num_topics]; num_docs];
                ws.theta_into(&corpus, &mut theta_dk);
                (phi_tw, theta_dk, theta_draw_buf, corpus)
            });
            slf.phi = Some(vecs_to_arr2(&phi_tw));
            slf.theta = Some(vecs_to_arr2(&theta_dk));
            slf.theta_draws = draws_to_array3(&theta_draw_buf, num_docs, num_topics, None);
            let mut names = slf.seed_names.clone();
            for i in 0..slf.residual {
                names.push(format!("residual_{}", i + 1));
            }
            slf.topic_names = names;
            slf.corpus = Some(corpus);
            slf.log_likelihood_history = Vec::new();
            slf.converged = false;
            slf.fitted = true;
            return Ok(slf.into());
        }

        let progress = resolve_progress(py, progress, "SeededLDA")?;
        let (model, ll_history, converged, corpus) = py.allow_threads(move || {
            let mut on_progress = on_progress_ll(&progress);
            let (m, ll, conv) = crate::seeded::fit_seeded_lda(
                &corpus.docs,
                num_types,
                num_topics,
                &seeds,
                alpha,
                beta,
                &seed_masses,
                random_init,
                doc_alpha,
                iters,
                draws_opts,
                convergence_tol,
                check_every,
                num_threads,
                &mut on_progress,
                &mut rng,
            );
            (m, ll, conv, corpus)
        });
        reraise_if_interrupted(py)?;
        slf.phi = Some(vecs_to_arr2(&model.topic_word_all()));
        slf.theta = Some(vecs_to_arr2(&model.doc_topic()));
        slf.theta_draws = draws_to_array3(&model.theta_draws, corpus.num_docs(), num_topics, None);
        let mut names = slf.seed_names.clone();
        for i in 0..slf.residual {
            names.push(format!("residual_{}", i + 1));
        }
        slf.topic_names = names;
        slf.corpus = Some(corpus);
        slf.log_likelihood_history = ll_history;
        slf.converged = converged;
        slf.fitted = true;
        Ok(slf.into())
    }

    #[getter]
    fn topic_word<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        self.require_fitted()?;
        Ok(self.phi.as_ref().unwrap().to_pyarray_bound(py))
    }
    #[getter]
    fn doc_topic<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        self.require_fitted()?;
        Ok(self.theta.as_ref().unwrap().to_pyarray_bound(py))
    }
    /// Thinned MCMC θ draws, shape ``(num_draws, num_docs, num_topics)``, or
    /// ``None`` when fit with ``keep_theta_draws=False``. Real cross-sweep
    /// posterior samples that :func:`topica.composition_theta` prefers over the
    /// within-document Dirichlet approximation.
    #[getter]
    fn theta_draws<'py>(&self, py: Python<'py>) -> Option<Bound<'py, PyArray3<f32>>> {
        self.theta_draws.as_ref().map(|a| a.to_pyarray_bound(py))
    }
    /// Per-document token counts (length D), in ``doc_topic`` row order, so
    /// ``composition_theta`` can recover N_d without re-threading the Corpus.
    #[getter]
    fn doc_lengths(&self) -> PyResult<Vec<usize>> {
        self.require_fitted()?;
        Ok(self
            .corpus
            .as_ref()
            .map(|c| c.docs.iter().map(|d| d.len()).collect())
            .unwrap_or_default())
    }
    #[getter]
    fn num_topics(&self) -> usize {
        self.num_topics_val()
    }
    /// Per-iteration log-likelihood trace: ``(iteration, log_likelihood)`` pairs
    /// recorded every ``check_every`` sweeps during :meth:`fit`. The value is the
    /// MALLET-formula collapsed marginal log P(w, z) (negative; rises during
    /// burn-in, then fluctuates around a plateau), the same quantity LDA reports.
    /// Non-empty after fitting.
    #[getter]
    fn log_likelihood_history(&self) -> PyResult<Vec<(usize, f64)>> {
        self.require_fitted()?;
        Ok(self.log_likelihood_history.clone())
    }
    /// Uniform convergence trace: ``(iteration, log_likelihood)`` pairs. Equivalent
    /// to :attr:`log_likelihood_history` (kept for the cross-model shared surface).
    #[getter]
    fn fit_history(&self) -> PyResult<Vec<(usize, f64)>> {
        self.require_fitted()?;
        Ok(self.log_likelihood_history.clone())
    }
    /// ``True`` if the convergence criterion was met (``convergence_tol > 0``);
    /// ``False`` if the full ``iters`` ran.
    /// :func:`topica.stop_reason` turns this flag into a plain-language summary of
    /// why the fit stopped (tolerance met, ``iters`` cap hit, or no early-stop
    /// criterion for this model).
    #[getter]
    fn converged(&self) -> PyResult<bool> {
        self.require_fitted()?;
        Ok(self.converged)
    }
    /// Alias of :attr:`converged` under the name that says what the flag means:
    /// True only if the fit early-stopped on `convergence_tol`; False when the
    /// full `iters` ran. `converged` is kept as an alias (issue #755).
    /// :func:`topica.stop_reason` turns this flag into a plain-language summary of
    /// why the fit stopped (tolerance met, ``iters`` cap hit, or no early-stop
    /// criterion for this model).
    #[getter]
    fn early_stopped(&self) -> PyResult<bool> {
        self.require_fitted()?;
        Ok(self.converged)
    }
    /// MALLET-formula collapsed marginal log-likelihood of the fitted model: the
    /// final recorded trace value (the log-likelihood at the last checkpoint, which
    /// is the final sweep when ``check_every`` divides ``iters``). Raises if no
    /// trace was recorded (``check_every=0``).
    fn log_likelihood(&self) -> PyResult<f64> {
        self.require_fitted()?;
        self.log_likelihood_history
            .last()
            .map(|&(_, ll)| ll)
            .ok_or_else(|| {
                PyRuntimeError::new_err("no log-likelihood was recorded (fit with check_every > 0)")
            })
    }
    /// The symmetric document-topic Dirichlet prior α, broadcast to
    /// ``(num_topics,)``. Marks SeededLDA as a Dirichlet model for
    /// :func:`topica.effects.composition_theta`.
    #[getter]
    fn alpha<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<f64>>> {
        self.require_fitted()?;
        Ok(Array1::from(vec![self.alpha; self.num_topics_val()]).to_pyarray_bound(py))
    }
    /// The seed pseudocount matrix `m_{k,w}` actually applied at fit, shape
    /// ``(num_topics, vocab_size)`` aligned to :attr:`vocabulary` and the topic
    /// order of :attr:`topic_names`. Under ``seed_prior="frequency"`` this
    /// reproduces the seededlda package's ``tfm`` matrix
    /// (corpus-frequency(word) × weight × 100); under ``"uniform"`` each seed
    /// word's entry is ``weight × 100``. Residual/unseeded topics are all-zero
    /// rows. Recomputed from the fitted corpus and seed configuration.
    #[getter]
    fn seed_prior_matrix<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        self.require_fitted()?;
        let corpus = self.corpus.as_ref().unwrap();
        let num_types = corpus.num_types();
        let num_topics = self.num_topics_val();
        let freq_scaled = self.seed_prior == "frequency";
        let mut word_freq = vec![0.0f64; num_types];
        if freq_scaled {
            for doc in &corpus.docs {
                for &w in doc {
                    word_freq[w as usize] += 1.0;
                }
            }
        }
        // Expand the seed patterns exactly as fit() does (fixed/glob/regex), so the
        // reported mass matches what was applied — not just literal matches (#456).
        let seed_match = SeedMatch::parse(&self.seed_match)?;
        let seeds = seed_word_ids(
            &self.seed_words,
            &corpus.id_to_word,
            num_topics,
            seed_match,
            self.case_insensitive,
        )?;
        let mut m = Array2::<f64>::zeros((num_topics, num_types));
        for (k, ids) in seeds.iter().enumerate() {
            for &wid in ids {
                let base = if freq_scaled { word_freq[wid] } else { 1.0 };
                m[[k, wid]] = base * self.weight * 100.0;
            }
        }
        Ok(m.to_pyarray_bound(py))
    }
    /// The topic labels: the seed names you gave, then ``residual_1`` … for any
    /// unseeded topics. Settable after fit; length must equal ``num_topics``.
    #[getter]
    fn topic_names(&self) -> PyResult<Vec<String>> {
        self.require_fitted()?;
        Ok(self.topic_names.clone())
    }
    #[setter]
    fn set_topic_names(&mut self, names: Vec<String>) -> PyResult<()> {
        let k = self.num_topics_val();
        if names.len() != k {
            return Err(PyValueError::new_err(format!(
                "topic_names must have length {} (got {})",
                k,
                names.len()
            )));
        }
        self.topic_names = names;
        Ok(())
    }
    #[getter]
    fn vocabulary(&self) -> PyResult<Vec<String>> {
        self.require_fitted()?;
        Ok(self.corpus.as_ref().unwrap().id_to_word.clone())
    }
    #[getter]
    fn doc_names(&self) -> PyResult<Vec<String>> {
        self.require_fitted()?;
        Ok(self.corpus.as_ref().unwrap().doc_names.clone())
    }

    /// Top `n` words per topic. Pass ``weights=True`` for ``(word, probability)`` pairs.
    ///
    /// Returns a list of `n`-length lists (one per topic), or — when `topic`
    /// is given — just that topic's list.
    #[pyo3(signature = (n=10, *, topic=None, weights=false))]
    fn top_words<'py>(
        &self,
        py: Python<'py>,
        n: usize,
        topic: Option<usize>,
        weights: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        self.require_fitted()?;
        topic_words_helper(
            py,
            self.phi.as_ref().unwrap(),
            &self.corpus.as_ref().unwrap().id_to_word,
            self.num_topics_val(),
            n,
            topic,
            weights,
        )
    }
    /// Per-topic topic coherence, shape ``(num_topics,)``, aligned to topic index.
    /// Scores each topic's top-``n`` words. ``coherence_type`` selects the measure
    /// (``"u_mass"`` default, or ``"c_v"`` / ``"c_uci"`` / ``"c_npmi"``); ``texts``
    /// supplies the reference corpus for the windowed measures (defaults to the
    /// training corpus). Higher is more coherent (``u_mass`` is <= 0, nearer 0 is
    /// better; ``c_v`` in [0, 1]). Compare topics within one fit, not across corpora.
    #[pyo3(signature = (n=TopN(10), *, coherence_type="u_mass".to_string(), texts=None))]
    fn coherence<'py>(
        &self,
        py: Python<'py>,
        n: TopN,
        coherence_type: String,
        texts: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let n = n.0;
        self.require_fitted()?;
        let tops = top_word_ids_phi(self.phi.as_ref().unwrap(), self.num_topics_val(), n);
        coherence_dispatch(
            py,
            self.corpus.as_ref().unwrap(),
            &tops,
            n,
            &coherence_type,
            texts,
        )
    }

    /// Save the fitted model to `path`. Reload with `SeededLDA.load`.
    fn save(&self, path: &str) -> PyResult<()> {
        self.require_fitted()?;
        write_state(
            path,
            MODEL_TAG_SEEDED,
            &SeededState {
                num_topics: self.num_topics_val(),
                alpha: self.alpha,
                beta: self.beta,
                weight: self.weight,
                seed: self.seed,
                fitted: self.fitted,
                topic_names: self.topic_names.clone(),
                phi: arr2_opt(&self.phi),
                theta: arr2_opt(&self.theta),
                corpus: self.corpus.clone(),
                log_likelihood_history: self.log_likelihood_history.clone(),
                converged: self.converged,
                seed_names: self.seed_names.clone(),
                seed_words: self.seed_words.clone(),
                residual: self.residual,
                seed_prior: self.seed_prior.clone(),
                seed_match: self.seed_match.clone(),
                case_insensitive: self.case_insensitive,
                warp: self.warp,
                cvb0: self.cvb0,
                theta_draws: arr3f32_opt(&self.theta_draws),
            },
        )
    }
    /// Load a model previously written by :meth:`save`.
    #[staticmethod]
    fn load(path: &str) -> PyResult<Self> {
        let s: SeededState = read_state(path, MODEL_TAG_SEEDED)?;
        // num_topics is the total topic count (seeded + residual); use it directly.
        Ok(SeededLDA {
            seed_names: s.seed_names,
            seed_words: s.seed_words,
            residual: s.residual,
            alpha: s.alpha,
            beta: s.beta,
            weight: s.weight,
            seed_prior: s.seed_prior,
            seed_match: s.seed_match,
            case_insensitive: s.case_insensitive,
            seed: s.seed,
            warp: s.warp,
            cvb0: s.cvb0,
            // num_threads is a runtime resource knob, not fitted state; a loaded
            // (already-fitted) model defaults to serial.
            num_threads: 1,
            fitted: s.fitted,
            topic_names: s.topic_names,
            phi: arr2_back(s.phi)?,
            theta: arr2_back(s.theta)?,
            theta_draws: arr3f32_back(s.theta_draws)?,
            corpus: s.corpus,
            log_likelihood_history: s.log_likelihood_history,
            converged: s.converged,
        })
    }

    /// Infer document-topic distributions for new, unseen documents under the
    /// fitted model (sklearn-style ``transform``). Holds the fitted topic-word
    /// distributions fixed and runs collapsed Gibbs to infer θ for each
    /// document. Returns shape ``(num_new_docs, num_topics)`` with rows
    /// summing to 1.
    ///
    /// **Approximation:** the seed-word boost is baked into the fitted
    /// topic-word matrix. New documents infer θ under those distributions
    /// without re-estimating the seed prior.
    ///
    /// The collapsed-Gibbs controls are per-document: `iters` sweeps each new
    /// document, discarding the first `burn_in`, then averaging `num_samples` θ
    /// snapshots taken `sample_interval` sweeps apart; `seed` seeds the inference
    /// RNG. `iterations` is a deprecated alias for `iters`.
    #[pyo3(signature = (data, *, iters=100, burn_in=10, num_samples=10,
                        sample_interval=5, seed=None, iterations=None))]
    fn transform<'py>(
        &self,
        py: Python<'py>,
        data: &Bound<'py, PyAny>,
        iters: usize,
        burn_in: usize,
        num_samples: usize,
        sample_interval: usize,
        seed: Option<u64>,
        iterations: Option<usize>,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let iters = resolve_iters_deprecated(py, iters, iterations)?;
        self.require_fitted()?;
        let id_to_word = &self.corpus.as_ref().unwrap().id_to_word;
        let phi = self.phi.as_ref().unwrap();
        let k = self.num_topics_val();
        let alpha = vec![self.alpha; k];
        transform_gibbs(
            py,
            data,
            id_to_word,
            phi,
            &alpha,
            iters,
            burn_in,
            num_samples,
            sample_interval,
            seed.unwrap_or(self.seed),
        )
    }

    fn __repr__(&self) -> String {
        format!(
            "SeededLDA(seeded={}, residual={}, fitted={})",
            self.seed_names.len(),
            self.residual,
            self.fitted
        )
    }
}
