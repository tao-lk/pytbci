//! Adapted PyO3 bindings.
use super::*;

fn default_pseudo_doc_prior() -> f64 {
    0.1
}
#[derive(serde::Serialize, serde::Deserialize)]
struct PtState {
    num_topics: usize,
    num_pseudo: usize,
    alpha: f64,
    beta: f64,
    // Added mid-struct (#491). The state is positional bincode, so serde(default)
    // does NOT migrate a pre-#491 PT save — those simply fail to load rather than
    // defaulting to 0.1. Accepted pre-v1.0 (only local saves exist); the default
    // fn covers forward-compatible formats and fresh in-memory construction.
    #[serde(default = "default_pseudo_doc_prior")]
    pseudo_doc_prior: f64,
    seed: u64,
    fitted: bool,
    phi: Option<Arr2>,
    theta: Option<Arr2>,
    corpus: Option<corpus::Corpus>,
    #[serde(default)]
    topic_names: Vec<String>,
    #[serde(default)]
    log_likelihood_history: Vec<(usize, f64)>,
    #[serde(default)]
    converged: bool,
    // Appended last with a default so older self-describing saves still load; the
    // positional bincode format cannot round-trip a genuine pre-threading save
    // regardless (see the `pseudo_doc_prior` note above), so this is only a soft
    // default.
    #[serde(default = "default_num_threads")]
    num_threads: usize,
}
#[pyclass(module = "tbci")]
pub struct PT {
    num_topics: usize,
    num_pseudo: usize,
    alpha: f64,
    beta: f64,
    pseudo_doc_prior: f64,
    seed: u64,
    // Default AD-LDA worker count; `fit(num_threads=)` overrides it per call.
    // `1` is the exact serial path.
    num_threads: usize,
    fitted: bool,
    topic_names: Vec<String>,
    phi: Option<Array2<f64>>,
    theta: Option<Array2<f64>>,
    corpus: Option<corpus::Corpus>,
    // Thinned MCMC θ snapshots (num_draws, num_docs, num_topics), f32; None when
    // keep_theta_draws=False. Each doc inherits its pseudo-doc's topic distribution.
    theta_draws: Option<Array3<f32>>,
    log_likelihood_history: Vec<(usize, f64)>,
    converged: bool,
}

impl PT {
    fn require_fitted(&self) -> PyResult<()> {
        if self.fitted {
            Ok(())
        } else {
            Err(PyRuntimeError::new_err(
                "model is not fitted yet; call fit() first",
            ))
        }
    }
}

#[pymethods]
impl PT {
    /// The constructor configuration as a JSON-serialisable dict, keyword-named
    /// to match ``__init__`` (issue #400).
    #[getter]
    fn settings<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let d = PyDict::new_bound(py);
        d.set_item("num_topics", self.num_topics)?;
        d.set_item("num_pseudo", self.num_pseudo)?;
        d.set_item("alpha", self.alpha)?;
        d.set_item("beta", self.beta)?;
        d.set_item("pseudo_doc_prior", self.pseudo_doc_prior)?;
        d.set_item("seed", self.seed)?;
        d.set_item("num_threads", self.num_threads)?;
        Ok(d)
    }

    /// The random seed the model was constructed with.
    #[getter]
    fn seed(&self) -> u64 {
        self.seed
    }

    /// Create an unfitted model. `num_pseudo` is the number of pseudo-documents
    /// short texts are aggregated into (more = finer, fewer = more aggregation).
    /// PTM's regime is P << D, so keep `num_pseudo` well below the corpus size;
    /// fitting with `num_pseudo >= num_docs` warns and collapses toward
    /// per-document LDA. `num_topics` is the number of topics K; `alpha` is the
    /// document-topic Dirichlet prior, `beta` the topic-word Dirichlet smoothing.
    /// `pseudo_doc_prior` (λ) is the symmetric Dirichlet prior on the
    /// pseudo-document mixture — it drives PTM's `(m_p + λ)` rich-get-richer
    /// aggregation (smaller = stronger popularity bias; larger flattens it).
    /// `seed` seeds the Gibbs RNG. `num_threads` `>1` runs the two-phase collapsed
    /// Gibbs sweep as MALLET-style approximate-parallel AD-LDA (documents
    /// partitioned across workers sampling private count copies, then merged;
    /// deterministic for a fixed `num_threads`+`seed`); `1` is the exact serial
    /// path. `fit(num_threads=)` overrides it per call.
    #[new]
    #[pyo3(signature = (num_topics, *, num_pseudo=100, alpha=0.1, beta=0.01, pseudo_doc_prior=0.1, seed=13, num_threads=1))]
    fn new(
        #[pyo3(from_py_with = "py_num_topics")] num_topics: usize,
        #[pyo3(from_py_with = "py_num_pseudo")] num_pseudo: usize,
        alpha: f64,
        beta: f64,
        pseudo_doc_prior: f64,
        seed: u64,
        num_threads: usize,
    ) -> PyResult<Self> {
        if num_topics < 2 {
            return Err(PyValueError::new_err("num_topics must be >= 2"));
        }
        if num_pseudo < 1 {
            return Err(PyValueError::new_err("num_pseudo must be >= 1"));
        }
        if !finite_pos(alpha) || !finite_pos(beta) {
            return Err(PyValueError::new_err("alpha and beta must be > 0"));
        }
        if !finite_pos(pseudo_doc_prior) {
            return Err(PyValueError::new_err("pseudo_doc_prior must be > 0"));
        }
        Ok(PT {
            num_topics,
            num_pseudo,
            alpha,
            beta,
            pseudo_doc_prior,
            seed,
            num_threads: num_threads.max(1),
            fitted: false,
            topic_names: Vec::new(),
            phi: None,
            theta: None,
            corpus: None,
            theta_draws: None,
            log_likelihood_history: Vec::new(),
            converged: false,
        })
    }

    /// Fit by collapsed Gibbs sampling for `iters` sweeps.
    /// `keep_theta_draws` (default True) retains `num_theta_draws` thinned MCMC θ
    /// snapshots in `theta_draws`, the cross-sweep posterior samples
    /// `composition_theta` prefers over the Dirichlet approximation; set it False to
    /// save memory.
    /// `convergence_tol` (default 0.0, disabled) enables opt-in early stopping: the
    /// run stops once the relative change in the recorded log-likelihood between the
    /// last two trace points, |ΔLL| / |LL|, falls below it, setting `converged`. The
    /// monitored quantity is the collapsed model-fit log-likelihood; the comparison
    /// window is the trace cadence (`check_every` / `progress_interval`), so a coarser
    /// cadence compares more widely spaced sweeps. This is a pragmatic early-stop
    /// heuristic on the log-likelihood trace, not a guarantee the Gibbs chain has
    /// mixed. `check_every` is how often, in sweeps, the log-likelihood is recorded
    /// and the `convergence_tol` test is applied.
    /// `num_threads` overrides the constructor's worker count for this fit only
    /// (`None` = constructor value); `>1` runs the two-phase collapsed-Gibbs sweep
    /// as approximate-parallel AD-LDA (deterministic for a fixed `num_threads`+`seed`),
    /// `1` is the exact serial path. `progress` takes an optional
    /// `(iteration, total, info)` fit callback (see `tbci.progress`);
    /// `True`/`False` force the default bar, and a KeyboardInterrupt aborts the fit.
    #[pyo3(signature = (data, *, iters=1000, keep_theta_draws=true, num_theta_draws=25,
                        convergence_tol=0.0_f64, check_every=10_usize, num_threads=None,
                        progress=None))]
    fn fit(
        mut slf: PyRefMut<'_, Self>,
        py: Python<'_>,
        data: &Bound<'_, PyAny>,
        iters: usize,
        keep_theta_draws: bool,
        num_theta_draws: usize,
        convergence_tol: f64,
        check_every: usize,
        num_threads: Option<usize>,
        progress: Option<PyObject>,
    ) -> PyResult<Py<Self>> {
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
        let num_docs = corpus.num_docs();
        let num_types = corpus.num_types();
        // PTM's regime is P << D: a few pseudo-documents pool many short texts so
        // topic statistics are estimated from richer aggregated counts. When
        // num_pseudo >= num_docs most pseudo-docs hold at most one real document,
        // the (m_p + lambda) aggregation collapses toward per-document LDA, and
        // PTM loses the very pooling it exists to provide (#491).
        ensure_finite_nonneg("convergence_tol", convergence_tol)?;
        if slf.num_pseudo >= num_docs {
            let msg = format!(
                "num_pseudo ({}) >= number of documents ({}); PTM's regime is \
                 P << D. With this many pseudo-documents each pools at most one \
                 real document, so the pseudo-document aggregation collapses \
                 toward per-document LDA. Use a num_pseudo well below the corpus \
                 size.",
                slf.num_pseudo, num_docs
            );
            let warnings = py.import_bound("warnings")?;
            warnings.call_method1("warn", (msg,))?;
        }
        let (k, p, a, b, lam) = (
            slf.num_topics,
            slf.num_pseudo,
            slf.alpha,
            slf.beta,
            slf.pseudo_doc_prior,
        );
        // fit()-level num_threads overrides the constructor default for this run.
        let num_threads = num_threads.unwrap_or(slf.num_threads).max(1);

        let draws_opts = keyatm::ThetaDrawOpts::new(keep_theta_draws, num_theta_draws, iters);
        warn_theta_draw_memory(py, keep_theta_draws, num_theta_draws, num_docs, k)?;

        let progress = resolve_progress(py, progress, "PT")?;
        let mut rng = Pcg64Mcg::seed_from_u64(slf.seed);
        let (model, ll_history, converged_flag, corpus) = py.allow_threads(move || {
            let mut on_progress = on_progress_bare(&progress);
            let (m, hist, conv) = crate::pt::fit_ptm_with_draws(
                &corpus.docs,
                num_types,
                k,
                p,
                a,
                b,
                lam,
                iters,
                draws_opts,
                convergence_tol,
                check_every,
                num_threads,
                &mut on_progress,
                &mut rng,
            );
            (m, hist, conv, corpus)
        });
        reraise_if_interrupted(py)?;
        slf.theta_draws = draws_to_array3(&model.theta_draws, num_docs, k, None);
        slf.topic_names = (0..k).map(|i| format!("topic_{i}")).collect();
        slf.phi = Some(vecs_to_arr2(&model.topic_word()));
        slf.theta = Some(vecs_to_arr2(&model.doc_topic()));
        slf.log_likelihood_history = ll_history;
        slf.converged = converged_flag;
        slf.corpus = Some(corpus);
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
    /// The symmetric document-topic Dirichlet prior α, shape ``(num_topics,)``.
    /// Marks PT as a Dirichlet model for
    /// :func:`topica.effects.composition_theta`.
    #[getter]
    fn alpha<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<f64>>> {
        self.require_fitted()?;
        Ok(Array1::from(vec![self.alpha; self.num_topics]).to_pyarray_bound(py))
    }
    /// Thinned MCMC θ snapshots, shape ``(num_draws, num_docs, num_topics)``,
    /// dtype ``float32``. ``None`` when fit with ``keep_theta_draws=False``.
    #[getter]
    fn theta_draws<'py>(&self, py: Python<'py>) -> Option<Bound<'py, PyArray3<f32>>> {
        self.theta_draws.as_ref().map(|a| a.to_pyarray_bound(py))
    }
    /// Number of tokens in each training document, shape ``(num_docs,)``.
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
        self.num_topics
    }
    /// Per-iteration log-likelihood trace. Returns one ``(iter, ll)`` pair for
    /// every ``check_every`` sweeps (empty when ``check_every=0``, the default).
    #[getter]
    fn fit_history(&self) -> PyResult<Vec<(usize, f64)>> {
        self.require_fitted()?;
        Ok(self.log_likelihood_history.clone())
    }
    /// ``True`` if the relative-change convergence criterion was satisfied before
    /// all iterations completed. Always ``False`` when ``convergence_tol=0``.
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
    /// One label per topic, in topic order. Defaults to ``["topic_0", ...]``
    /// after fit; assign a list of the same length to override.
    #[getter]
    fn topic_names(&self) -> PyResult<Vec<String>> {
        self.require_fitted()?;
        Ok(self.topic_names.clone())
    }
    #[setter]
    fn set_topic_names(&mut self, names: Vec<String>) -> PyResult<()> {
        if names.len() != self.num_topics {
            return Err(PyValueError::new_err(format!(
                "topic_names must have length {} (got {})",
                self.num_topics,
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
            self.num_topics,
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
        let tops = top_word_ids_phi(self.phi.as_ref().unwrap(), self.num_topics, n);
        coherence_dispatch(
            py,
            self.corpus.as_ref().unwrap(),
            &tops,
            n,
            &coherence_type,
            texts,
        )
    }

    /// Save the fitted model to `path`. Reload with `PT.load`.
    fn save(&self, path: &str) -> PyResult<()> {
        self.require_fitted()?;
        write_state(
            path,
            MODEL_TAG_PT,
            &PtState {
                num_topics: self.num_topics,
                num_pseudo: self.num_pseudo,
                alpha: self.alpha,
                beta: self.beta,
                pseudo_doc_prior: self.pseudo_doc_prior,
                seed: self.seed,
                fitted: self.fitted,
                phi: arr2_opt(&self.phi),
                theta: arr2_opt(&self.theta),
                corpus: self.corpus.clone(),
                topic_names: self.topic_names.clone(),
                log_likelihood_history: self.log_likelihood_history.clone(),
                converged: self.converged,
                num_threads: self.num_threads,
            },
        )
    }
    /// Load a model previously written by :meth:`save`.
    #[staticmethod]
    fn load(path: &str) -> PyResult<Self> {
        let s: PtState = read_state(path, MODEL_TAG_PT)?;
        let topic_names = if s.topic_names.is_empty() {
            (0..s.num_topics).map(|i| format!("topic_{i}")).collect()
        } else {
            s.topic_names
        };
        Ok(PT {
            num_topics: s.num_topics,
            num_pseudo: s.num_pseudo,
            alpha: s.alpha,
            beta: s.beta,
            pseudo_doc_prior: s.pseudo_doc_prior,
            seed: s.seed,
            num_threads: s.num_threads.max(1),
            fitted: s.fitted,
            topic_names,
            phi: arr2_back(s.phi)?,
            theta: arr2_back(s.theta)?,
            corpus: s.corpus,
            theta_draws: None,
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
    /// **Approximation:** the pseudo-document layer is a training-time
    /// aggregation device. Held-out documents infer θ over the K topics
    /// directly under the fitted topic-word matrix, without pseudo-document
    /// assignment.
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
        let alpha = vec![self.alpha; self.num_topics];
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
            "PT(num_topics={}, num_pseudo={}, fitted={})",
            self.num_topics, self.num_pseudo, self.fitted
        )
    }
}
