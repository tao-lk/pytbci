//! Adapted PyO3 bindings.
use super::*;

#[derive(serde::Serialize, serde::Deserialize)]
struct LabeledState {
    alpha: f64,
    beta: f64,
    seed: u64,
    fitted: bool,
    num_topics: usize,
    phi: Option<Arr2>,
    theta: Option<Arr2>,
    label_vocab: Vec<String>,
    corpus: Option<corpus::Corpus>,
    #[serde(default)]
    topic_names: Vec<String>,
    #[serde(default)]
    log_likelihood_history: Vec<(usize, f64)>,
    #[serde(default)]
    converged: bool,
    // Thinned MCMC theta draws (num_draws, num_docs, num_topics), f32.
    #[serde(default)]
    theta_draws: Option<Arr3f32>,
}
#[pyclass(module = "tbci")]
pub struct LabeledLDA {
    alpha: f64,
    beta: f64,
    seed: u64,
    // CVB0 deterministic collapsed-variational inference (masked γ per document)
    // instead of the default restricted SparseLDA sweep.
    cvb0: bool,
    // Default worker count for the sparse restricted-Gibbs fit. `1` is the exact
    // serial path; `>1` runs AD-LDA partition-and-merge (deterministic for a fixed
    // num_threads+seed). Ignored by the cvb0 backend.
    num_threads: usize,

    fitted: bool,
    num_topics: usize,
    topic_names: Vec<String>,
    phi: Option<Array2<f64>>,
    theta: Option<Array2<f64>>,
    label_vocab: Vec<String>,
    corpus: Option<corpus::Corpus>,
    // Thinned MCMC θ snapshots (num_draws, num_docs, num_topics), f32; None when
    // keep_theta_draws=False. Feeds composition_theta's cross-sweep uncertainty.
    theta_draws: Option<Array3<f32>>,
    log_likelihood_history: Vec<(usize, f64)>,
    converged: bool,
}

impl LabeledLDA {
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
impl LabeledLDA {
    /// The constructor configuration as a JSON-serialisable dict, keyword-named
    /// to match ``__init__`` (issue #400).
    #[getter]
    fn settings<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let d = PyDict::new_bound(py);
        d.set_item("alpha", self.alpha)?;
        d.set_item("beta", self.beta)?;
        d.set_item("seed", self.seed)?;
        d.set_item("sampler", if self.cvb0 { "cvb0" } else { "sparse" })?;
        d.set_item("num_threads", self.num_threads)?;
        Ok(d)
    }

    /// The random seed the model was constructed with.
    #[getter]
    fn seed(&self) -> u64 {
        self.seed
    }

    /// Create an unfitted model. `alpha` is the (symmetric) per-topic prior
    /// over a document's allowed topics.
    /// `beta` is the topic-word Dirichlet smoothing; `seed` seeds the Gibbs RNG.
    /// `sampler` selects the inference backend: ``"sparse"`` (default) or
    /// ``"cvb0"`` (deterministic collapsed variational Bayes). `num_threads`
    /// ``>1`` runs the sparse backend as MALLET-style approximate-parallel
    /// restricted Gibbs (partition documents, sample against per-worker count
    /// copies, merge; deterministic for a fixed `num_threads`+`seed`); ``1`` is the
    /// exact serial path. It is ignored by the cvb0 backend. `fit(num_threads=)`
    /// overrides it per call.
    #[new]
    #[pyo3(signature = (*, alpha=0.1, beta=0.01, seed=13, sampler="sparse", num_threads=1))]
    fn new(alpha: f64, beta: f64, seed: u64, sampler: &str, num_threads: usize) -> PyResult<Self> {
        if !finite_pos(alpha) {
            return Err(PyValueError::new_err("alpha must be > 0"));
        }
        if !finite_pos(beta) {
            return Err(PyValueError::new_err("beta must be > 0"));
        }
        let cvb0 = match sampler {
            "sparse" => false,
            "cvb0" | "cvb" => true,
            other => {
                return Err(PyValueError::new_err(format!(
                    "unknown sampler {other:?}; expected \"sparse\" or \"cvb0\""
                )))
            }
        };
        Ok(LabeledLDA {
            alpha,
            beta,
            seed,
            cvb0,
            num_threads: num_threads.max(1),
            fitted: false,
            num_topics: 0,
            topic_names: Vec::new(),
            phi: None,
            theta: None,
            label_vocab: Vec::new(),
            corpus: None,
            theta_draws: None,
            log_likelihood_history: Vec::new(),
            converged: false,
        })
    }

    /// Fit the model. `data` is a :class:`Corpus` or `list[list[str]]`;
    /// `labels` is a list (one per document) of label lists. The topic set is
    /// the union of all labels (or `label_names`, which also fixes topic order
    /// and must contain every non-empty observed label exactly once). An empty
    /// label list leaves that document unconstrained.
    ///
    /// `convergence_tol` (default 0.0, disabled) enables early stopping based
    /// on the relative change in log-likelihood every `check_every` sweeps.
    ///
    /// `iters` is the number of Gibbs sweeps.
    /// After burn-in, `num_samples` posterior snapshots are collected
    /// `sample_interval` sweeps apart for the retained draws.
    /// `progress` toggles a progress display; `progress_interval` sets how often the
    /// model-fit/log-likelihood trace is recorded (0 = ~50 evenly spaced points);
    /// `report_interval` is a deprecated alias for `progress_interval`.
    /// `keep_theta_draws` (default True) retains `num_theta_draws` thinned MCMC θ
    /// snapshots in `theta_draws`, the cross-sweep posterior samples
    /// `composition_theta` prefers over the Dirichlet approximation; set it False to
    /// save memory.
    /// `num_threads` overrides the constructor's worker count for this fit only
    /// (`None` = constructor value); `>1` runs the sparse restricted-Gibbs sweep as
    /// approximate-parallel AD-LDA (deterministic for a fixed `num_threads`+`seed`),
    /// `1` is the exact serial path, and it is ignored by the cvb0 backend.
    #[pyo3(signature = (data, labels, *, label_names=None, iters=1000,
                        num_samples=5, sample_interval=25, progress=None, progress_interval=50,
                        keep_theta_draws=true, num_theta_draws=25,
                        convergence_tol=0.0_f64, check_every=10_usize, num_threads=None))]
    #[allow(clippy::too_many_arguments)]
    fn fit(
        mut slf: PyRefMut<'_, Self>,
        py: Python<'_>,
        data: &Bound<'_, PyAny>,
        labels: Vec<Vec<String>>,
        label_names: Option<Vec<String>>,
        iters: usize,
        num_samples: usize,
        sample_interval: usize,
        progress: Option<PyObject>,
        progress_interval: usize,
        keep_theta_draws: bool,
        num_theta_draws: usize,
        convergence_tol: f64,
        check_every: usize,
        num_threads: Option<usize>,
    ) -> PyResult<Py<Self>> {
        ensure_finite_nonneg("convergence_tol", convergence_tol)?;
        let progress = resolve_progress(py, progress, "LabeledLDA")?;
        // num_threads: fit()-level value overrides the constructor default; the
        // sparse restricted-Gibbs sweep runs AD-LDA partition-and-merge when >1.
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
        let num_docs = corpus.num_docs();
        if num_docs == 0 {
            return Err(PyValueError::new_err("corpus contains no documents"));
        }
        if labels.len() != num_docs {
            return Err(PyValueError::new_err(format!(
                "labels has {} entries but corpus has {} documents",
                labels.len(),
                num_docs
            )));
        }

        // Topic vocabulary: provided order, or the sorted union of all labels.
        let label_vocab: Vec<String> = match label_names {
            Some(n) => {
                let mut seen = HashSet::new();
                for name in &n {
                    if !seen.insert(name.as_str()) {
                        return Err(PyValueError::new_err(format!(
                            "label_names contains duplicate label {:?}",
                            name
                        )));
                    }
                }
                n
            }
            None => {
                let mut set: HashSet<String> = HashSet::new();
                for ls in &labels {
                    for l in ls {
                        set.insert(l.clone());
                    }
                }
                let mut v: Vec<String> = set.into_iter().collect();
                v.sort();
                v
            }
        };
        if label_vocab.is_empty() {
            return Err(PyValueError::new_err(
                "no labels found; provide labels or label_names",
            ));
        }
        let k = label_vocab.len();
        let index: HashMap<&str, usize> = label_vocab
            .iter()
            .enumerate()
            .map(|(i, l)| (l.as_str(), i))
            .collect();

        // With an explicit vocabulary, silently dropping an unknown observed
        // label would turn that document into an unconstrained one below.
        // Reject it instead: every non-empty observed label must name a topic.
        for (doc_idx, ls) in labels.iter().enumerate() {
            for label in ls {
                if !index.contains_key(label.as_str()) {
                    return Err(PyValueError::new_err(format!(
                        "labels[{doc_idx}] contains {:?}, which is absent from label_names",
                        label
                    )));
                }
            }
        }

        let allowed: Vec<Vec<usize>> = labels
            .iter()
            .map(|ls| {
                let mut v: Vec<usize> = ls.iter().map(|l| index[l.as_str()]).collect();
                v.sort_unstable();
                v.dedup();
                v
            })
            .collect();

        let num_types = corpus.num_types();
        let total_tokens = corpus.total_tokens().max(1) as f64;
        let alpha_sum = slf.alpha * k as f64;
        let mut model = TopicModel::new(k, alpha_sum, slf.beta, num_types);
        let mut rng = Pcg64Mcg::seed_from_u64(slf.seed);
        crate::labeled::initialize_labeled(&mut model, &corpus.docs, &allowed, &mut rng);

        let check_every_labeled = if check_every == 0 {
            0
        } else if convergence_tol > 0.0 {
            check_every.max(1)
        } else {
            check_every
        };
        let draws_opts = keyatm::ThetaDrawOpts::new(keep_theta_draws, num_theta_draws, iters);
        warn_theta_draw_memory(py, keep_theta_draws, num_theta_draws, num_docs, k)?;

        if slf.cvb0 {
            // CVB0 LabeledLDA: deterministic; the per-document label set masks the
            // responsibilities (γ is zero off the allowed topics — free in CVB0,
            // unlike a sampler's proposal rejection). No MCMC, so no θ-draws.
            let beta = slf.beta;
            let alpha = slf.alpha;
            let (acc_phi, acc_theta, model, corpus) = py.allow_threads(move || {
                let alpha0 = vec![alpha; k];
                let mut cv = cvb0::Cvb0::new(&corpus, k, &alpha0, beta, &mut rng);
                cv.set_allowed(allowed);
                for _ in 0..iters {
                    cv.sweep();
                }
                let mut acc_phi = vec![vec![0.0f64; k]; num_types];
                let mut acc_theta = vec![vec![0.0f64; k]; num_docs];
                cv.phi_into(&mut acc_phi);
                cv.theta_into(&mut acc_theta);
                let model = cv.to_topic_model(&corpus);
                (acc_phi, acc_theta, model, corpus)
            });
            let _ = &model; // packed CVB0 state (argmax γ) backs coherence/save
            let mut phi = Array2::<f64>::zeros((k, num_types));
            for (w, row) in acc_phi.iter().enumerate() {
                for (t, &val) in row.iter().enumerate() {
                    phi[[t, w]] = val;
                }
            }
            let theta = vecs_to_arr2(&acc_theta);
            slf.num_topics = k;
            slf.topic_names = (0..k).map(|i| format!("topic_{i}")).collect();
            slf.label_vocab = label_vocab;
            slf.phi = Some(phi);
            slf.theta = Some(theta);
            slf.theta_draws = None;
            slf.corpus = Some(corpus);
            slf.log_likelihood_history = Vec::new();
            slf.converged = false;
            slf.fitted = true;
            return Ok(slf.into());
        }

        // Base seed for the approximate-parallel sparse sweep: per-sweep seeds are
        // derived from it and the sweep index, so a fixed num_threads+seed run is
        // deterministic and independent of when the sampling phase starts.
        let seed_base = slf.seed;
        let (acc_phi, acc_theta, theta_draw_buf, ll_history, converged, model, corpus) = py
            .allow_threads(move || {
                let mut theta_draw_buf: Vec<Vec<Vec<f32>>> = Vec::new();
                let all_topics: Vec<usize> = (0..k).collect();
                let mut ll_history: Vec<(usize, f64)> = Vec::new();
                let mut converged = false;

                'outer: for iter in 1..=iters {
                    if num_threads <= 1 {
                        crate::labeled::run_sweep_labeled(&mut model, &corpus.docs, &allowed, &mut rng);
                    } else {
                        let s = seed_base
                            .wrapping_add((iter as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
                        parallel_sweep_labeled_batched(
                            &mut model,
                            &corpus.docs,
                            &allowed,
                            num_threads,
                            s,
                            1,
                        );
                    }
                    if draws_opts.thin > 0 && iter % draws_opts.thin == 0 {
                        let counts = doc_topic_counts(&model.doc_topics, k);
                        let snap: Vec<Vec<f32>> = (0..num_docs)
                            .map(|d| {
                                let allow: &[usize] = if allowed[d].is_empty() {
                                    &all_topics
                                } else {
                                    &allowed[d]
                                };
                                let asum: f64 = allow.iter().map(|&t| model.alpha[t]).sum();
                                let denom = corpus.docs[d].len() as f64 + asum;
                                let mut row = vec![0.0f32; k];
                                for &t in allow {
                                    row[t] =
                                        ((counts[d][t] as f64 + model.alpha[t]) / denom) as f32;
                                }
                                row
                            })
                            .collect();
                        push_capped(&mut theta_draw_buf, snap, draws_opts.cap);
                    }
                    if let Some(cb) = &progress {
                        if progress_interval > 0 && (iter % progress_interval == 0 || iter == iters)
                        {
                            let ll = output::model_log_likelihood(&model, &corpus) / total_tokens;
                            if !Python::with_gil(|py| emit_progress(py, cb, iter, iters, ll)) {
                                break;
                            }
                        }
                    }
                    // Trace recording and optional convergence check (never alters RNG).
                    if check_every_labeled > 0 && iter % check_every_labeled == 0 {
                        let ll = output::model_log_likelihood(&model, &corpus);
                        ll_history.push((iter, ll));
                        if convergence_tol > 0.0 && ll_history.len() >= 2 {
                            let prev = ll_history[ll_history.len() - 2].1;
                            let rel = (ll - prev).abs() / (prev.abs() + 1e-12);
                            if rel < convergence_tol {
                                converged = true;
                                break 'outer;
                            }
                        }
                    }
                }

                let mut acc_phi = vec![vec![0.0f64; k]; num_types];
                let mut acc_theta = vec![vec![0.0f64; k]; num_docs];
                // Continue the per-sweep seed sequence past the training sweeps so
                // the sampling phase stays deterministic and non-overlapping.
                let mut post_sweep: u64 = iters as u64;
                for _ in 0..num_samples {
                    for _ in 0..sample_interval {
                        post_sweep += 1;
                        if num_threads <= 1 {
                            crate::labeled::run_sweep_labeled(
                                &mut model,
                                &corpus.docs,
                                &allowed,
                                &mut rng,
                            );
                        } else {
                            let s = seed_base
                                .wrapping_add(post_sweep.wrapping_mul(0x9E37_79B9_7F4A_7C15));
                            parallel_sweep_labeled_batched(
                                &mut model,
                                &corpus.docs,
                                &allowed,
                                num_threads,
                                s,
                                1,
                            );
                        }
                    }
                    accumulate_phi(&model, &mut acc_phi);
                    let counts = doc_topic_counts(&model.doc_topics, k);
                    for d in 0..num_docs {
                        let allow: &[usize] = if allowed[d].is_empty() {
                            &all_topics
                        } else {
                            &allowed[d]
                        };
                        let asum: f64 = allow.iter().map(|&t| model.alpha[t]).sum();
                        let denom = corpus.docs[d].len() as f64 + asum;
                        for &t in allow {
                            acc_theta[d][t] += (counts[d][t] as f64 + model.alpha[t]) / denom;
                        }
                    }
                }

                let n = num_samples.max(1) as f64;
                for row in acc_phi.iter_mut() {
                    for v in row.iter_mut() {
                        *v /= n;
                    }
                }
                for row in acc_theta.iter_mut() {
                    for v in row.iter_mut() {
                        *v /= n;
                    }
                }
                (
                    acc_phi,
                    acc_theta,
                    theta_draw_buf,
                    ll_history,
                    converged,
                    model,
                    corpus,
                )
            });
        reraise_if_interrupted(py)?;
        let _ = model;

        let mut phi = Array2::<f64>::zeros((k, num_types));
        for (w, row) in acc_phi.iter().enumerate() {
            for (t, &val) in row.iter().enumerate() {
                phi[[t, w]] = val;
            }
        }
        let mut theta = Array2::<f64>::zeros((num_docs, k));
        for (d, row) in acc_theta.iter().enumerate() {
            for (t, &val) in row.iter().enumerate() {
                theta[[d, t]] = val;
            }
        }

        slf.theta_draws = draws_to_array3(&theta_draw_buf, num_docs, k, None);
        slf.num_topics = k;
        slf.topic_names = (0..k).map(|i| format!("topic_{i}")).collect();
        slf.phi = Some(phi);
        slf.theta = Some(theta);
        slf.label_vocab = label_vocab;
        slf.corpus = Some(corpus);
        slf.log_likelihood_history = ll_history;
        slf.converged = converged;
        slf.fitted = true;
        Ok(slf.into())
    }

    /// Topic-word matrix φ, shape ``(num_topics, num_words)``.
    #[getter]
    fn topic_word<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        self.require_fitted()?;
        Ok(self.phi.as_ref().unwrap().to_pyarray_bound(py))
    }

    /// Document-topic matrix θ, shape ``(num_docs, num_topics)``; for each
    /// document only its label topics are non-zero, and rows sum to 1.
    #[getter]
    fn doc_topic<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        self.require_fitted()?;
        Ok(self.theta.as_ref().unwrap().to_pyarray_bound(py))
    }

    /// The symmetric document-topic Dirichlet prior α, shape ``(num_topics,)``.
    /// Marks LabeledLDA as a Dirichlet model for
    /// :func:`topica.effects.composition_theta`.
    #[getter]
    fn alpha<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<f64>>> {
        self.require_fitted()?;
        Ok(Array1::from(vec![self.alpha; self.num_topics]).to_pyarray_bound(py))
    }

    /// Thinned MCMC θ snapshots, shape ``(num_draws, num_docs, num_topics)``,
    /// dtype ``float32``. ``None`` when fit with ``keep_theta_draws=False``. These
    /// are real cross-sweep draws; use them with
    /// :func:`topica.effects.composition_theta` for uncertainty quantification.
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

    /// The label name for each topic, in topic (column) order.
    #[getter]
    fn labels(&self) -> PyResult<Vec<String>> {
        self.require_fitted()?;
        Ok(self.label_vocab.clone())
    }

    /// Per-iteration log-likelihood trace recorded every ``check_every`` sweeps.
    #[getter]
    fn fit_history(&self) -> PyResult<Vec<(usize, f64)>> {
        self.require_fitted()?;
        Ok(self.log_likelihood_history.clone())
    }

    /// ``True`` if the convergence criterion was met; ``False`` otherwise.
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

    #[getter]
    fn num_topics(&self) -> PyResult<usize> {
        self.require_fitted()?;
        Ok(self.num_topics)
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

    /// Top `n` words for one topic (by label name or index) or all topics.
    /// Bare word strings by default; pass ``weights=True`` for ``(word, weight)`` pairs.
    #[pyo3(signature = (n=10, *, topic=None, weights=false))]
    fn top_words<'py>(
        &self,
        py: Python<'py>,
        n: usize,
        topic: Option<usize>,
        weights: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        self.require_fitted()?;
        let phi = self.phi.as_ref().unwrap();
        let vocab = &self.corpus.as_ref().unwrap().id_to_word;
        let tops = top_word_ids_phi(phi, self.num_topics, n);

        let one = |t: usize| -> PyResult<Bound<'py, PyList>> {
            if t >= self.num_topics {
                return Err(PyValueError::new_err(format!(
                    "topic {} out of range (num_topics={})",
                    t, self.num_topics
                )));
            }
            let items: Vec<Bound<'py, PyTuple>> = tops[t]
                .iter()
                .map(|&w| {
                    PyTuple::new_bound(py, &[vocab[w].clone().into_py(py), phi[[t, w]].into_py(py)])
                })
                .collect();
            Ok(PyList::new_bound(py, items))
        };

        let __tw: PyResult<Bound<'py, PyAny>> = match topic {
            Some(t) => Ok(one(t)?.into_any()),
            None => {
                let all: Vec<Bound<'py, PyList>> =
                    (0..self.num_topics).map(one).collect::<PyResult<_>>()?;
                Ok(PyList::new_bound(py, all).into_any())
            }
        };
        finish_top_words(py, __tw?, weights)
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

    /// Infer label (topic) proportions θ for *new* documents by collapsed Gibbs
    /// against the fitted topic-word matrix, treating every label as available
    /// (unsupervised inference). `data` is a :class:`Corpus` or
    /// `list[list[str]]`; OOV tokens are dropped. Returns ``(num_docs,
    /// num_topics)``; columns align with :attr:`labels`.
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
        let alpha = vec![self.alpha; self.num_topics];
        transform_gibbs(
            py,
            data,
            &self.corpus.as_ref().unwrap().id_to_word,
            self.phi.as_ref().unwrap(),
            &alpha,
            iters,
            burn_in,
            num_samples,
            sample_interval,
            seed.unwrap_or(self.seed),
        )
    }

    /// Save the fitted model to `path`. Reload with `LabeledLDA.load`.
    fn save(&self, path: &str) -> PyResult<()> {
        self.require_fitted()?;
        write_state(
            path,
            MODEL_TAG_LABELED,
            &LabeledState {
                alpha: self.alpha,
                beta: self.beta,
                seed: self.seed,
                fitted: self.fitted,
                num_topics: self.num_topics,
                phi: arr2_opt(&self.phi),
                theta: arr2_opt(&self.theta),
                label_vocab: self.label_vocab.clone(),
                corpus: self.corpus.clone(),
                topic_names: self.topic_names.clone(),
                log_likelihood_history: self.log_likelihood_history.clone(),
                converged: self.converged,
                theta_draws: arr3f32_opt(&self.theta_draws),
            },
        )
    }

    /// Load a model previously written by :meth:`save`.
    #[staticmethod]
    fn load(path: &str) -> PyResult<Self> {
        let s: LabeledState = read_state(path, MODEL_TAG_LABELED)?;
        let topic_names = if s.topic_names.is_empty() {
            (0..s.num_topics).map(|i| format!("topic_{i}")).collect()
        } else {
            s.topic_names
        };
        Ok(LabeledLDA {
            alpha: s.alpha,
            beta: s.beta,
            seed: s.seed,
            cvb0: false,
            // num_threads is a runtime resource knob, not fitted state; a loaded
            // (already-fitted) model defaults to serial.
            num_threads: 1,
            fitted: s.fitted,
            num_topics: s.num_topics,
            topic_names,
            phi: arr2_back(s.phi)?,
            theta: arr2_back(s.theta)?,
            label_vocab: s.label_vocab,
            corpus: s.corpus,
            theta_draws: arr3f32_back(s.theta_draws)?,
            log_likelihood_history: s.log_likelihood_history,
            converged: s.converged,
        })
    }

    fn __repr__(&self) -> String {
        format!(
            "LabeledLDA(num_topics={}, fitted={})",
            self.num_topics, self.fitted
        )
    }
}

// ---------------------------------------------------------------------------
// SAGE: content-covariate topic model
// ---------------------------------------------------------------------------

/// Parse a per-document group covariate (list of strings or ints) to strings.
fn parse_groups(obj: &Bound<'_, PyAny>) -> PyResult<Vec<String>> {
    if let Ok(v) = obj.extract::<Vec<String>>() {
        return Ok(v);
    }
    if let Ok(v) = obj.extract::<Vec<i64>>() {
        return Ok(v.iter().map(|x| x.to_string()).collect());
    }
    Err(PyValueError::new_err(
        "groups must be a list of strings or ints",
    ))
}


fn parallel_sweep_labeled_batched(
    model: &mut TopicModel,
    docs: &[Vec<u32>],
    allowed: &[Vec<usize>],
    num_threads: usize,
    sweep_seed: u64,
    batch: usize,
) {
    let batch = batch.max(1);
    let k = model.num_topics;
    let v = model.num_types;
    let mask = model.topic_mask;
    let bits = model.topic_bits;
    let alpha = model.alpha.clone();
    let alpha_sum = model.alpha_sum;
    let beta = model.beta;
    let beta_sum = model.beta_sum;
    let ranges = partition_ranges(docs.len(), num_threads);

    let original_ttc = model.type_topic_counts.clone();
    let original_tpt = model.tokens_per_topic.clone();
    let dt_all = &model.doc_topics;

    let outs: Vec<WorkerOut> = ranges
        .par_iter()
        .enumerate()
        .map(|(wid, &(start, end))| {
            // A per-worker model that shares the global count tables but carries
            // only this partition's doc_topics, so run_sweep_labeled's 0-based
            // document loop aligns with docs[start..end] / allowed[start..end].
            let mut wm = TopicModel {
                num_topics: k,
                num_types: v,
                topic_mask: mask,
                topic_bits: bits,
                alpha: alpha.clone(),
                alpha_sum,
                beta,
                beta_sum,
                type_topic_counts: original_ttc.clone(),
                tokens_per_topic: original_tpt.clone(),
                doc_topics: dt_all[start..end].to_vec(),
            };
            let mut rng = Pcg64Mcg::seed_from_u64(
                sweep_seed ^ (wid as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15),
            );
            for _ in 0..batch {
                crate::labeled::run_sweep_labeled(
                    &mut wm,
                    &docs[start..end],
                    &allowed[start..end],
                    &mut rng,
                );
            }
            WorkerOut {
                ttc: wm.type_topic_counts,
                tpt: wm.tokens_per_topic,
                start,
                dt: wm.doc_topics,
            }
        })
        .collect();

    reconcile_worker_outs(model, outs, &original_ttc, &original_tpt);
}
