//! Adapted PyO3 bindings.
use super::*;

#[derive(serde::Serialize, serde::Deserialize)]
struct HdpState {
    alpha: f64,
    gamma: f64,
    eta: f64,
    seed: u64,
    resample_conc: bool,
    #[serde(default = "default_concentration_max")]
    concentration_max: f64,
    fitted: bool,
    num_topics: usize,
    learned_alpha: f64,
    learned_gamma: f64,
    beta: Option<Arr2>,
    theta: Option<Arr2>,
    corpus: Option<corpus::Corpus>,
    #[serde(default)]
    trace: Vec<(usize, usize, f64, f64, f64)>,
    #[serde(default)]
    topic_names: Vec<String>,
}
fn default_concentration_max() -> f64 {
    crate::hdp::DEFAULT_CONCENTRATION_MAX
}
#[pyclass(module = "tbci")]
pub struct HDP {
    alpha: f64,
    gamma: f64,
    eta: f64,
    seed: u64,
    resample_conc: bool,
    concentration_max: f64,

    fitted: bool,
    num_topics: usize,
    topic_names: Vec<String>,
    learned_alpha: f64,
    learned_gamma: f64,
    beta: Option<Array2<f64>>,
    theta: Option<Array2<f64>>,
    corpus: Option<corpus::Corpus>,
    // Discovery/convergence trace: (iteration, num_topics, log-likelihood, alpha, gamma).
    trace: Vec<(usize, usize, f64, f64, f64)>,
    // Thinned θ draws (num_draws, num_docs, num_topics), f32; None when
    // keep_theta_draws=False. Because HDP's K varies during training, these draws
    // are sampled from the final Dirichlet posterior Dirichlet(njk[d]+alpha*beta[k])
    // after the Gibbs chain ends, using the stabilized topic count.
    theta_draws: Option<Array3<f32>>,
}

impl HDP {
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
impl HDP {
    /// The constructor configuration as a JSON-serialisable dict, keyword-named
    /// to match ``__init__`` (issue #400). ``eta`` is a deprecated alias for
    /// ``beta``, folded at construction, so it always reports ``None`` here.
    #[getter]
    fn settings<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let d = PyDict::new_bound(py);
        d.set_item("alpha", self.alpha)?;
        d.set_item("gamma", self.gamma)?;
        d.set_item("beta", self.eta)?;
        d.set_item("seed", self.seed)?;
        d.set_item("resample_conc", self.resample_conc)?;
        d.set_item("concentration_max", self.concentration_max)?;
        d.set_item("eta", None::<f64>)?;
        Ok(d)
    }

    /// The random seed the model was constructed with.
    #[getter]
    fn seed(&self) -> u64 {
        self.seed
    }

    /// Create an unfitted model. `alpha`/`gamma` are the document- and
    /// corpus-level DP concentrations; `eta` is the topic-word Dirichlet (base
    /// measure). `gamma` is the dominant lever on the inferred topic count:
    /// larger values find more topics (`0.1` is conservative, like tomotopy's
    /// default; raise it for finer granularity).
    ///
    /// `resample_conc` controls whether `alpha`/`gamma` are resampled each sweep
    /// from the data. It defaults to ``True``: the concentration-update equations
    /// reproduce those of the reference HDP implementations — blei-lab/hdp's
    /// `sample_first`/`second_level_concentration` and the Escobar-West/Teh (2006)
    /// auxiliary-variable scheme — with added numeric-safety guards. Estimating
    /// the concentrations (rather than holding them at a low fixed value) is what
    /// lets the topic count be genuinely inferred. `resample_conc=False` holds
    /// them fixed; at the low defaults that collapses to a handful of topics with
    /// one dominant background topic, so if you fix them, raise `gamma`. Resampling
    /// is still fully deterministic under a fixed `seed`.
    ///
    /// topica follows blei-lab/hdp's exact new-table marginal and discovers a
    /// similar number of topics to blei. tomotopy's HDP tends to find fewer,
    /// cleaner topics — not because of its explicit-table representation (a
    /// faithful explicit-table sampler lands in topica's regime) but because it
    /// uses a simplified new-table weight (dropping the `Σ_k m_k·f_k` term) that
    /// under-weights new tables and regularises toward fewer topics. Neither is a
    /// bug; use tomotopy if you want its coarser result.
    ///
    /// `concentration_max` (default 1e6) is a divergence backstop on the resampled
    /// `alpha`/`gamma`, not a statistical prior. On the corpora tested the
    /// Escobar-West update equilibrated (gamma≈70) well below this regardless of
    /// the cap, so it does not affect those fits; it only truncates draws on a
    /// degenerate corpus that would otherwise let the count run away (issue #68).
    /// It has no effect when `resample_conc=False`.
    /// `beta` is the topic-word Dirichlet smoothing; `seed` seeds the Gibbs RNG.
    #[new]
    #[pyo3(signature = (*, alpha=0.1, gamma=0.1, beta=0.01, seed=13, resample_conc=true,
                        concentration_max=1e6, eta=None))]
    fn new(
        py: Python<'_>,
        alpha: f64,
        gamma: f64,
        beta: f64,
        seed: u64,
        resample_conc: bool,
        concentration_max: f64,
        eta: Option<f64>,
    ) -> PyResult<Self> {
        let beta = if let Some(old_val) = eta {
            let warnings = py.import_bound("warnings")?;
            warnings.call_method1(
                "warn",
                (
                    "HDP(eta=) is deprecated; use beta= instead",
                    py.get_type_bound::<pyo3::exceptions::PyDeprecationWarning>(),
                    2_i32,
                ),
            )?;
            if (beta - 0.01_f64).abs() > f64::EPSILON {
                beta
            } else {
                old_val
            }
        } else {
            beta
        };
        if !finite_pos(alpha) || !finite_pos(gamma) {
            return Err(PyValueError::new_err("alpha and gamma must be > 0"));
        }
        if !finite_pos(beta) {
            return Err(PyValueError::new_err("beta must be > 0"));
        }
        if !concentration_max.is_finite() || concentration_max <= 1e-3 {
            return Err(PyValueError::new_err(
                "concentration_max must be finite and > 1e-3 (it is the upper clamp \
                 for the resampled concentrations, whose lower floor is 1e-3)",
            ));
        }
        Ok(HDP {
            alpha,
            gamma,
            eta: beta,
            seed,
            resample_conc,
            concentration_max,
            fitted: false,
            num_topics: 0,
            topic_names: Vec::new(),
            learned_alpha: alpha,
            learned_gamma: gamma,
            beta: None,
            theta: None,
            corpus: None,
            trace: Vec::new(),
            theta_draws: None,
        })
    }

    /// Fit by Gibbs sampling for `iters` sweeps. `data` is a :class:`Corpus` or
    /// `list[list[str]]`. The inferred topic count is available as `num_topics`.
    /// `progress_interval` sets how often the discovery trace is recorded (0 = ~50
    /// evenly spaced points); `report_interval` is a deprecated alias for it.
    /// `keep_theta_draws` (default True) retains `num_theta_draws` thinned MCMC θ
    /// snapshots in `theta_draws`, the cross-sweep posterior samples
    /// `composition_theta` prefers over the Dirichlet approximation; set it False to
    /// save memory.
    #[pyo3(signature = (data, *, iters=150, progress_interval=0,
                        keep_theta_draws=true, num_theta_draws=25, report_interval=None))]
    fn fit(
        mut slf: PyRefMut<'_, Self>,
        py: Python<'_>,
        data: &Bound<'_, PyAny>,
        iters: usize,
        progress_interval: usize,
        keep_theta_draws: bool,
        num_theta_draws: usize,
        report_interval: Option<usize>,
    ) -> PyResult<Py<Self>> {
        let progress_interval = if let Some(old_val) = report_interval {
            let warnings = py.import_bound("warnings")?;
            warnings.call_method1(
                "warn",
                (
                    "HDP.fit(report_interval=) is deprecated; use progress_interval= instead",
                    py.get_type_bound::<pyo3::exceptions::PyDeprecationWarning>(),
                    2_i32,
                ),
            )?;
            // progress_interval wins if explicitly set (non-zero); else deprecated value.
            if progress_interval != 0 {
                progress_interval
            } else {
                old_val
            }
        } else {
            progress_interval
        };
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
        let (alpha, gamma, eta, conc) = (slf.alpha, slf.gamma, slf.eta, slf.resample_conc);
        let concentration_max = slf.concentration_max;
        let mut rng = Pcg64Mcg::seed_from_u64(slf.seed);
        // 0 = auto: ~50 evenly spaced trace points across the run.
        let ll_interval = if progress_interval == 0 {
            (iters / 50).max(1)
        } else {
            progress_interval
        };

        // HDP's K varies during training, so theta_draws are sampled from the final
        // Dirichlet posterior Dirichlet(njk[d]+alpha*beta[k]) after the chain ends.
        let draw_cap = if keep_theta_draws { num_theta_draws } else { 0 };

        let (model, corpus) = py.allow_threads(move || {
            let m = crate::hdp::fit_hdp(
                &corpus.docs,
                num_types,
                alpha,
                gamma,
                eta,
                iters,
                conc,
                concentration_max,
                ll_interval,
                &mut rng,
            );
            (m, corpus)
        });

        let k = model.num_topics();
        warn_theta_draw_memory(py, keep_theta_draws, num_theta_draws, num_docs, k)?;

        let tw = model.topic_word();
        let mut beta = Array2::<f64>::zeros((k, num_types));
        for (t, row) in tw.iter().enumerate() {
            for (v, &val) in row.iter().enumerate() {
                beta[[t, v]] = val;
            }
        }
        let th = model.doc_topic();
        let mut theta = Array2::<f64>::zeros((th.len(), k));
        for (d, row) in th.iter().enumerate() {
            for (t, &val) in row.iter().enumerate() {
                theta[[d, t]] = val;
            }
        }

        // Draw from Dirichlet(njk[d] + alpha*beta[k]) for each draw request.
        let mut theta_draw_buf: Vec<Vec<Vec<f32>>> = Vec::new();
        if draw_cap > 0 {
            let mut draw_rng = Pcg64Mcg::seed_from_u64(slf.seed.wrapping_add(1));
            for _ in 0..draw_cap {
                let snap: Vec<Vec<f32>> = model
                    .njk
                    .iter()
                    .map(|counts| {
                        let mut gammas: Vec<f64> = (0..k)
                            .map(|t| {
                                let shape = counts[t] as f64 + model.alpha * model.beta[t];
                                crate::hdp::sample_gamma(shape.max(1e-12), &mut draw_rng)
                            })
                            .collect();
                        let s: f64 = gammas.iter().sum();
                        if s > 0.0 {
                            for g in gammas.iter_mut() {
                                *g /= s;
                            }
                        }
                        gammas.iter().map(|&g| g as f32).collect()
                    })
                    .collect();
                theta_draw_buf.push(snap);
            }
        }

        slf.theta_draws = draws_to_array3(&theta_draw_buf, num_docs, k, None);
        slf.num_topics = k;
        slf.topic_names = (0..k).map(|i| format!("topic_{i}")).collect();
        slf.learned_alpha = model.alpha;
        slf.learned_gamma = model.gamma;
        slf.beta = Some(beta);
        slf.theta = Some(theta);
        slf.corpus = Some(corpus);
        slf.trace = model.trace.clone();
        slf.fitted = true;
        Ok(slf.into())
    }

    /// Topic-word matrix β, shape ``(num_topics, num_words)``.
    #[getter]
    fn topic_word<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        self.require_fitted()?;
        Ok(self.beta.as_ref().unwrap().to_pyarray_bound(py))
    }

    /// Document-topic matrix θ, shape ``(num_docs, num_topics)``; rows sum to 1.
    #[getter]
    fn doc_topic<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        self.require_fitted()?;
        Ok(self.theta.as_ref().unwrap().to_pyarray_bound(py))
    }

    /// The inferred number of topics K.
    #[getter]
    fn num_topics(&self) -> PyResult<usize> {
        self.require_fitted()?;
        Ok(self.num_topics)
    }

    /// The topic-discovery trajectory: ``(iteration, num_topics)`` pairs sampled
    /// during fit. Watching K stabilize is the nonparametric model's headline
    /// convergence check (it grows and shrinks before settling). Sampled every
    /// ``report_interval`` sweeps (auto ≈ 50 points); empty if disabled.
    #[getter]
    fn topic_count_history(&self) -> PyResult<Vec<(usize, usize)>> {
        self.require_fitted()?;
        Ok(self.trace.iter().map(|&(it, k, _, _, _)| (it, k)).collect())
    }

    /// The convergence trace: ``(iteration, per-token log-likelihood)`` pairs
    /// sampled during fit. Empty if tracing was disabled.
    #[getter]
    fn log_likelihood_history(&self) -> PyResult<Vec<(usize, f64)>> {
        self.require_fitted()?;
        Ok(self
            .trace
            .iter()
            .map(|&(it, _, ll, _, _)| (it, ll))
            .collect())
    }

    /// Uniform convergence trace: ``(iteration, log_likelihood)`` pairs (same as
    /// :attr:`log_likelihood_history`).
    #[getter]
    fn fit_history(&self) -> PyResult<Vec<(usize, f64)>> {
        self.require_fitted()?;
        Ok(self
            .trace
            .iter()
            .map(|&(it, _, ll, _, _)| (it, ll))
            .collect())
    }

    /// HDP does not implement an early-stop criterion; always ``False``.
    /// :func:`topica.stop_reason` turns this flag into a plain-language summary of
    /// why the fit stopped (tolerance met, ``iters`` cap hit, or no early-stop
    /// criterion for this model).
    #[getter]
    fn converged(&self) -> PyResult<bool> {
        self.require_fitted()?;
        Ok(false)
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
        Ok(false)
    }

    /// The learned-concentration trace: ``(iteration, alpha, gamma)`` triples
    /// sampled during fit (only informative when ``resample_conc=True``). Empty
    /// if tracing was disabled.
    #[getter]
    fn concentration_history(&self) -> PyResult<Vec<(usize, f64, f64)>> {
        self.require_fitted()?;
        Ok(self
            .trace
            .iter()
            .map(|&(it, _, _, a, g)| (it, a, g))
            .collect())
    }

    /// The fitted document-level concentration α0 (resampled if enabled).
    // `learned_alpha`/`learned_gamma` are the fitted values these getters expose;
    // clippy's misnamed_getters heuristic matches on the `learned_` prefix.
    #[allow(clippy::misnamed_getters)]
    #[getter]
    fn alpha(&self) -> f64 {
        self.learned_alpha
    }

    /// The fitted corpus-level concentration γ (resampled if enabled).
    #[allow(clippy::misnamed_getters)]
    #[getter]
    fn gamma(&self) -> f64 {
        self.learned_gamma
    }

    /// Thinned θ draws, shape ``(num_draws, num_docs, num_topics)``, dtype
    /// ``float32``. ``None`` when fit with ``keep_theta_draws=False``. Because
    /// HDP's K changes during training, these draws are sampled from the final
    /// Dirichlet posterior after the Gibbs chain ends.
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
    fn vocabulary(&self) -> PyResult<Vec<String>> {
        self.require_fitted()?;
        Ok(self.corpus.as_ref().unwrap().id_to_word.clone())
    }

    #[getter]
    fn doc_names(&self) -> PyResult<Vec<String>> {
        self.require_fitted()?;
        Ok(self.corpus.as_ref().unwrap().doc_names.clone())
    }

    /// Top `n` words per topic (or one topic). Pass ``weights=True`` for ``(word, probability)`` pairs.
    #[pyo3(signature = (n=10, *, topic=None, weights=false))]
    fn top_words<'py>(
        &self,
        py: Python<'py>,
        n: usize,
        topic: Option<usize>,
        weights: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        self.require_fitted()?;
        let beta = self.beta.as_ref().unwrap();
        let vocab = &self.corpus.as_ref().unwrap().id_to_word;
        let tops = top_word_ids_phi(beta, self.num_topics, n);
        let one = |t: usize| -> PyResult<Bound<'py, PyList>> {
            if t >= self.num_topics {
                return Err(PyValueError::new_err("topic out of range"));
            }
            let items: Vec<Bound<'py, PyTuple>> = tops[t]
                .iter()
                .map(|&w| {
                    PyTuple::new_bound(
                        py,
                        &[vocab[w].clone().into_py(py), beta[[t, w]].into_py(py)],
                    )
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
        let tops = top_word_ids_phi(self.beta.as_ref().unwrap(), self.num_topics, n);
        coherence_dispatch(
            py,
            self.corpus.as_ref().unwrap(),
            &tops,
            n,
            &coherence_type,
            texts,
        )
    }

    /// Infer topic proportions θ for *new* documents over the discovered topics,
    /// by collapsed Gibbs against the fixed topic-word matrix. `data` is a
    /// :class:`Corpus` or `list[list[str]]`; OOV tokens are dropped. The
    /// document-level prior is symmetric with total mass equal to the learned
    /// concentration α. Returns a ``(num_docs, num_topics)`` array.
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
        let k = self.num_topics;
        let alpha = vec![self.learned_alpha / k as f64; k];
        transform_gibbs(
            py,
            data,
            &self.corpus.as_ref().unwrap().id_to_word,
            self.beta.as_ref().unwrap(),
            &alpha,
            iters,
            burn_in,
            num_samples,
            sample_interval,
            seed.unwrap_or(self.seed),
        )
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

    /// Save the fitted model to `path`. Reload with `HDP.load`.
    fn save(&self, path: &str) -> PyResult<()> {
        self.require_fitted()?;
        write_state(
            path,
            MODEL_TAG_HDP,
            &HdpState {
                alpha: self.alpha,
                gamma: self.gamma,
                eta: self.eta,
                seed: self.seed,
                resample_conc: self.resample_conc,
                concentration_max: self.concentration_max,
                fitted: self.fitted,
                num_topics: self.num_topics,
                learned_alpha: self.learned_alpha,
                learned_gamma: self.learned_gamma,
                beta: arr2_opt(&self.beta),
                theta: arr2_opt(&self.theta),
                corpus: self.corpus.clone(),
                trace: self.trace.clone(),
                topic_names: self.topic_names.clone(),
            },
        )
    }

    /// Load a model previously written by :meth:`save`.
    #[staticmethod]
    fn load(path: &str) -> PyResult<Self> {
        let s: HdpState = read_state(path, MODEL_TAG_HDP)?;
        let topic_names = if s.topic_names.is_empty() {
            (0..s.num_topics).map(|i| format!("topic_{i}")).collect()
        } else {
            s.topic_names
        };
        Ok(HDP {
            alpha: s.alpha,
            gamma: s.gamma,
            eta: s.eta,
            seed: s.seed,
            resample_conc: s.resample_conc,
            concentration_max: s.concentration_max,
            fitted: s.fitted,
            num_topics: s.num_topics,
            topic_names,
            learned_alpha: s.learned_alpha,
            learned_gamma: s.learned_gamma,
            beta: arr2_back(s.beta)?,
            theta: arr2_back(s.theta)?,
            corpus: s.corpus,
            trace: s.trace,
            theta_draws: None,
        })
    }

    fn __repr__(&self) -> String {
        if self.fitted {
            format!(
                "HDP(num_topics={} [inferred], fitted=true)",
                self.num_topics
            )
        } else {
            format!(
                "HDP(alpha={}, gamma={}, fitted=false)",
                self.alpha, self.gamma
            )
        }
    }
}

// ---------------------------------------------------------------------------
// DTM: Dynamic Topic Model (topics that evolve over time)
// ---------------------------------------------------------------------------

