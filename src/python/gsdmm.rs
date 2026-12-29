//! Adapted PyO3 bindings.
use super::*;

#[derive(serde::Serialize, serde::Deserialize)]
struct GsdmmState {
    k_max: usize,
    alpha: f64,
    beta: f64,
    seed: u64,
    fitted: bool,
    num_used: usize,
    phi: Option<Arr2>,
    theta: Option<Arr2>,
    doc_cluster: Vec<usize>,
    corpus: Option<corpus::Corpus>,
    #[serde(default)]
    trace: Vec<(usize, usize, f64)>,
    #[serde(default)]
    topic_names: Vec<String>,
    // Retained Gibbs state for held-out `transform`. `serde(default)` -> None on
    // pre-transform saves, which `transform` reports with a clear "refit" error.
    #[serde(default)]
    model: Option<crate::gsdmm::GsdmmModel>,
}
fn gsdmm_reject_threads(num_threads: usize) -> PyResult<()> {
    if num_threads > 1 {
        return Err(PyValueError::new_err(
            "GSDMM's Movie Group Process discovers the cluster count K sequentially \
             (within-sweep reinforcement drives the collapse), so num_threads>1 would \
             make K depend on the thread count. Only num_threads=1 is supported. Use \
             num_threads>1 on the other collapsed-Gibbs count models (DMR, LabeledLDA, \
             SeededLDA, BTM) instead.",
        ));
    }
    Ok(())
}

/// GSDMM — the "Movie Group Process" (Yin & Wang 2014). A mixture model for
/// **short texts** (tweets, survey answers, headlines) where each document
/// belongs to exactly *one* topic, not a mixture. You set an upper bound `K` on
/// the number of clusters; empty clusters die out during sampling, so the
/// effective `num_topics` is inferred from the data (≤ K). Handles the sparsity
/// of short documents far better than LDA.
#[pyclass(module = "tbci")]
pub struct GSDMM {
    k_max: usize,
    alpha: f64,
    beta: f64,
    seed: u64,
    fitted: bool,
    num_used: usize,
    topic_names: Vec<String>,
    phi: Option<Array2<f64>>,   // num_used × V (used clusters only)
    theta: Option<Array2<f64>>, // num_docs × num_used (soft assignment)
    doc_cluster: Vec<usize>,    // hard assignment per doc, remapped to 0..num_used
    corpus: Option<corpus::Corpus>,
    // The final Gibbs state, retained so `transform` can score held-out docs via
    // the same Eq. 4 conditional `fit` uses (`GsdmmModel::doc_cluster_dist`).
    model: Option<crate::gsdmm::GsdmmModel>,
    // Discovery/convergence trace: (iteration, num_clusters, log-likelihood).
    trace: Vec<(usize, usize, f64)>,
}

impl GSDMM {
    fn require_fitted(&self) -> PyResult<()> {
        if self.fitted {
            Ok(())
        } else {
            Err(PyRuntimeError::new_err(
                "model is not fitted yet; call fit() first",
            ))
        }
    }

    /// Map token-string documents to id documents over the fitted vocabulary,
    /// dropping out-of-vocabulary words (words unseen at fit contribute no
    /// evidence, matching held-out inference in the other bindings).
    fn to_ids(&self, docs: &[Vec<String>]) -> Vec<Vec<u32>> {
        let id_to_word = &self.corpus.as_ref().unwrap().id_to_word;
        let map: std::collections::HashMap<&str, u32> = id_to_word
            .iter()
            .enumerate()
            .map(|(i, w)| (w.as_str(), i as u32))
            .collect();
        docs.iter()
            .map(|d| {
                d.iter()
                    .filter_map(|w| map.get(w.as_str()).copied())
                    .collect()
            })
            .collect()
    }
}

/// Emit the GSDMM post-fit honesty warnings (#717). Three failure modes look like
/// success unless flagged: fitting a *short-text* model on long, multi-topic
/// documents; a discovered cluster count pinned at the `K_max` cap (so the cap,
/// not the data, may have set it); and a fit fragmented into many singleton /
/// doubleton clusters whose FREX/coherence are computed from almost no data.
fn gsdmm_fit_warnings(
    py: Python<'_>,
    num_used: usize,
    k_max: usize,
    doc_cluster: &[usize],
    mean_doc_len: f64,
) {
    let warn = |msg: String| {
        if let Ok(warnings) = py.import_bound("warnings") {
            let _ = warnings.call_method1("warn", (msg,));
        }
    };
    // Long documents: GSDMM assumes ONE topic per (short) document. On long,
    // multi-topic text it can neither infer K nor honour that assumption. ~50
    // tokens is generous headroom over genuine short text (tweets/titles/survey
    // answers run well under that).
    if mean_doc_len > 50.0 {
        warn(format!(
            "GSDMM documents average {mean_doc_len:.0} tokens. GSDMM assumes short, \
             single-topic documents (tweets, headlines, survey answers); on longer \
             multi-topic text it tends to use every cluster (never inferring K) and \
             its one-topic-per-document assumption is violated. Consider LDA or STM \
             for longer documents, or shorten these to a title/first-sentence field."
        ));
    }
    // Discovered count sitting at/near the cap. This does NOT by itself prove the
    // cap is wrong — the data's true K may simply be near the cap — so frame it as
    // a check to run, not a verdict.
    if k_max > 0 && num_used * 10 >= k_max * 9 {
        warn(format!(
            "GSDMM used {num_used} of {k_max} clusters, at or near the num_topics/\
             K_max cap. The count may be limited by the cap rather than inferred from \
             the data: refit with a larger num_topics and see what happens. If it \
             settles below the new cap, that lower number is the inferred K; if it \
             keeps filling the cap, the data supports at least this many and GSDMM is \
             not converging on a K for this corpus. The count is also sensitive to \
             beta and to how separable your texts are."
        ));
    }
    // A fit fragmented into many tiny clusters. Firing on a single stray singleton
    // is noise (the Movie Group Process sheds them routinely), so only warn when
    // tiny clusters are a real share (>=1/3) of the discovered clusters.
    let mut sizes = vec![0usize; num_used];
    for &c in doc_cluster {
        if c < num_used {
            sizes[c] += 1;
        }
    }
    let tiny = sizes.iter().filter(|&&s| s > 0 && s < 3).count();
    if tiny >= 2 && tiny * 3 >= num_used {
        warn(format!(
            "GSDMM fragmented into {tiny} tiny clusters (1-2 documents each) out of \
             {num_used} — a large share of the result. Their top words, FREX/\
             exclusivity, and coherence are computed from almost no data and look \
             deceptively strong; treat clusters this small as noise or merge them, \
             and consider a smaller num_topics or a larger beta."
        ));
    }
}

#[pymethods]
impl GSDMM {
    /// The constructor configuration as a JSON-serialisable dict, keyword-named
    /// to match ``__init__`` (issue #400). ``num_topics`` here is the max-cluster
    /// cap you constructed with (the same meaning as the constructor argument);
    /// the number of clusters actually discovered is the :attr:`num_topics`
    /// getter, and the cap is also available unambiguously as :attr:`max_topics`.
    #[getter]
    fn settings<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let d = PyDict::new_bound(py);
        d.set_item("num_topics", self.k_max)?;
        d.set_item("alpha", self.alpha)?;
        d.set_item("beta", self.beta)?;
        d.set_item("seed", self.seed)?;
        // Always 1: GSDMM is intentionally not parallelized (see gsdmm_reject_threads).
        d.set_item("num_threads", 1)?;
        Ok(d)
    }

    /// The random seed the model was constructed with.
    #[getter]
    fn seed(&self) -> u64 {
        self.seed
    }

    /// Create an unfitted model. `num_topics` is the *maximum* number of clusters
    /// `K`; the number actually used (non-empty after fitting) is reported by the
    /// `num_topics` getter and is usually smaller. `alpha` controls the pull
    /// toward populous clusters; `beta` is the word-Dirichlet smoothing.
    /// `seed` seeds the Movie Group Process Gibbs RNG.
    ///
    /// `num_threads` must be `1`. Unlike the other collapsed-Gibbs count models
    /// (`DMR`, `LabeledLDA`, `SeededLDA`, `BTM`), GSDMM is **not** parallelized:
    /// its Movie Group Process discovers the cluster count `K` through *within-sweep*
    /// reinforcement (once a document births a cluster, later documents in the same
    /// sweep join it), and approximate-parallel (AD-LDA) sampling would break that
    /// reinforcement and make the discovered `K` depend on the thread count — an
    /// unacceptable dependence for a headline structural output. Passing
    /// `num_threads > 1` raises `ValueError`.
    #[new]
    #[pyo3(signature = (num_topics, *, alpha=0.1, beta=0.1, seed=13, num_threads=1))]
    fn new(
        #[pyo3(from_py_with = "py_num_topics")] num_topics: usize,
        alpha: f64,
        beta: f64,
        seed: u64,
        num_threads: usize,
    ) -> PyResult<Self> {
        if num_topics < 2 {
            return Err(PyValueError::new_err(
                "num_topics (max clusters) must be >= 2",
            ));
        }
        if !finite_pos(alpha) || !finite_pos(beta) {
            return Err(PyValueError::new_err("alpha and beta must be > 0"));
        }
        gsdmm_reject_threads(num_threads)?;
        Ok(GSDMM {
            k_max: num_topics,
            alpha,
            beta,
            seed,
            fitted: false,
            num_used: 0,
            topic_names: Vec::new(),
            phi: None,
            theta: None,
            doc_cluster: Vec::new(),
            corpus: None,
            model: None,
            trace: Vec::new(),
        })
    }

    /// Fit by the Movie Group Process (collapsed Gibbs) for `iters` sweeps.
    /// `progress_interval` controls the cluster-discovery trace
    /// (`cluster_count_history` / `log_likelihood_history`): 0 = auto (~50
    /// points), a positive value records every that-many sweeps.
    /// `report_interval` is a deprecated alias for `progress_interval`.
    /// `num_threads` must be `1`; GSDMM is not parallelized (its cluster-count
    /// discovery is inherently sequential — see the constructor). `num_threads > 1`
    /// raises `ValueError`. `verbose=True` prints a per-sweep progress line
    /// (iteration, cluster count, log-likelihood) to stderr so a long
    /// single-threaded fit does not look hung; it prints at the same cadence as
    /// the recorded trace (`progress_interval`, ~50 points by default).
    /// `progress`, if given, is called as ``progress(iteration, total_iters,
    /// {"clusters": n, "ll": ll})`` at that same cadence — pass
    /// :func:`tbci.progress` (e.g. ``tbci.progress(metric="clusters")``) for a
    /// live bar + ETA + cluster-count/log-likelihood sparkline.
    #[pyo3(signature = (data, *, iters=30, progress_interval=0, report_interval=None,
                        num_threads=1, verbose=false, progress=None))]
    fn fit(
        mut slf: PyRefMut<'_, Self>,
        py: Python<'_>,
        data: &Bound<'_, PyAny>,
        iters: usize,
        progress_interval: usize,
        report_interval: Option<usize>,
        num_threads: usize,
        verbose: bool,
        progress: Option<PyObject>,
    ) -> PyResult<Py<Self>> {
        gsdmm_reject_threads(num_threads)?;
        let progress = resolve_progress(py, progress, "GSDMM")?;
        let progress_interval = if let Some(old_val) = report_interval {
            let warnings = py.import_bound("warnings")?;
            warnings.call_method1(
                "warn",
                (
                    "GSDMM.fit(report_interval=) is deprecated; use progress_interval= instead",
                    py.get_type_bound::<pyo3::exceptions::PyDeprecationWarning>(),
                    2_i32,
                ),
            )?;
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
        let num_types = corpus.num_types();
        let (k, a, b) = (slf.k_max, slf.alpha, slf.beta);
        // Edge guards (#717 F12): a corpus of only empty documents has nothing to
        // cluster (every φ would be uniform and the log-likelihood trace NaN), and
        // a β so large that V·β overflows to +inf makes every φ = inf/inf = NaN.
        if num_types == 0 {
            return Err(PyValueError::new_err(
                "corpus has documents but no tokens after preprocessing; there is \
                 nothing to cluster",
            ));
        }
        if !(num_types as f64 * b).is_finite() {
            return Err(PyValueError::new_err(format!(
                "beta={b} is too large: V*beta overflows to infinity (V={num_types}), \
                 so the sampler's log-denominator ln(n+V*beta) is infinite and every \
                 cluster probability collapses to NaN. Use a beta on the order of \
                 0.01-1."
            )));
        }
        let mut rng = Pcg64Mcg::seed_from_u64(slf.seed);
        let ll_interval = if progress_interval == 0 {
            (iters / 50).max(1)
        } else {
            progress_interval
        };
        let (model, corpus) = py.allow_threads(move || {
            let m = crate::gsdmm::fit_gsdmm(
                &corpus.docs,
                num_types,
                k,
                a,
                b,
                iters,
                ll_interval,
                verbose,
                |it, total, nc, ll| {
                    // GSDMM surfaces two live signals: the cluster count collapsing
                    // toward the discovered K, and the plug-in log-likelihood. A raise
                    // never aborts the fit, but Ctrl-C / SystemExit does (#785, #794).
                    match &progress {
                        Some(cb) => Python::with_gil(|py| {
                            let info = PyDict::new_bound(py);
                            let _ = info.set_item("clusters", nc);
                            let _ = info.set_item("ll", ll);
                            deliver_progress(py, cb, it, total, info)
                        }),
                        None => true,
                    }
                },
                &mut rng,
            );
            (m, corpus)
        });
        reraise_if_interrupted(py)?;

        // Keep only non-empty clusters; remap their ids to a dense 0..num_used.
        let used = model.used_clusters();
        let mut remap = vec![usize::MAX; slf.k_max];
        for (new_i, &old) in used.iter().enumerate() {
            remap[old] = new_i;
        }
        let num_used = used.len();

        let phi_rows: Vec<Vec<f64>> = used.iter().map(|&k| model.cluster_word(k)).collect();
        slf.phi = Some(vecs_to_arr2(&phi_rows));

        // Soft per-doc distribution restricted to the used clusters, renormalized.
        let dist = model.doc_cluster_dist(&corpus.docs);
        let d = dist.len();
        let mut theta = Array2::<f64>::zeros((d, num_used));
        for (di, row) in dist.iter().enumerate() {
            let mut s = 0.0;
            for &old in &used {
                s += row[old];
            }
            let s = if s > 0.0 { s } else { 1.0 };
            for (&old, ni) in used.iter().zip(0..) {
                theta[[di, ni]] = row[old] / s;
            }
        }
        slf.theta = Some(theta);
        slf.doc_cluster = model.doc_cluster().iter().map(|&c| remap[c]).collect();
        slf.num_used = num_used;
        slf.topic_names = (0..num_used).map(|i| format!("topic_{i}")).collect();
        slf.corpus = Some(corpus);
        slf.trace = model.trace.clone();
        slf.model = Some(model);
        slf.fitted = true;
        // Only diagnose a *fitted* state: with iters=0 the assignment is still the
        // uniform-random init, so num_used==k_max and stray tiny clusters are
        // initialization artifacts, not discoveries (#717 review).
        if iters > 0 {
            let corpus = slf.corpus.as_ref().unwrap();
            let ndocs = corpus.docs.len().max(1);
            let mean_doc_len =
                corpus.docs.iter().map(|d| d.len()).sum::<usize>() as f64 / ndocs as f64;
            gsdmm_fit_warnings(py, slf.num_used, slf.k_max, &slf.doc_cluster, mean_doc_len);
        }
        Ok(slf.into())
    }

    /// Topic-word matrix β, shape ``(num_topics, num_words)`` (used clusters only).
    #[getter]
    fn topic_word<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        self.require_fitted()?;
        Ok(self.phi.as_ref().unwrap().to_pyarray_bound(py))
    }

    /// The cluster-discovery trajectory: ``(iteration, num_clusters)`` pairs over
    /// the fit. The Movie Group Process starts from `num_topics` clusters and
    /// empties most of them; watching the count collapse to a stable value is
    /// its headline convergence check. Sampled every ``report_interval`` sweeps
    /// (auto ≈ 50 points); empty if disabled.
    #[getter]
    fn cluster_count_history(&self) -> PyResult<Vec<(usize, usize)>> {
        self.require_fitted()?;
        Ok(self.trace.iter().map(|&(it, k, _)| (it, k)).collect())
    }

    /// The convergence trace: ``(iteration, per-token log-likelihood)`` pairs
    /// (each document scored under its assigned cluster). Empty if disabled.
    #[getter]
    fn log_likelihood_history(&self) -> PyResult<Vec<(usize, f64)>> {
        self.require_fitted()?;
        Ok(self.trace.iter().map(|&(it, _, ll)| (it, ll)).collect())
    }
    /// Uniform convergence trace: ``(iteration, log_likelihood)`` pairs (same as
    /// :attr:`log_likelihood_history`).
    #[getter]
    fn fit_history(&self) -> PyResult<Vec<(usize, f64)>> {
        self.require_fitted()?;
        Ok(self.trace.iter().map(|&(it, _, ll)| (it, ll)).collect())
    }
    /// GSDMM does not implement an early-stop criterion; always ``False``.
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
    /// Document-topic matrix θ, shape ``(num_docs, num_topics)``; rows sum to 1.
    ///
    /// Each row is the Movie-Group-Process soft conditional (Yin & Wang Eq. 4) of
    /// the training document over the discovered clusters, scored **in-sample**:
    /// the document's own words are still counted in its cluster (it is not held
    /// out), matching the reference `gsdmm` `score()`. Two consequences worth
    /// knowing: (1) it is an in-sample plug-in estimate, not a Gibbs-draw-averaged
    /// posterior; and (2) because GSDMM is a hard-clustering (single-membership)
    /// model, `doc_topic.argmax(axis=1)` is *usually* but not *guaranteed* to equal
    /// the hard :attr:`doc_cluster` (the last sampled assignment) — they can differ
    /// on ~10% of documents. **Always use :attr:`doc_cluster` for the label** and
    /// read `doc_topic` only as a soft-confidence view (it over-peaks in-sample).
    /// :meth:`transform` applies the same conditional to held-out documents.
    #[getter]
    fn doc_topic<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        self.require_fitted()?;
        Ok(self.theta.as_ref().unwrap().to_pyarray_bound(py))
    }

    /// Soft cluster assignment of held-out documents, shape
    /// ``(num_docs, num_topics)`` over the discovered (non-empty) clusters; rows
    /// sum to 1.
    ///
    /// `data` is a Corpus or a list of token lists. Each document is scored with
    /// the same Movie-Group-Process conditional the fit uses (Yin & Wang Eq. 4)
    /// against the *fitted* cluster counts, then restricted to the used clusters
    /// and renormalized — the held-out analog of the training `doc_topic`.
    /// Out-of-vocabulary words are dropped (they carry no evidence); a document
    /// with no in-vocabulary words falls back to the clusters' size prior. The
    /// fitted counts are not modified.
    fn transform<'py>(
        &self,
        py: Python<'py>,
        data: &Bound<'_, PyAny>,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        self.require_fitted()?;
        let model = self.model.as_ref().ok_or_else(|| {
            PyRuntimeError::new_err(
                "this GSDMM was loaded from a pre-transform save (no retained Gibbs \
                 state); refit to enable transform()",
            )
        })?;

        // Accept a Corpus (map its ids back to strings via its own vocab) or a raw
        // list of token lists, then realign to the fitted vocabulary.
        let docs_str: Vec<Vec<String>> = if let Ok(c) = data.extract::<Corpus>() {
            c.inner
                .docs
                .iter()
                .map(|d| {
                    d.iter()
                        .map(|&w| c.inner.id_to_word[w as usize].clone())
                        .collect()
                })
                .collect()
        } else {
            data.extract().map_err(|_| {
                PyValueError::new_err("transform() expects a Corpus or a list of token lists")
            })?
        };
        let id_docs = self.to_ids(&docs_str);

        // Score against the fitted state, then restrict to the used clusters and
        // renormalize — identical to how `fit` derives `doc_topic`.
        let dist = model.doc_cluster_dist(&id_docs);
        let used = model.used_clusters();
        let num_used = used.len();
        let mut out = Array2::<f64>::zeros((id_docs.len(), num_used));
        for (di, row) in dist.iter().enumerate() {
            let s: f64 = used.iter().map(|&old| row[old]).sum();
            if s > 0.0 {
                for (ni, &old) in used.iter().enumerate() {
                    out[[di, ni]] = row[old] / s;
                }
            } else if num_used > 0 {
                let u = 1.0 / num_used as f64;
                for ni in 0..num_used {
                    out[[di, ni]] = u;
                }
            }
        }
        Ok(out.to_pyarray_bound(py))
    }

    /// Hard cluster assignment of each document, shape ``(num_docs,)``; values in
    /// ``0..num_topics``. GSDMM gives each document a single cluster.
    #[getter]
    fn doc_cluster<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<i64>>> {
        self.require_fitted()?;
        let v: Vec<i64> = self.doc_cluster.iter().map(|&c| c as i64).collect();
        Ok(Array1::from(v).to_pyarray_bound(py))
    }
    /// The number of *non-empty* clusters discovered (≤ :attr:`max_topics`). This
    /// is what the Movie Group Process inferred from the data; the upper bound you
    /// constructed with is :attr:`max_topics`.
    #[getter]
    fn num_topics(&self) -> usize {
        self.num_used
    }

    /// The `K_max` cap the model was constructed with (the constructor's
    /// `num_topics` argument). Reported unambiguously here so the cap does not have
    /// to be read back through the `num_topics` getter, which returns the smaller
    /// *discovered* count once fitted (#717).
    #[getter]
    fn max_topics(&self) -> usize {
        self.k_max
    }
    #[getter]
    fn topic_names(&self) -> PyResult<Vec<String>> {
        self.require_fitted()?;
        Ok(self.topic_names.clone())
    }
    #[setter]
    fn set_topic_names(&mut self, names: Vec<String>) -> PyResult<()> {
        if names.len() != self.num_used {
            return Err(PyValueError::new_err(format!(
                "topic_names must have length {} (got {})",
                self.num_used,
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
            self.num_used,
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
        let tops = top_word_ids_phi(self.phi.as_ref().unwrap(), self.num_used, n);
        coherence_dispatch(
            py,
            self.corpus.as_ref().unwrap(),
            &tops,
            n,
            &coherence_type,
            texts,
        )
    }

    /// Save the fitted model to `path`. Reload with `GSDMM.load`.
    fn save(&self, path: &str) -> PyResult<()> {
        self.require_fitted()?;
        write_state(
            path,
            MODEL_TAG_GSDMM,
            &GsdmmState {
                k_max: self.k_max,
                alpha: self.alpha,
                beta: self.beta,
                seed: self.seed,
                fitted: self.fitted,
                num_used: self.num_used,
                phi: arr2_opt(&self.phi),
                theta: arr2_opt(&self.theta),
                doc_cluster: self.doc_cluster.clone(),
                corpus: self.corpus.clone(),
                trace: self.trace.clone(),
                topic_names: self.topic_names.clone(),
                model: self.model.clone(),
            },
        )
    }
    /// Load a model previously written by :meth:`save`.
    #[staticmethod]
    fn load(path: &str) -> PyResult<Self> {
        let s: GsdmmState = read_state(path, MODEL_TAG_GSDMM)?;
        let topic_names = if s.topic_names.is_empty() {
            (0..s.num_used).map(|i| format!("topic_{i}")).collect()
        } else {
            s.topic_names
        };
        Ok(GSDMM {
            k_max: s.k_max,
            alpha: s.alpha,
            beta: s.beta,
            seed: s.seed,
            fitted: s.fitted,
            num_used: s.num_used,
            topic_names,
            phi: arr2_back(s.phi)?,
            theta: arr2_back(s.theta)?,
            doc_cluster: s.doc_cluster,
            corpus: s.corpus,
            model: s.model,
            trace: s.trace,
        })
    }

    fn __repr__(&self) -> String {
        format!(
            "GSDMM(num_topics={}, k_max={}, fitted={})",
            self.num_used, self.k_max, self.fitted
        )
    }
}
