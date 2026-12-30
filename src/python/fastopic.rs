//! Adapted PyO3 bindings.
use super::*;

#[pyclass(module = "tbci")]
pub struct FASTopic {
    num_topics: usize,
    lr: f64,
    dt_alpha: f64,
    tw_alpha: f64,
    theta_temp: f64,
    em_tol: f64,
    sinkhorn_iters: usize,
    sinkhorn_tol: f64,
    seed: u64,
    fitted: bool,
    topic_names: Vec<String>,
    model: Option<crate::fastopic::FastopicModel>,
    id_to_word: Vec<String>,
    corpus: Option<corpus::Corpus>,
}

/// Serializable snapshot of a fitted FASTopic.
#[derive(serde::Serialize, serde::Deserialize)]
struct FastopicState {
    num_topics: usize,
    lr: f64,
    dt_alpha: f64,
    tw_alpha: f64,
    theta_temp: f64,
    em_tol: f64,
    sinkhorn_iters: usize,
    sinkhorn_tol: f64,
    seed: u64,
    fitted: bool,
    topic_names: Vec<String>,
    id_to_word: Vec<String>,
    corpus: Option<corpus::Corpus>,
    // Fitted model fields
    topic_word: Option<Vec<Vec<f64>>>,
    doc_topic: Option<Vec<Vec<f64>>>,
    topic_embeddings: Option<Vec<Vec<f64>>>,
    word_embeddings: Option<Vec<Vec<f64>>>,
    train_doc_embeddings: Option<Vec<Vec<f64>>>,
    loss_history: Option<Vec<f64>>,
    converged: Option<bool>,
    epochs_run: Option<usize>,
}

impl FASTopic {
    fn fitted_model(&self) -> PyResult<&crate::fastopic::FastopicModel> {
        self.model
            .as_ref()
            .ok_or_else(|| PyRuntimeError::new_err("model is not fitted yet; call fit() first"))
    }
}

/// Convert optional Python initial arrays into a validated shared initial state.
fn build_fastopic_init(
    te: Option<&Bound<'_, PyAny>>,
    we: Option<&Bound<'_, PyAny>>,
    tl: Option<&Bound<'_, PyAny>>,
    wl: Option<&Bound<'_, PyAny>>,
    k: usize,
    v: usize,
    h: usize,
) -> PyResult<Option<crate::fastopic::FastopicInit>> {
    if te.is_none() && we.is_none() && tl.is_none() && wl.is_none() {
        return Ok(None);
    }
    let topic_embeddings = match te {
        Some(obj) => {
            let arr = parse_features(obj)?;
            if arr.len() != k || arr.iter().any(|row| row.len() != h) {
                return Err(PyValueError::new_err(format!(
                    "init_topic_embeddings must have shape ({k}, {h})"
                )));
            }
            check_all_finite_2d("init_topic_embeddings", &arr)?;
            Some(arr)
        }
        None => None,
    };
    let word_embeddings = match we {
        Some(obj) => {
            let arr = parse_features(obj)?;
            if arr.len() != v || arr.iter().any(|row| row.len() != h) {
                return Err(PyValueError::new_err(format!(
                    "init_word_embeddings must have shape ({v}, {h})"
                )));
            }
            check_all_finite_2d("init_word_embeddings", &arr)?;
            Some(arr)
        }
        None => None,
    };
    let topic_logits = match tl {
        Some(obj) => {
            let arr: Vec<f64> = obj.extract()?;
            if arr.len() != k {
                return Err(PyValueError::new_err(format!(
                    "init_topic_logits must have length {k}"
                )));
            }
            if arr.iter().any(|x| !x.is_finite()) {
                return Err(PyValueError::new_err(
                    "init_topic_logits must all be finite",
                ));
            }
            Some(arr)
        }
        None => None,
    };
    let word_logits = match wl {
        Some(obj) => {
            let arr: Vec<f64> = obj.extract()?;
            if arr.len() != v {
                return Err(PyValueError::new_err(format!(
                    "init_word_logits must have length {v}"
                )));
            }
            if arr.iter().any(|x| !x.is_finite()) {
                return Err(PyValueError::new_err(
                    "init_word_logits must all be finite",
                ));
            }
            Some(arr)
        }
        None => None,
    };
    Ok(Some(crate::fastopic::FastopicInit {
        topic_embeddings,
        word_embeddings,
        topic_logits,
        word_logits,
    }))
}

#[pymethods]
impl FASTopic {
    /// The constructor configuration as a JSON-serialisable dict, keyword-named
    /// to match ``__init__`` (issue #400). ``em_tol`` is a deprecated alias for
    /// ``convergence_tol``, folded at construction, so it reports ``None`` here.
    #[getter]
    fn settings<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let d = PyDict::new_bound(py);
        d.set_item("num_topics", self.num_topics)?;
        d.set_item("lr", self.lr)?;
        d.set_item("dt_alpha", self.dt_alpha)?;
        d.set_item("tw_alpha", self.tw_alpha)?;
        d.set_item("theta_temp", self.theta_temp)?;
        d.set_item("convergence_tol", self.em_tol)?;
        d.set_item("sinkhorn_iters", self.sinkhorn_iters)?;
        d.set_item("sinkhorn_tol", self.sinkhorn_tol)?;
        d.set_item("seed", self.seed)?;
        d.set_item("em_tol", None::<f64>)?;
        Ok(d)
    }

    /// The random seed the model was constructed with.
    #[getter]
    fn seed(&self) -> u64 {
        self.seed
    }

    /// Create an unfitted model. `lr` drives the full-batch Adam optimizer;
    /// `dt_alpha`/`tw_alpha` are the inverse entropic regularizations for the
    /// doc-topic and topic-word transport (reference defaults 3.0 and 2.0);
    /// `theta_temp` is the inference temperature; `convergence_tol` stops on the relative
    /// loss change. `sinkhorn_iters` caps each Sinkhorn solve and `sinkhorn_tol` stops
    /// it early on the L1 marginal error, matching the reference's `stop_thr` /
    /// `OT_max_iter` (BobXWu/FASTopic `_ETP.py`; `sinkhorn_tol<=0` forces the full
    /// `sinkhorn_iters`). The previous default `sinkhorn_tol=1e-4` was far tighter
    /// than the reference and never tripped on large vocabularies, so the topic-word
    /// plan always ran to the old 50-iteration cap. Pass `iters` to :meth:`fit` to
    /// set the number of training epochs.
    ///
    /// `num_topics` is the number of topics K; `seed` seeds the RNG. `em_tol` is a
    /// deprecated alias for `convergence_tol`.
    #[new]
    #[pyo3(signature = (num_topics, *, lr=0.002, learning_rate=None, dt_alpha=3.0, DT_alpha=None,
                        tw_alpha=2.0, TW_alpha=None, theta_temp=1.0, convergence_tol=0.0,
                        sinkhorn_iters=5000, OT_max_iter=None, sinkhorn_tol=5e-3, stop_thr=None,
                        seed=13, em_tol=None))]
    #[allow(clippy::too_many_arguments)]
    #[allow(non_snake_case)]
    fn new(
        py: Python<'_>,
        #[pyo3(from_py_with = "py_num_topics")] num_topics: usize,
        lr: f64,
        learning_rate: Option<f64>,
        dt_alpha: f64,
        DT_alpha: Option<f64>,
        tw_alpha: f64,
        TW_alpha: Option<f64>,
        theta_temp: f64,
        convergence_tol: f64,
        sinkhorn_iters: usize,
        OT_max_iter: Option<usize>,
        sinkhorn_tol: f64,
        stop_thr: Option<f64>,
        seed: u64,
        em_tol: Option<f64>,
    ) -> PyResult<Self> {
        let lr = learning_rate.unwrap_or(lr);
        let dt_alpha = DT_alpha.unwrap_or(dt_alpha);
        let tw_alpha = TW_alpha.unwrap_or(tw_alpha);
        let sinkhorn_iters = OT_max_iter.unwrap_or(sinkhorn_iters);
        let sinkhorn_tol = stop_thr.unwrap_or(sinkhorn_tol);
        let convergence_tol = if let Some(old_val) = em_tol {
            let warnings = py.import_bound("warnings")?;
            warnings.call_method1(
                "warn",
                (
                    "FASTopic(em_tol=) is deprecated; use convergence_tol= instead",
                    py.get_type_bound::<pyo3::exceptions::PyDeprecationWarning>(),
                    2_i32,
                ),
            )?;
            if (convergence_tol - 1e-6_f64).abs() > f64::EPSILON {
                convergence_tol
            } else {
                old_val
            }
        } else {
            convergence_tol
        };
        if num_topics < 2 {
            return Err(PyValueError::new_err("need at least 2 topics"));
        }
        ensure_finite_pos("theta_temp", theta_temp)?;
        // #481-class guards: a NaN/+inf alpha flows into `log_k = -alpha*cost` and
        // produces NaN transport plans -> NaN topics; a non-finite lr poisons Adam.
        ensure_finite_pos("dt_alpha", dt_alpha)?;
        ensure_finite_pos("tw_alpha", tw_alpha)?;
        ensure_finite_pos("lr", lr)?;
        // Guard-parity with the other *_tol params (#517): these feed only
        // comparison-based early-stops (NaN disables early stopping; +inf would
        // instead trip it after one step), so this is a consistency guard, not a
        // #481 NaN-topic hazard. The fit-time `convergence_tol` override is guarded
        // the same way below.
        ensure_finite_nonneg("convergence_tol", convergence_tol)?;
        ensure_finite_nonneg("sinkhorn_tol", sinkhorn_tol)?;
        Ok(FASTopic {
            num_topics,
            lr,
            dt_alpha,
            tw_alpha,
            theta_temp,
            em_tol: convergence_tol,
            sinkhorn_iters,
            sinkhorn_tol,
            seed,
            fitted: false,
            topic_names: Vec::new(),
            model: None,
            id_to_word: Vec::new(),
            corpus: None,
        })
    }

    /// Fit on `data` (a Corpus or list of token lists) with `doc_embeddings`
    /// (`(num_docs, E)`), one frozen row per document. The vocabulary is taken from
    /// the corpus; FASTopic learns the word embeddings itself, so none are passed.
    /// `iters` sets the number of training epochs (default 200).
    /// `convergence_tol` overrides the constructor value for this run (when given).
    /// `progress` is an optional `(iteration, total, info)` callback for a live
    /// progress bar (see `tbci.progress`); omitted, a bar shows in an interactive terminal.
    #[pyo3(signature = (data, doc_embeddings=None, *, epochs=None, iters=None, learning_rate=None,
                        preset_doc_embeddings=None, convergence_tol=None,
                        init_topic_embeddings=None, init_word_embeddings=None,
                        init_topic_logits=None, init_word_logits=None, progress=None))]
    #[allow(clippy::too_many_arguments)]
    fn fit(
        mut slf: PyRefMut<'_, Self>,
        py: Python<'_>,
        data: &Bound<'_, PyAny>,
        doc_embeddings: Option<&Bound<'_, PyAny>>,
        epochs: Option<usize>,
        iters: Option<usize>,
        learning_rate: Option<f64>,
        preset_doc_embeddings: Option<&Bound<'_, PyAny>>,
        convergence_tol: Option<f64>,
        init_topic_embeddings: Option<&Bound<'_, PyAny>>,
        init_word_embeddings: Option<&Bound<'_, PyAny>>,
        init_topic_logits: Option<&Bound<'_, PyAny>>,
        init_word_logits: Option<&Bound<'_, PyAny>>,
        progress: Option<PyObject>,
    ) -> PyResult<Py<Self>> {
        if let Some(t) = convergence_tol {
            // Guard-parity (#517): the fit-time override must satisfy the same
            // finite/non-negative contract as the constructor value.
            ensure_finite_nonneg("convergence_tol", t)?;
        }
        let tol = convergence_tol.unwrap_or(slf.em_tol);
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
        let doc_emb_arg = match (doc_embeddings, preset_doc_embeddings) {
            (Some(a), _) => a,
            (None, Some(b)) => b,
            (None, None) => {
                return Err(PyValueError::new_err(
                    "fit() requires doc_embeddings or preset_doc_embeddings",
                ))
            }
        };
        let doc_emb = parse_features(doc_emb_arg)?;
        if doc_emb.len() != corpus.num_docs() {
            return Err(PyValueError::new_err(format!(
                "doc_embeddings has {} rows but corpus has {} documents",
                doc_emb.len(),
                corpus.num_docs()
            )));
        }
        check_all_finite_2d("doc_embeddings", &doc_emb)?;
        let num_types = corpus.num_types();
        if num_types < slf.num_topics {
            return Err(PyValueError::new_err(
                "vocabulary must have at least num_topics words",
            ));
        }
        slf.id_to_word = corpus.id_to_word.clone();
        let docs_ids = corpus.docs.clone();
        let ep = epochs.or(iters).unwrap_or(200);
        let lr_fit = learning_rate.unwrap_or(slf.lr);

        let (k, lr, dta, twa, tt, et, si, st) = (
            slf.num_topics,
            lr_fit,
            slf.dt_alpha,
            slf.tw_alpha,
            slf.theta_temp,
            tol,
            slf.sinkhorn_iters,
            slf.sinkhorn_tol,
        );
        let init = build_fastopic_init(
            init_topic_embeddings,
            init_word_embeddings,
            init_topic_logits,
            init_word_logits,
            k,
            num_types,
            doc_emb[0].len(),
        )?;
        let mut rng = ChaCha8Rng::seed_from_u64(slf.seed);
        let progress = resolve_progress(py, progress, "FASTopic")?;
        let model = py.allow_threads(move || {
            let mut on_progress = on_progress_ll(&progress);
            crate::fastopic::fit_fastopic(
                &docs_ids,
                &doc_emb,
                k,
                num_types,
                ep,
                lr,
                dta,
                twa,
                tt,
                et,
                si,
                st,
                init,
                &mut on_progress,
                &mut rng,
            )
        });
        reraise_if_interrupted(py)?;
        slf.topic_names = (0..slf.num_topics).map(|i| format!("topic_{i}")).collect();
        slf.model = Some(model);
        slf.corpus = Some(corpus);
        slf.fitted = true;
        Ok(slf.into())
    }

    #[getter]
    fn num_topics(&self) -> usize {
        self.num_topics
    }
    /// Topic-word matrix beta (num_topics, vocab), each row a distribution.
    #[getter]
    fn topic_word<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        Ok(vecs_to_arr2(&self.fitted_model()?.topic_word).to_pyarray_bound(py))
    }
    /// Document-topic proportions theta (num_docs, num_topics).
    #[getter]
    fn doc_topic<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        Ok(vecs_to_arr2(&self.fitted_model()?.doc_topic).to_pyarray_bound(py))
    }
    /// Topic embeddings (num_topics, E), the learned topic points.
    #[getter]
    fn topic_embeddings<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        Ok(vecs_to_arr2(&self.fitted_model()?.topic_embeddings).to_pyarray_bound(py))
    }
    /// Word embeddings (vocab, E), learned in the document-embedding space.
    #[getter]
    fn word_embeddings<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        Ok(vecs_to_arr2(&self.fitted_model()?.word_embeddings).to_pyarray_bound(py))
    }
    /// The training loss at each epoch.
    #[getter]
    fn loss_history(&self) -> PyResult<Vec<f64>> {
        Ok(self.fitted_model()?.loss_history.clone())
    }
    /// :func:`topica.stop_reason` turns this flag into a plain-language summary of
    /// why the fit stopped (tolerance met, ``iters`` cap hit, or no early-stop
    /// criterion for this model).
    #[getter]
    fn converged(&self) -> PyResult<bool> {
        Ok(self.fitted_model()?.converged)
    }
    /// Alias of :attr:`converged` under the name that says what the flag means:
    /// True only if the fit early-stopped on `convergence_tol`; False when the
    /// full `iters` ran. `converged` is kept as an alias (issue #755).
    /// :func:`topica.stop_reason` turns this flag into a plain-language summary of
    /// why the fit stopped (tolerance met, ``iters`` cap hit, or no early-stop
    /// criterion for this model).
    #[getter]
    fn early_stopped(&self) -> PyResult<bool> {
        Ok(self.fitted_model()?.converged)
    }
    /// Uniform convergence trace: ``(epoch, negative_loss)`` pairs. The
    /// objective is the negated OT loss (so higher = better), indexed from 1.
    #[getter]
    fn fit_history(&self) -> PyResult<Vec<(usize, f64)>> {
        Ok(self
            .fitted_model()?
            .loss_history
            .iter()
            .enumerate()
            .map(|(i, &l)| (i + 1, -l))
            .collect())
    }
    #[getter]
    fn topic_names(&self) -> PyResult<Vec<String>> {
        self.fitted_model()?;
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
        self.fitted_model()?;
        Ok(self.id_to_word.clone())
    }
    /// Document names from the training corpus, in corpus order.
    #[getter]
    fn doc_names(&self) -> PyResult<Vec<String>> {
        self.fitted_model()?;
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
        let m = self.fitted_model()?;
        let phi = vecs_to_arr2(&m.topic_word);
        topic_words_helper(
            py,
            &phi,
            &self.id_to_word,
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
        let m = self.fitted_model()?;
        let phi = vecs_to_arr2(&m.topic_word);
        let tops = top_word_ids_phi(&phi, self.num_topics, n);
        coherence_dispatch(
            py,
            self.corpus.as_ref().unwrap(),
            &tops,
            n,
            &coherence_type,
            texts,
        )
    }

    /// Held-out topic proportions for new documents from their embeddings
    /// (`(n, E)`): the reference's distance-softmax over the fitted topic
    /// embeddings, normalized by the training documents. `data` is accepted but
    /// not used (for API consistency with the other embedding models);
    /// `doc_embeddings` is required. Returns `(n, num_topics)`.
    #[pyo3(signature = (data=None, doc_embeddings=None))]
    fn transform<'py>(
        &self,
        py: Python<'py>,
        data: Option<&Bound<'py, PyAny>>,
        doc_embeddings: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let _ = data;
        let de_obj = doc_embeddings
            .ok_or_else(|| PyValueError::new_err("FASTopic.transform requires doc_embeddings"))?;
        let m = self.fitted_model()?;
        let doc_emb = parse_features(de_obj)?;
        Ok(vecs_to_arr2(&m.transform(&doc_emb)).to_pyarray_bound(py))
    }

    /// Fit, then return the document-topic proportions (`fit_transform`).
    /// `doc_embeddings` is the ``(num_docs, E)`` matrix of frozen document
    /// embeddings, one row per document; FASTopic learns the word embeddings
    /// itself.
    #[pyo3(signature = (data, doc_embeddings))]
    fn fit_transform<'py>(
        slf: PyRefMut<'_, Self>,
        py: Python<'py>,
        data: &Bound<'py, PyAny>,
        doc_embeddings: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let fitted = Self::fit(
            slf,
            py,
            data,
            Some(doc_embeddings),
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
        )?;
        Ok(vecs_to_arr2(&fitted.bind(py).borrow().fitted_model()?.doc_topic).to_pyarray_bound(py))
    }

    /// Save the fitted model to `path` (topica's binary format).
    fn save(&self, path: &str) -> PyResult<()> {
        let m = self.fitted_model()?;
        write_state(
            path,
            MODEL_TAG_FASTOPIC,
            &FastopicState {
                num_topics: self.num_topics,
                lr: self.lr,
                dt_alpha: self.dt_alpha,
                tw_alpha: self.tw_alpha,
                theta_temp: self.theta_temp,
                em_tol: self.em_tol,
                sinkhorn_iters: self.sinkhorn_iters,
                sinkhorn_tol: self.sinkhorn_tol,
                seed: self.seed,
                fitted: self.fitted,
                topic_names: self.topic_names.clone(),
                id_to_word: self.id_to_word.clone(),
                corpus: self.corpus.clone(),
                topic_word: Some(m.topic_word.clone()),
                doc_topic: Some(m.doc_topic.clone()),
                topic_embeddings: Some(m.topic_embeddings.clone()),
                word_embeddings: Some(m.word_embeddings.clone()),
                train_doc_embeddings: Some(m.train_doc_embeddings.clone()),
                loss_history: Some(m.loss_history.clone()),
                converged: Some(m.converged),
                epochs_run: Some(m.epochs_run),
            },
        )
    }

    /// Load a model previously written by :meth:`save`.
    #[staticmethod]
    fn load(path: &str) -> PyResult<Self> {
        let s: FastopicState = read_state(path, MODEL_TAG_FASTOPIC)?;
        let model = if s.fitted && s.topic_word.is_some() {
            Some(crate::fastopic::FastopicModel {
                num_topics: s.num_topics,
                num_types: s.id_to_word.len(),
                topic_word: s.topic_word.unwrap_or_default(),
                doc_topic: s.doc_topic.unwrap_or_default(),
                topic_embeddings: s.topic_embeddings.unwrap_or_default(),
                word_embeddings: s.word_embeddings.unwrap_or_default(),
                train_doc_embeddings: s.train_doc_embeddings.unwrap_or_default(),
                theta_temp: s.theta_temp,
                loss_history: s.loss_history.unwrap_or_default(),
                converged: s.converged.unwrap_or(false),
                epochs_run: s.epochs_run.unwrap_or(0),
            })
        } else {
            None
        };
        Ok(FASTopic {
            num_topics: s.num_topics,
            lr: s.lr,
            dt_alpha: s.dt_alpha,
            tw_alpha: s.tw_alpha,
            theta_temp: s.theta_temp,
            em_tol: s.em_tol,
            sinkhorn_iters: s.sinkhorn_iters,
            sinkhorn_tol: s.sinkhorn_tol,
            seed: s.seed,
            fitted: s.fitted,
            topic_names: s.topic_names,
            id_to_word: s.id_to_word,
            corpus: s.corpus,
            model,
        })
    }

    fn __repr__(&self) -> String {
        format!(
            "FASTopic(num_topics={}, fitted={})",
            self.num_topics, self.fitted
        )
    }
}

// ---------------------------------------------------------------------------
// KeyATM: keyword-assisted topic model (Eshima, Imai & Sasaki 2024)
// ---------------------------------------------------------------------------

