//! Python bindings for the hierarchy models: Pachinko Allocation (PA) and
//! hierarchical LDA (HLDA). Extracted from `mod.rs` (issue #385); shared helpers,
//! type aliases, and the save-format tags stay in `mod.rs` and are reached via
//! `use super::*`. No public API change: both classes are still registered in the
//! `#[pymodule]` fn and imported as `topica.PA` / `topica.HLDA`.

use super::*;
use numpy::{PyArray1, PyArray2};
use pyo3::types::PyDict;
use rand_chacha::rand_core::SeedableRng;
use rand_chacha::ChaCha8Rng;

#[derive(serde::Serialize, serde::Deserialize)]
struct PaState {
    num_super: usize,
    num_sub: usize,
    alpha: f64,
    beta: f64,
    seed: u64,
    fitted: bool,
    phi: Option<Arr2>,
    theta: Option<Arr2>,
    super_sub: Option<Arr2>,
    // NOTE: the save format is positional bincode, so `#[serde(default)]` is inert
    // for this mid-struct field -- a genuine pre-#526 save does not round-trip to
    // `doc_super = None`, it fails to deserialize (the trailing bytes misalign).
    // The default only helps a JSON/self-describing reader. The `doc_super` getter
    // therefore returns a clean error (not a panic) if it ever sees `None`.
    #[serde(default)]
    doc_super: Option<Arr2>,
    corpus: Option<corpus::Corpus>,
    #[serde(default)]
    topic_names: Vec<String>,
    #[serde(default)]
    log_likelihood_history: Vec<(usize, f64)>,
    #[serde(default)]
    converged: bool,
    // Appended last with a default so older self-describing saves still load; the
    // positional bincode format cannot round-trip a genuine pre-threading save
    // regardless (see the `doc_super` note above), so this is only a soft default.
    #[serde(default = "default_num_threads")]
    num_threads: usize,
}

fn default_num_threads() -> usize {
    1
}
#[derive(serde::Serialize, serde::Deserialize)]
struct HldaState {
    depth: usize,
    gamma: f64,
    eta: f64,
    // Scalar alpha, retained positionally for old-save compatibility: it stores the
    // symmetric value (alpha_vec[0]). The full per-level vector lives in the
    // appended `alpha_vec`; an old save has an empty `alpha_vec` and is broadcast
    // from this scalar on load.
    alpha: f64,
    seed: u64,
    fitted: bool,
    num_nodes: usize,
    node_topic_word: Option<Arr2>,
    node_levels: Vec<usize>,
    node_parents: Vec<i64>,
    doc_paths: Vec<Vec<usize>>,
    corpus: Option<corpus::Corpus>,
    #[serde(default)]
    topic_names: Vec<String>,
    // Level-prior fields (#611). Appended with serde defaults so a self-describing
    // reader tolerates their absence; the positional bincode save format cannot
    // actually round-trip a genuine pre-#611 payload (trailing bytes misalign), so
    // these defaults only help the JSON path — a real old save is reconstructed via
    // the scalar-alpha fallback in `load`, not by deserializing these fields.
    #[serde(default)]
    alpha_vec: Vec<f64>,
    #[serde(default)]
    level_prior: Option<String>,
    #[serde(default)]
    gem_mean: Option<f64>,
    #[serde(default)]
    gem_scale: Option<f64>,
}

// ---------------------------------------------------------------------------
// PA: Pachinko Allocation Model (super-/sub-topic hierarchy)
// ---------------------------------------------------------------------------

/// Pachinko Allocation Model (Li & McCallum 2006): a DAG of `num_super`
/// super-topics over `num_sub` shared sub-topics over words, capturing topic
/// *correlations* — `super_sub` reports which sub-topics each super-topic groups
/// together. Collapsed Gibbs over (super, sub) pairs.
///
/// Behavioral differences from MALLET's PAM, worth knowing (#497): the default
/// `alpha = 0.1` is much smaller than MALLET's effective ~50/num_super super
/// prior, which (with the single-super-topic commitment at init) makes documents
/// commit hard to their initial super-topic early — the intended "give the super
/// layer something to specialize on" design, but a real difference. α_s is
/// re-estimated only over the final quarter of sweeps (vs MALLET's periodic
/// post-burn-in optimization), so short runs adapt little. `doc_topic` is the
/// doc->sub marginal, floored by `alpha` (the doc->super prior; there is no
/// canonical PAM doc->sub prior).
#[pyclass(module = "tbci")]
pub struct PA {
    num_super: usize,
    num_sub: usize,
    alpha: f64,
    beta: f64,
    seed: u64,
    // Default AD-LDA worker count; `fit(num_threads=)` overrides it per call.
    // `1` is the exact serial path.
    num_threads: usize,
    fitted: bool,
    topic_names: Vec<String>,
    phi: Option<Array2<f64>>,       // num_sub × V
    theta: Option<Array2<f64>>,     // num_docs × num_sub
    super_sub: Option<Array2<f64>>, // num_super × num_sub
    doc_super: Option<Array2<f64>>, // num_docs × num_super
    corpus: Option<corpus::Corpus>,
    // Thinned MCMC θ snapshots (num_draws, num_docs, num_sub), f32; None when
    // keep_theta_draws=False. Sub-topic proportions marginalized over super-topics.
    theta_draws: Option<Array3<f32>>,
    log_likelihood_history: Vec<(usize, f64)>,
    converged: bool,
}

impl PA {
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
impl PA {
    /// The random seed the model was constructed with.
    #[getter]
    fn seed(&self) -> u64 {
        self.seed
    }

    /// The constructor configuration as a JSON-serialisable dict, keyword-named
    /// to match ``__init__`` (issue #400).
    #[getter]
    fn settings<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let d = PyDict::new_bound(py);
        d.set_item("num_super", self.num_super)?;
        d.set_item("num_sub", self.num_sub)?;
        d.set_item("alpha", self.alpha)?;
        d.set_item("beta", self.beta)?;
        d.set_item("seed", self.seed)?;
        d.set_item("num_threads", self.num_threads)?;
        Ok(d)
    }

    /// Create an unfitted model with `num_super` super-topics and `num_sub`
    /// sub-topics (the sub-topics are the word-level topics).
    /// `alpha` is the symmetric Dirichlet prior on each document's distribution
    /// over super-topics; `beta` is the topic-word Dirichlet smoothing; `seed`
    /// seeds the Gibbs RNG. `num_threads` `>1` runs the collapsed-Gibbs sweep as
    /// MALLET-style approximate-parallel AD-LDA (documents partitioned across
    /// workers sampling private sub-topic→word count copies, then merged;
    /// deterministic for a fixed `num_threads`+`seed`); `1` is the exact serial
    /// path. `fit(num_threads=)` overrides it per call.
    #[new]
    #[pyo3(signature = (num_super, num_sub, *, alpha=0.1, beta=0.01, seed=13, num_threads=1))]
    fn new(
        #[pyo3(from_py_with = "py_num_super")] num_super: usize,
        #[pyo3(from_py_with = "py_num_sub")] num_sub: usize,
        alpha: f64,
        beta: f64,
        seed: u64,
        num_threads: usize,
    ) -> PyResult<Self> {
        if num_super < 1 || num_sub < 2 {
            return Err(PyValueError::new_err(
                "num_super must be >= 1 and num_sub >= 2",
            ));
        }
        if !finite_pos(alpha) || !finite_pos(beta) {
            return Err(PyValueError::new_err("alpha and beta must be > 0"));
        }
        Ok(PA {
            num_super,
            num_sub,
            alpha,
            beta,
            seed,
            num_threads: num_threads.max(1),
            fitted: false,
            topic_names: Vec::new(),
            phi: None,
            theta: None,
            super_sub: None,
            doc_super: None,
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
    /// (`None` = constructor value); `>1` runs the collapsed-Gibbs sweep as
    /// approximate-parallel AD-LDA (deterministic for a fixed `num_threads`+`seed`),
    /// `1` is the exact serial path.
    /// `progress` is an optional per-sweep callback `callback(iteration, total, {})`
    /// (no per-sweep metric); `True`/`False` force/suppress the default
    /// `tbci.progress()` bar (raising in it aborts the fit).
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
        ensure_finite_nonneg("convergence_tol", convergence_tol)?;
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
        let (s, k, a, b) = (slf.num_super, slf.num_sub, slf.alpha, slf.beta);
        // fit()-level num_threads overrides the constructor default for this run.
        let num_threads = num_threads.unwrap_or(slf.num_threads).max(1);

        let draws_opts = keyatm::ThetaDrawOpts::new(keep_theta_draws, num_theta_draws, iters);
        warn_theta_draw_memory(py, keep_theta_draws, num_theta_draws, num_docs, k)?;

        let mut rng = Pcg64Mcg::seed_from_u64(slf.seed);
        let progress = resolve_progress(py, progress, "PA")?;
        let (model, ll_history, converged_flag, corpus) = py.allow_threads(move || {
            let mut on_progress = on_progress_bare(&progress);
            let (m, hist, conv) = pa::fit_pam_with_draws(
                &corpus.docs,
                num_types,
                s,
                k,
                a,
                b,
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
        slf.phi = Some(vecs_to_arr2(&model.topic_word()));
        slf.theta = Some(vecs_to_arr2(&model.doc_topic()));
        slf.super_sub = Some(vecs_to_arr2(&model.super_sub()));
        slf.doc_super = Some(vecs_to_arr2(&model.doc_super()));
        slf.topic_names = (0..slf.num_sub).map(|i| format!("topic_{i}")).collect();
        slf.log_likelihood_history = ll_history;
        slf.converged = converged_flag;
        slf.corpus = Some(corpus);
        slf.fitted = true;
        Ok(slf.into())
    }

    /// Sub-topic word distributions, shape ``(num_sub, num_words)``.
    #[getter]
    fn topic_word<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        self.require_fitted()?;
        Ok(self.phi.as_ref().unwrap().to_pyarray_bound(py))
    }
    /// Document × sub-topic proportions, shape ``(num_docs, num_sub)``.
    #[getter]
    fn doc_topic<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        self.require_fitted()?;
        Ok(self.theta.as_ref().unwrap().to_pyarray_bound(py))
    }
    /// The symmetric sub-topic Dirichlet prior α, broadcast to the columns of
    /// :attr:`doc_topic`, shape ``(num_sub,)``. Marks PA as a Dirichlet model for
    /// :func:`topica.effects.composition_theta`.
    #[getter]
    fn alpha<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<f64>>> {
        self.require_fitted()?;
        Ok(Array1::from(vec![self.alpha; self.num_sub]).to_pyarray_bound(py))
    }
    /// Thinned MCMC θ snapshots, shape ``(num_draws, num_docs, num_sub)``,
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
    /// Super-topic → sub-topic association, shape ``(num_super, num_sub)``; row s
    /// shows which sub-topics super-topic s groups together (the correlations).
    #[getter]
    fn super_sub<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        self.require_fitted()?;
        Ok(self.super_sub.as_ref().unwrap().to_pyarray_bound(py))
    }
    /// Document × super-topic proportions, shape ``(num_docs, num_super)``; row d
    /// is document d's posterior-mean mixture over super-topics (``n_ds + alpha``
    /// normalized). This is the doc→super analogue of :attr:`doc_topic` (the
    /// doc→sub marginal) and the per-document companion to :attr:`super_sub` (the
    /// global super→sub association), for per-document super-topic correlation
    /// analysis (#497).
    #[getter]
    fn doc_super<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        self.require_fitted()?;
        // `fitted` does not by itself guarantee `doc_super` is present: a model
        // saved before #526 has no `doc_super` in its state. Return a clean error
        // rather than unwrap-panicking on that (already-degraded) path.
        let ds = self.doc_super.as_ref().ok_or_else(|| {
            PyRuntimeError::new_err(
                "doc_super is unavailable; this model was saved before doc_super \
                 existed -- refit to populate it",
            )
        })?;
        Ok(ds.to_pyarray_bound(py))
    }
    #[getter]
    fn num_super(&self) -> usize {
        self.num_super
    }
    #[getter]
    fn num_sub(&self) -> usize {
        self.num_sub
    }
    /// Alias for `num_sub` (the word-level topics).
    #[getter]
    fn num_topics(&self) -> usize {
        self.num_sub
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
    #[getter]
    fn topic_names(&self) -> PyResult<Vec<String>> {
        self.require_fitted()?;
        Ok(self.topic_names.clone())
    }
    #[setter]
    fn set_topic_names(&mut self, names: Vec<String>) -> PyResult<()> {
        if names.len() != self.num_sub {
            return Err(PyValueError::new_err(format!(
                "topic_names must have length {} (got {})",
                self.num_sub,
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
            self.num_sub,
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
        let tops = top_word_ids_phi(self.phi.as_ref().unwrap(), self.num_sub, n);
        coherence_dispatch(
            py,
            self.corpus.as_ref().unwrap(),
            &tops,
            n,
            &coherence_type,
            texts,
        )
    }

    /// Save the fitted model to `path`. Reload with `PA.load`.
    fn save(&self, path: &str) -> PyResult<()> {
        self.require_fitted()?;
        write_state(
            path,
            MODEL_TAG_PA,
            &PaState {
                num_super: self.num_super,
                num_sub: self.num_sub,
                alpha: self.alpha,
                beta: self.beta,
                seed: self.seed,
                fitted: self.fitted,
                phi: arr2_opt(&self.phi),
                theta: arr2_opt(&self.theta),
                super_sub: arr2_opt(&self.super_sub),
                doc_super: arr2_opt(&self.doc_super),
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
        let s: PaState = read_state(path, MODEL_TAG_PA)?;
        let topic_names = if s.topic_names.is_empty() {
            (0..s.num_sub).map(|i| format!("topic_{i}")).collect()
        } else {
            s.topic_names
        };
        Ok(PA {
            num_super: s.num_super,
            num_sub: s.num_sub,
            alpha: s.alpha,
            beta: s.beta,
            seed: s.seed,
            num_threads: s.num_threads.max(1),
            fitted: s.fitted,
            topic_names,
            phi: arr2_back(s.phi)?,
            theta: arr2_back(s.theta)?,
            super_sub: arr2_back(s.super_sub)?,
            doc_super: arr2_back(s.doc_super)?,
            corpus: s.corpus,
            theta_draws: None,
            log_likelihood_history: s.log_likelihood_history,
            converged: s.converged,
        })
    }

    /// Infer sub-topic proportions for new, unseen documents under the fitted
    /// model (sklearn-style ``transform``). Holds the fitted sub-topic–word
    /// distributions fixed and runs collapsed Gibbs to infer θ over the
    /// ``num_sub`` sub-topics for each document. Returns shape
    /// ``(num_new_docs, num_sub)`` with rows summing to 1.
    ///
    /// **Approximation:** held-out inference projects directly onto the
    /// fitted sub-topics, marginalizing the super-topic layer. The
    /// super-topic assignments are a training-time device and are not
    /// re-estimated for new documents.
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
        let alpha = vec![self.alpha; self.num_sub];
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
            "PA(num_super={}, num_sub={}, fitted={})",
            self.num_super, self.num_sub, self.fitted
        )
    }
}

// ---------------------------------------------------------------------------
// HLDA: Hierarchical LDA (nested CRP topic tree)
// ---------------------------------------------------------------------------

