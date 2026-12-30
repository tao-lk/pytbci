//! Python bindings for MTM, RollingLDA, ECRTM, TSCTM, DecTM and CFDTM.

use super::*;
use crate::rolling_lda::ChunkInfo;
use numpy::{PyArray1, PyArray2, PyArray3};
use pyo3::types::{PyDict, PyList, PyType};
use rand_chacha::rand_core::SeedableRng;
use rand_chacha::ChaCha8Rng;
use rayon::prelude::*;
use std::collections::HashMap;

#[derive(Clone, serde::Serialize, serde::Deserialize)]
struct StoredModel {
    name: String,
    num_topics: usize,
    num_types: usize,
    topic_word: Vec<Vec<f64>>,
    doc_topic: Vec<Vec<f64>>,
    topic_word_over_time: Option<Vec<Vec<Vec<f64>>>>,
    bound_history: Vec<f64>,
    epochs_run: usize,
    converged: bool,
    chunk_info: Vec<ChunkInfo>,
    active_vocab: Vec<usize>,
}

#[derive(Clone, serde::Serialize, serde::Deserialize)]
struct ExtConfig {
    alpha: f64,
    beta: f64,
    iters: usize,
    seed: u64,
    num_threads: usize,
    hidden_size: usize,
    dropout: f64,
    batch_size: usize,
    lr: f64,
    tol: f64,
    temperature: f64,
    weight_contrast: f64,
    beta_temp: f64,
    weight_loss_ecr: f64,
    sinkhorn_alpha: f64,
    sinkhorn_max_iter: usize,
    eta_hidden_size: usize,
    eta_nlayers: usize,
    delta: f64,
    embed_size: usize,
    wdecay: f64,
    memory_chunks: usize,
    vocab_abs: usize,
    vocab_rel: f64,
    vocab_fallback: usize,
    doc_abs: usize,
    memory_fallback: usize,
    backend: String,
    device: String,
}

#[derive(Clone, serde::Serialize, serde::Deserialize)]
struct ExtState {
    kind: String,
    num_topics: usize,
    config: ExtConfig,
    fitted: bool,
    topic_names: Vec<String>,
    corpus: Option<corpus::Corpus>,
    model: Option<StoredModel>,
}

struct Core {
    kind: String,
    num_topics: usize,
    config: ExtConfig,
    fitted: Option<StoredModel>,
    corpus: Option<corpus::Corpus>,
    topic_names: Vec<String>,
}

impl Core {
    fn new(kind: &str, num_topics: usize, config: ExtConfig) -> PyResult<Self> {
        if num_topics < 2 {
            return Err(PyValueError::new_err("num_topics must be >= 2"));
        }
        if !matches!(config.backend.as_str(), "rust" | "auto" | "torch") {
            return Err(PyValueError::new_err(
                "backend must be 'rust', 'auto' or 'torch'",
            ));
        }
        Ok(Core {
            kind: kind.to_string(),
            num_topics,
            config,
            fitted: None,
            corpus: None,
            topic_names: (0..num_topics).map(|i| format!("topic_{i}")).collect(),
        })
    }
    fn fitted_model(&self) -> PyResult<&StoredModel> {
        self.fitted
            .as_ref()
            .ok_or_else(|| PyRuntimeError::new_err("model is not fitted yet; call fit() first"))
    }
}

fn map_to_vocab(corpus: &corpus::Corpus, data: &Bound<'_, PyAny>) -> PyResult<Vec<Vec<u32>>> {
    let index: HashMap<&str, u32> = corpus
        .id_to_word
        .iter()
        .enumerate()
        .map(|(i, w)| (w.as_str(), i as u32))
        .collect();
    let str_docs: Vec<Vec<String>> = if let Ok(c) = data.extract::<Corpus>() {
        c.inner
            .docs
            .iter()
            .map(|doc| {
                doc.iter()
                    .map(|&wid| c.inner.id_to_word[wid as usize].clone())
                    .collect()
            })
            .collect()
    } else {
        data.extract::<Vec<Vec<String>>>().map_err(|_| {
            PyValueError::new_err("expected a Corpus or a list of token lists (list[list[str]])")
        })?
    };
    Ok(str_docs
        .into_iter()
        .map(|doc| {
            doc.iter()
                .filter_map(|w| index.get(w.as_str()).copied())
                .collect()
        })
        .collect())
}

fn build_corpus(data: &Bound<'_, PyAny>) -> PyResult<corpus::Corpus> {
    if let Ok(c) = data.extract::<Corpus>() {
        Ok(c.inner)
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
        )
        .map(|(c, _)| c)
    }
}

fn doc_terms(doc: &[u32]) -> Vec<Vec<u32>> {
    if doc.len() >= 2 {
        doc.windows(2).map(|w| vec![w[0], w[1]]).collect()
    } else if doc.len() == 1 {
        vec![vec![doc[0]]]
    } else {
        Vec::new()
    }
}

fn infer_theta(docs: &[Vec<u32>], phi: &[Vec<f64>], k: usize, iters: usize) -> Vec<Vec<f64>> {
    let v = phi.first().map(|r| r.len()).unwrap_or(0);
    let mut out = Vec::with_capacity(docs.len());
    for doc in docs {
        let words: Vec<usize> = doc
            .iter()
            .map(|&w| w as usize)
            .filter(|&w| w < v)
            .collect();
        if words.is_empty() {
            out.push(vec![1.0 / k as f64; k]);
            continue;
        }
        let mut theta = vec![1.0 / k as f64; k];
        for _ in 0..iters.max(1) {
            let mut counts = vec![0.0f64; k];
            for &w in &words {
                let mut p = vec![0.0f64; k];
                let mut s = 0.0;
                for topic in 0..k {
                    let val = theta[topic] * phi[topic][w].max(1e-300);
                    p[topic] = val;
                    s += val;
                }
                if s > 0.0 {
                    for topic in 0..k {
                        counts[topic] += p[topic] / s;
                    }
                }
            }
            for topic in 0..k {
                theta[topic] = counts[topic] + 0.5;
            }
            let s: f64 = theta.iter().sum();
            for x in theta.iter_mut() {
                *x /= s.max(1e-12);
            }
        }
        out.push(theta);
    }
    out
}

fn mtm_theta(docs_terms: &[Vec<Vec<u32>>], phi: &[Vec<f64>], k: usize) -> Vec<Vec<f64>> {
    let v = phi.first().map(|r| r.len()).unwrap_or(0);
    let mut out = Vec::with_capacity(docs_terms.len());
    for doc in docs_terms {
        let terms: Vec<&Vec<u32>> = doc
            .iter()
            .filter(|t| !t.is_empty() && t.iter().all(|&w| (w as usize) < v))
            .collect();
        if terms.is_empty() {
            out.push(vec![1.0 / k as f64; k]);
            continue;
        }
        let mut acc = vec![0.0f64; k];
        for term in &terms {
            let mut p = vec![1.0f64; k];
            for &w in term.iter() {
                for topic in 0..k {
                    p[topic] *= phi[topic][w as usize].max(1e-300);
                }
            }
            let s: f64 = p.iter().sum();
            if s > 0.0 {
                for topic in 0..k {
                    acc[topic] += p[topic] / s;
                }
            } else {
                for topic in 0..k {
                    acc[topic] += 1.0 / k as f64;
                }
            }
        }
        let inv = 1.0 / terms.len() as f64;
        for x in acc.iter_mut() {
            *x *= inv;
        }
        out.push(acc);
    }
    out
}

fn extract_times(times: Option<&Bound<'_, PyAny>>, n: usize) -> PyResult<Vec<usize>> {
    match times {
        None => Ok(vec![0usize; n]),
        Some(obj) => {
            if let Ok(v) = obj.extract::<Vec<i64>>() {
                if v.len() != n {
                    return Err(PyValueError::new_err("times must have one entry per document"));
                }
                let unique: std::collections::BTreeSet<i64> = v.iter().copied().collect();
                let map: HashMap<i64, usize> =
                    unique.iter().enumerate().map(|(i, &t)| (t, i)).collect();
                return Ok(v.iter().map(|t| map[t]).collect());
            }
            if let Ok(v) = obj.extract::<Vec<String>>() {
                if v.len() != n {
                    return Err(PyValueError::new_err("times must have one entry per document"));
                }
                let unique: std::collections::BTreeSet<String> =
                    v.iter().cloned().collect();
                let map: HashMap<String, usize> =
                    unique.iter().enumerate().map(|(i, t)| (t.clone(), i)).collect();
                return Ok(v.iter().map(|t| map[t]).collect());
            }
            Err(PyValueError::new_err(
                "times must be a list of integers or strings",
            ))
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn make_core(
    kind: &str,
    num_topics: usize,
    alpha: Option<f64>,
    beta: f64,
    iters: usize,
    seed: u64,
    num_threads: Option<usize>,
    hidden_size: usize,
    dropout: f64,
    batch_size: usize,
    lr: f64,
    tol: f64,
    temperature: f64,
    weight_contrast: f64,
    beta_temp: f64,
    weight_loss_ecr: f64,
    sinkhorn_alpha: f64,
    sinkhorn_max_iter: usize,
    eta_hidden_size: usize,
    eta_nlayers: usize,
    delta: f64,
    embed_size: usize,
    wdecay: f64,
    memory_chunks: usize,
    vocab_abs: usize,
    vocab_rel: f64,
    vocab_fallback: usize,
    doc_abs: usize,
    memory_fallback: usize,
    backend: String,
    device: String,
) -> PyResult<Core> {
    let alpha = alpha.unwrap_or(if matches!(kind, "MTM" | "RollingLDA") {
        0.1
    } else {
        1.0
    });
    for (name, value) in [("alpha", alpha), ("beta", beta), ("lr", lr), ("dropout", dropout)] {
        if !value.is_finite() {
            return Err(PyValueError::new_err(format!("{name} must be finite")));
        }
    }
    if alpha <= 0.0 || beta <= 0.0 {
        return Err(PyValueError::new_err("alpha and beta must be > 0"));
    }
    if iters == 0 {
        return Err(PyValueError::new_err("iters must be > 0"));
    }
    let n_threads = num_threads.unwrap_or_else(|| {
        std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1)
            .min(8)
    });
    let config = ExtConfig {
        alpha,
        beta,
        iters,
        seed,
        num_threads: n_threads.max(1),
        hidden_size,
        dropout,
        batch_size,
        lr,
        tol,
        temperature,
        weight_contrast,
        beta_temp,
        weight_loss_ecr,
        sinkhorn_alpha,
        sinkhorn_max_iter,
        eta_hidden_size,
        eta_nlayers,
        delta,
        embed_size,
        wdecay,
        memory_chunks,
        vocab_abs,
        vocab_rel,
        vocab_fallback,
        doc_abs,
        memory_fallback,
        backend,
        device,
    };
    Core::new(kind, num_topics, config)
}

fn fit_core(
    core: &mut Core,
    py: Python<'_>,
    data: &Bound<'_, PyAny>,
    times: Option<&Bound<'_, PyAny>>,
    chunks: Option<Vec<usize>>,
    chunk_size: Option<usize>,
    num_chunks: Option<usize>,
    iters_override: Option<usize>,
    epochs_override: Option<usize>,
    progress: Option<PyObject>,
) -> PyResult<()> {
    let corpus = build_corpus(data)?;
    let docs_ids = corpus.docs.clone();
    let n_docs = docs_ids.len();
    if n_docs == 0 {
        return Err(PyValueError::new_err("corpus must contain at least one document"));
    }
    let num_types = corpus.num_types();
    if num_types < core.num_topics {
        return Err(PyValueError::new_err(
            "vocabulary must have at least num_topics words",
        ));
    }
    let cfg = core.config.clone();
    let k = core.num_topics;
    let progress = resolve_progress(py, progress, &core.kind)?;
    let times_vec: Option<Vec<usize>> = match times {
        Some(t) => Some(extract_times(Some(t), n_docs)?),
        None => None,
    };
    let kind = core.kind.clone();
    let stored: StoredModel = py.allow_threads(move || -> PyResult<StoredModel> {
        let mut rng = ChaCha8Rng::seed_from_u64(cfg.seed);
        match kind.as_str() {
            "MTM" => {
                let terms: Vec<Vec<Vec<u32>>> = docs_ids.iter().map(|d| doc_terms(d)).collect();
                let mut cb = on_progress_bare(&progress);
                let iters = iters_override.unwrap_or(cfg.iters);
                let m = crate::mtm::fit_mtm(
                    &terms,
                    k,
                    num_types,
                    cfg.alpha,
                    cfg.beta,
                    iters,
                    &mut rng,
                    &mut cb,
                );
                Ok(StoredModel {
                    name: "MTM".into(),
                    num_topics: k,
                    num_types,
                    topic_word: m.topic_word,
                    doc_topic: m.doc_topic,
                    topic_word_over_time: None,
                    bound_history: m.bound_history,
                    epochs_run: m.iters_run,
                    converged: true,
                    chunk_info: Vec::new(),
                    active_vocab: (0..num_types).collect(),
                })
            }
            "RollingLDA" => {
                let chunk_ids: Vec<usize> = if let Some(c) = chunks {
                    if c.len() != n_docs {
                        return Err(PyValueError::new_err("chunks must have one entry per document"));
                    }
                    c
                } else if let Some(t) = times_vec.clone() {
                    t
                } else if let Some(mut nc) = num_chunks {
                    nc = nc.max(1);
                    let per = (n_docs + nc - 1) / nc;
                    (0..n_docs).map(|i| (i / per.max(1)).min(nc - 1)).collect()
                } else {
                    let cs = chunk_size.unwrap_or_else(|| ((n_docs + 4) / 5).max(1));
                    (0..n_docs).map(|i| i / cs).collect()
                };
                let nc = chunk_ids.iter().copied().max().unwrap_or(0) + 1;
                let iters = iters_override.unwrap_or(cfg.iters);
                let mut cb = on_progress_bare(&progress);
                let m = crate::rolling_lda::fit_rolling_lda(
                    &docs_ids,
                    &chunk_ids,
                    k,
                    num_types,
                    nc,
                    cfg.alpha,
                    cfg.beta,
                    iters,
                    cfg.memory_chunks,
                    cfg.vocab_abs,
                    cfg.vocab_rel,
                    cfg.vocab_fallback,
                    cfg.doc_abs,
                    cfg.memory_fallback,
                    &mut rng,
                    &mut cb,
                );
                Ok(StoredModel {
                    name: "RollingLDA".into(),
                    num_topics: k,
                    num_types,
                    topic_word: m.topic_word,
                    doc_topic: m.doc_topic,
                    topic_word_over_time: None,
                    bound_history: Vec::new(),
                    epochs_run: iters,
                    converged: true,
                    chunk_info: m.chunk_info,
                    active_vocab: m.active_vocab,
                })
            }
            "ECRTM" => {
                let epochs = epochs_override.unwrap_or(cfg.iters);
                let mut cb = on_progress_ll(&progress);
                let pool = rayon::ThreadPoolBuilder::new()
                    .num_threads(cfg.num_threads)
                    .build()
                    .ok();
                let mut run = || {
                    crate::neural_ext::fit_ecrtm(
                        &docs_ids,
                        k,
                        num_types,
                        cfg.hidden_size,
                        cfg.dropout,
                        epochs,
                        cfg.batch_size,
                        cfg.lr,
                        cfg.tol,
                        cfg.beta_temp,
                        cfg.weight_loss_ecr,
                        cfg.sinkhorn_alpha,
                        cfg.sinkhorn_max_iter,
                        &mut rng,
                        &mut cb,
                    )
                };
                let m = if let Some(p) = pool {
                    p.install(run)
                } else {
                    run()
                };
                Ok(StoredModel {
                    name: "ECRTM".into(),
                    num_topics: k,
                    num_types,
                    topic_word: m.topic_word,
                    doc_topic: m.doc_topic,
                    topic_word_over_time: m.topic_word_over_time,
                    bound_history: m.bound_history,
                    epochs_run: m.epochs_run,
                    converged: m.converged,
                    chunk_info: Vec::new(),
                    active_vocab: (0..num_types).collect(),
                })
            }
            "TSCTM" => {
                let epochs = epochs_override.unwrap_or(cfg.iters);
                let mut cb = on_progress_ll(&progress);
                let pool = rayon::ThreadPoolBuilder::new()
                    .num_threads(cfg.num_threads)
                    .build()
                    .ok();
                let mut run = || {
                    crate::neural_ext::fit_tsctm(
                        &docs_ids,
                        k,
                        num_types,
                        cfg.hidden_size,
                        cfg.dropout,
                        epochs,
                        cfg.batch_size,
                        cfg.lr,
                        cfg.tol,
                        cfg.temperature,
                        cfg.weight_contrast,
                        &mut rng,
                        &mut cb,
                    )
                };
                let m = if let Some(p) = pool {
                    p.install(run)
                } else {
                    run()
                };
                Ok(StoredModel {
                    name: "TSCTM".into(),
                    num_topics: k,
                    num_types,
                    topic_word: m.topic_word,
                    doc_topic: m.doc_topic,
                    topic_word_over_time: m.topic_word_over_time,
                    bound_history: m.bound_history,
                    epochs_run: m.epochs_run,
                    converged: m.converged,
                    chunk_info: Vec::new(),
                    active_vocab: (0..num_types).collect(),
                })
            }
            "DecTM" => {
                let epochs = epochs_override.unwrap_or(cfg.iters);
                let mut cb = on_progress_ll(&progress);
                let pool = rayon::ThreadPoolBuilder::new()
                    .num_threads(cfg.num_threads)
                    .build()
                    .ok();
                let mut run = || {
                    crate::neural_ext::fit_dectm(
                        &docs_ids,
                        k,
                        num_types,
                        cfg.hidden_size,
                        cfg.dropout,
                        epochs,
                        cfg.batch_size,
                        cfg.lr,
                        cfg.tol,
                        &mut rng,
                        &mut cb,
                    )
                };
                let m = if let Some(p) = pool {
                    p.install(run)
                } else {
                    run()
                };
                Ok(StoredModel {
                    name: "DecTM".into(),
                    num_topics: k,
                    num_types,
                    topic_word: m.topic_word,
                    doc_topic: m.doc_topic,
                    topic_word_over_time: m.topic_word_over_time,
                    bound_history: m.bound_history,
                    epochs_run: m.epochs_run,
                    converged: m.converged,
                    chunk_info: Vec::new(),
                    active_vocab: (0..num_types).collect(),
                })
            }
            "CFDTM" => {
                let times_u = times_vec.clone().unwrap_or_else(|| vec![0usize; n_docs]);
                let num_times = times_u.iter().copied().max().unwrap_or(0) + 1;
                let epochs = epochs_override.unwrap_or(cfg.iters);
                let mut cb = on_progress_ll(&progress);
                let pool = rayon::ThreadPoolBuilder::new()
                    .num_threads(cfg.num_threads)
                    .build()
                    .ok();
                let mut run = || {
                    crate::neural_ext::fit_cfdtm(
                        &docs_ids,
                        &times_u,
                        k,
                        num_types,
                        num_times,
                        cfg.embed_size,
                        cfg.hidden_size,
                        cfg.eta_hidden_size,
                        cfg.eta_nlayers,
                        cfg.delta,
                        epochs,
                        cfg.batch_size,
                        cfg.lr,
                        cfg.wdecay,
                        cfg.tol,
                        &mut rng,
                        &mut cb,
                    )
                };
                let m = if let Some(p) = pool {
                    p.install(run)
                } else {
                    run()
                };
                Ok(StoredModel {
                    name: "CFDTM".into(),
                    num_topics: k,
                    num_types,
                    topic_word: m.topic_word,
                    doc_topic: m.doc_topic,
                    topic_word_over_time: m.topic_word_over_time,
                    bound_history: m.bound_history,
                    epochs_run: m.epochs_run,
                    converged: m.converged,
                    chunk_info: Vec::new(),
                    active_vocab: (0..num_types).collect(),
                })
            }
            other => Err(PyValueError::new_err(format!("unknown model kind {other}"))),
        }
    })?;
    reraise_if_interrupted(py)?;
    core.fitted = Some(stored);
    core.corpus = Some(corpus);
    Ok(())
}

fn transform_core(core: &Core, data: &Bound<'_, PyAny>) -> PyResult<numpy::ndarray::Array2<f64>> {
    let m = core.fitted_model()?;
    let corpus = core
        .corpus
        .as_ref()
        .ok_or_else(|| PyRuntimeError::new_err("corpus missing; refit or reload the model"))?;
    let mapped = map_to_vocab(corpus, data)?;
    let k = m.num_topics;
    let theta = if m.name == "MTM" {
        let terms: Vec<Vec<Vec<u32>>> = mapped.iter().map(|d| doc_terms(d)).collect();
        mtm_theta(&terms, &m.topic_word, k)
    } else {
        infer_theta(&mapped, &m.topic_word, k, 8)
    };
    Ok(vecs_to_arr2(&theta))
}

macro_rules! impl_ext_common {
    ($cls:ident, $tag:expr, $kind:expr) => {
        #[pymethods]
        impl $cls {
            #[new]
            #[pyo3(signature = (num_topics, *, alpha=None, beta=0.01, iters=100,
                                seed=13, num_threads=None, hidden_size=200, dropout=0.0,
                                batch_size=64, lr=0.002, tol=1e-5, temperature=0.5,
                                weight_contrast=0.1, beta_temp=0.2, weight_loss_ecr=100.0,
                                sinkhorn_alpha=20.0, sinkhorn_max_iter=10,
                                eta_hidden_size=100, eta_nlayers=3, delta=0.0,
                                embed_size=50, wdecay=1e-6, memory_chunks=1,
                                vocab_abs=1, vocab_rel=0.0, vocab_fallback=0,
                                doc_abs=0, memory_fallback=0, backend="rust".to_string(),
                                device="auto".to_string()))]
            #[allow(clippy::too_many_arguments)]
            fn new(
                num_topics: usize,
                alpha: Option<f64>,
                beta: f64,
                iters: usize,
                seed: u64,
                num_threads: Option<usize>,
                hidden_size: usize,
                dropout: f64,
                batch_size: usize,
                lr: f64,
                tol: f64,
                temperature: f64,
                weight_contrast: f64,
                beta_temp: f64,
                weight_loss_ecr: f64,
                sinkhorn_alpha: f64,
                sinkhorn_max_iter: usize,
                eta_hidden_size: usize,
                eta_nlayers: usize,
                delta: f64,
                embed_size: usize,
                wdecay: f64,
                memory_chunks: usize,
                vocab_abs: usize,
                vocab_rel: f64,
                vocab_fallback: usize,
                doc_abs: usize,
                memory_fallback: usize,
                backend: String,
                device: String,
            ) -> PyResult<Self> {
                Ok(Self {
                    core: make_core(
                        $kind, num_topics, alpha, beta, iters, seed, num_threads,
                        hidden_size, dropout, batch_size, lr, tol, temperature,
                        weight_contrast, beta_temp, weight_loss_ecr, sinkhorn_alpha,
                        sinkhorn_max_iter, eta_hidden_size, eta_nlayers, delta,
                        embed_size, wdecay, memory_chunks, vocab_abs, vocab_rel,
                        vocab_fallback, doc_abs, memory_fallback, backend, device,
                    )?,
                })
            }
            #[getter]
            fn seed(&self) -> u64 { self.core.config.seed }
            #[getter]
            fn num_topics(&self) -> usize { self.core.num_topics }
            #[getter]
            fn settings<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
                let d = PyDict::new_bound(py);
                d.set_item("num_topics", self.core.num_topics)?;
                d.set_item("alpha", self.core.config.alpha)?;
                d.set_item("beta", self.core.config.beta)?;
                d.set_item("iters", self.core.config.iters)?;
                d.set_item("seed", self.core.config.seed)?;
                d.set_item("num_threads", self.core.config.num_threads)?;
                d.set_item("hidden_size", self.core.config.hidden_size)?;
                d.set_item("dropout", self.core.config.dropout)?;
                d.set_item("batch_size", self.core.config.batch_size)?;
                d.set_item("lr", self.core.config.lr)?;
                d.set_item("backend", self.core.config.backend.clone())?;
                d.set_item("device", self.core.config.device.clone())?;
                Ok(d)
            }
            #[pyo3(signature = (data, *, times=None, timestamps=None, chunks=None,
                                chunk_size=None, num_chunks=None, iters=None, epochs=None,
                                progress=None))]
            #[allow(clippy::too_many_arguments)]
            fn fit(
                mut slf: PyRefMut<'_, Self>,
                py: Python<'_>,
                data: &Bound<'_, PyAny>,
                times: Option<&Bound<'_, PyAny>>,
                timestamps: Option<&Bound<'_, PyAny>>,
                chunks: Option<Vec<usize>>,
                chunk_size: Option<usize>,
                num_chunks: Option<usize>,
                iters: Option<usize>,
                epochs: Option<usize>,
                progress: Option<PyObject>,
            ) -> PyResult<Py<Self>> {
                fit_core(
                    &mut slf.core, py, data, times.or(timestamps), chunks, chunk_size,
                    num_chunks, iters, epochs, progress,
                )?;
                Ok(slf.into())
            }
            fn transform<'py>(&self, py: Python<'py>, data: &Bound<'py, PyAny>)
                -> PyResult<Bound<'py, PyArray2<f64>>> {
                Ok(transform_core(&self.core, data)?.to_pyarray_bound(py))
            }
            #[getter]
            fn topic_word<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
                Ok(vecs_to_arr2(&self.core.fitted_model()?.topic_word).to_pyarray_bound(py))
            }
            #[getter]
            fn doc_topic<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
                Ok(vecs_to_arr2(&self.core.fitted_model()?.doc_topic).to_pyarray_bound(py))
            }
            #[getter]
            fn topic_word_over_time<'py>(&self, py: Python<'py>)
                -> PyResult<Option<Bound<'py, PyArray3<f64>>>> {
                let m = self.core.fitted_model()?;
                Ok(m.topic_word_over_time.as_ref().map(|t| {
                    let times = t.len();
                    let k = t.first().map(|x| x.len()).unwrap_or(0);
                    let v = t.first().and_then(|x| x.first()).map(|x| x.len()).unwrap_or(0);
                    let mut flat = Vec::with_capacity(times * k * v);
                    for tm in t {
                        for row in tm {
                            flat.extend(row.iter().copied());
                        }
                    }
                    Array3::from_shape_vec((times, k, v), flat).unwrap().to_pyarray_bound(py)
                }))
            }
            #[getter]
            fn chunk_info<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
                let m = self.core.fitted_model()?;
                let out = PyList::empty_bound(py);
                for c in &m.chunk_info {
                    let d = PyDict::new_bound(py);
                    d.set_item("chunk_id", c.chunk_id)?;
                    d.set_item("start_doc", c.start_doc)?;
                    d.set_item("end_doc", c.end_doc)?;
                    d.set_item("memory_docs", c.memory_docs)?;
                    d.set_item("num_docs", c.num_docs)?;
                    d.set_item("num_vocab", c.num_vocab)?;
                    d.set_item("skipped", c.skipped)?;
                    out.append(d)?;
                }
                Ok(out)
            }
            #[getter]
            fn bound_history<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<f64>>> {
                Ok(Array1::from(self.core.fitted_model()?.bound_history.clone()).to_pyarray_bound(py))
            }
            #[getter]
            fn epochs_run(&self) -> PyResult<usize> { Ok(self.core.fitted_model()?.epochs_run) }
            #[getter]
            fn converged(&self) -> PyResult<bool> { Ok(self.core.fitted_model()?.converged) }
            #[getter]
            fn model_family(&self) -> &'static str { $kind }
            #[getter]
            fn vocabulary(&self) -> PyResult<Vec<String>> {
                self.core.fitted_model()?;
                Ok(self.core.corpus.as_ref().unwrap().id_to_word.clone())
            }
            #[getter]
            fn doc_names(&self) -> PyResult<Vec<String>> {
                self.core.fitted_model()?;
                Ok(self.core.corpus.as_ref().unwrap().doc_names.clone())
            }
            #[getter]
            fn topic_names(&self) -> Vec<String> { self.core.topic_names.clone() }
            #[setter]
            fn set_topic_names(&mut self, names: Vec<String>) -> PyResult<()> {
                if names.len() != self.core.num_topics {
                    return Err(PyValueError::new_err(format!(
                        "topic_names must have length {} (got {})",
                        self.core.num_topics, names.len()
                    )));
                }
                self.core.topic_names = names;
                Ok(())
            }
            #[pyo3(signature = (n=10, *, topic=None, weights=false))]
            fn top_words<'py>(&self, py: Python<'py>, n: usize, topic: Option<usize>, weights: bool)
                -> PyResult<Bound<'py, PyAny>> {
                let m = self.core.fitted_model()?;
                let phi = vecs_to_arr2(&m.topic_word);
                topic_words_helper(py, &phi, &self.core.corpus.as_ref().unwrap().id_to_word,
                    m.num_topics, n, topic, weights)
            }
            fn __repr__(&self) -> String {
                format!("{} (num_topics={}, fitted={})", $kind, self.core.num_topics,
                    self.core.fitted.is_some())
            }
            fn save(&self, path: &str) -> PyResult<()> {
                let m = self.core.fitted_model()?;
                write_state(path, $tag, &ExtState {
                    kind: self.core.kind.clone(),
                    num_topics: self.core.num_topics,
                    config: self.core.config.clone(),
                    fitted: true,
                    topic_names: self.core.topic_names.clone(),
                    corpus: self.core.corpus.clone(),
                    model: Some(m.clone()),
                })
            }
            #[classmethod]
            fn load(_cls: &Bound<'_, PyType>, path: &str) -> PyResult<Self> {
                let s: ExtState = read_state(path, $tag)?;
                Ok(Self { core: Core {
                    kind: s.kind, num_topics: s.num_topics, config: s.config,
                    fitted: s.model, corpus: s.corpus, topic_names: s.topic_names,
                }})
            }
        }
    };
}

macro_rules! ext_ctor {
    ($cls:ident, $tag:expr, $kind:expr) => {
        #[pyclass(module = "tbci")]
        pub struct $cls { core: Core }
        impl_ext_common!($cls, $tag, $kind);
    };
}

ext_ctor!(MTM, MODEL_TAG_MTM, "MTM");
ext_ctor!(RollingLDA, MODEL_TAG_ROLLINGLDA, "RollingLDA");
ext_ctor!(ECRTM, MODEL_TAG_ECRTM, "ECRTM");
ext_ctor!(TSCTM, MODEL_TAG_TSCTM, "TSCTM");
ext_ctor!(DecTM, MODEL_TAG_DECTM, "DecTM");
ext_ctor!(CFDTM, MODEL_TAG_CFDTM, "CFDTM");




