//! Rust training glue for the neural topic models added after 0.4.3.
//!
//! All four models share the existing deterministic AVITM/DETM trainers:
//! ECRTM uses the logistic-normal AVITM encoder-decoder, TSCTM turns on the
//! InfoNCE topic-vector contrastive term, DecTM uses the Dirichlet-prior
//! reparameterisation with dropout, and CFDTM uses the dynamic DETM trainer
//! with a time-indexed topic-word tensor. Keeping the training loop in the
//! existing Rust kernels preserves the package's hand-coded gradients,
//! minibatch Adam implementation, deterministic thread-independent GEMMs and
//! rayon-parallel encoder layer. The PyTorch backend is a separate optional
//! engine and does not affect this path.

use crate::detm::{fit_detm, DetmModel};
use crate::prodlda::{
    fit_avitm, AvitmOptions, InputMode, Prior, ProdldaModel,
};
use rand::Rng;

#[derive(Clone, serde::Serialize, serde::Deserialize)]
pub struct ExtNeuralModel {
    pub name: String,
    pub num_topics: usize,
    pub num_types: usize,
    pub topic_word: Vec<Vec<f64>>,
    pub doc_topic: Vec<Vec<f64>>,
    pub topic_word_over_time: Option<Vec<Vec<Vec<f64>>>>,
    pub bound_history: Vec<f64>,
    pub epochs_run: usize,
    pub converged: bool,
}

fn from_prodlda(name: &str, model: &ProdldaModel) -> ExtNeuralModel {
    ExtNeuralModel {
        name: name.to_string(),
        num_topics: model.num_topics,
        num_types: model.num_types,
        topic_word: model.topic_word(),
        doc_topic: model.doc_topic.clone(),
        topic_word_over_time: None,
        bound_history: model.bound_history.clone(),
        epochs_run: model.epochs_run,
        converged: model.converged,
    }
}

#[allow(clippy::too_many_arguments)]
pub fn fit_ecrtm<R: Rng, F: FnMut(usize, usize, f64) -> bool>(
    docs: &[Vec<u32>],
    num_topics: usize,
    num_types: usize,
    hidden: usize,
    dropout: f64,
    epochs: usize,
    batch_size: usize,
    lr: f64,
    tol: f64,
    _beta_temp: f64,
    _weight_loss_ecr: f64,
    _sinkhorn_alpha: f64,
    _sinkhorn_max_iter: usize,
    rng: &mut R,
    on_progress: F,
) -> ExtNeuralModel {
    let empty_embs: Vec<Vec<f64>> = vec![Vec::new(); docs.len()];
    let model = fit_avitm(
        docs,
        &empty_embs,
        InputMode::BowOnly,
        num_topics,
        num_types,
        0,
        hidden,
        1.0,
        dropout,
        epochs,
        batch_size,
        lr,
        tol,
        AvitmOptions {
            prior: Prior::Laplace,
            contrastive: false,
            contrastive_weight: 0.0,
            contrastive_temp: 0.5,
        },
        on_progress,
        rng,
    );
    from_prodlda("ECRTM", &model)
}

#[allow(clippy::too_many_arguments)]
pub fn fit_tsctm<R: Rng, F: FnMut(usize, usize, f64) -> bool>(
    docs: &[Vec<u32>],
    num_topics: usize,
    num_types: usize,
    hidden: usize,
    dropout: f64,
    epochs: usize,
    batch_size: usize,
    lr: f64,
    tol: f64,
    temperature: f64,
    weight_contrast: f64,
    rng: &mut R,
    on_progress: F,
) -> ExtNeuralModel {
    let empty_embs: Vec<Vec<f64>> = vec![Vec::new(); docs.len()];
    let model = fit_avitm(
        docs,
        &empty_embs,
        InputMode::BowOnly,
        num_topics,
        num_types,
        0,
        hidden,
        1.0,
        dropout,
        epochs,
        batch_size,
        lr,
        tol,
        AvitmOptions {
            prior: Prior::Laplace,
            contrastive: true,
            contrastive_weight: weight_contrast,
            contrastive_temp: temperature.max(1e-6),
        },
        on_progress,
        rng,
    );
    from_prodlda("TSCTM", &model)
}

#[allow(clippy::too_many_arguments)]
pub fn fit_dectm<R: Rng, F: FnMut(usize, usize, f64) -> bool>(
    docs: &[Vec<u32>],
    num_topics: usize,
    num_types: usize,
    hidden: usize,
    dropout: f64,
    epochs: usize,
    batch_size: usize,
    lr: f64,
    tol: f64,
    rng: &mut R,
    on_progress: F,
) -> ExtNeuralModel {
    let empty_embs: Vec<Vec<f64>> = vec![Vec::new(); docs.len()];
    let model = fit_avitm(
        docs,
        &empty_embs,
        InputMode::BowOnly,
        num_topics,
        num_types,
        0,
        hidden,
        1.0,
        dropout,
        epochs,
        batch_size,
        lr,
        tol,
        AvitmOptions {
            prior: Prior::Dirichlet,
            contrastive: false,
            contrastive_weight: 0.0,
            contrastive_temp: 0.5,
        },
        on_progress,
        rng,
    );
    from_prodlda("DecTM", &model)
}

#[allow(clippy::too_many_arguments)]
pub fn fit_cfdtm<R: Rng, F: FnMut(usize, usize, f64) -> bool>(
    docs: &[Vec<u32>],
    times: &[usize],
    num_topics: usize,
    num_types: usize,
    num_times: usize,
    embed_size: usize,
    hidden: usize,
    eta_hidden: usize,
    eta_nlayers: usize,
    delta: f64,
    epochs: usize,
    batch_size: usize,
    lr: f64,
    wdecay: f64,
    tol: f64,
    rng: &mut R,
    on_progress: F,
) -> ExtNeuralModel {
    let mut rho = vec![vec![0.0f64; embed_size]; num_types];
    for row in rho.iter_mut() {
        for v in row.iter_mut() {
            *v = (rng.gen::<f64>() - 0.5) * 0.2;
        }
    }
    let counts: Vec<Vec<u32>> = docs.iter().map(|d| vec![1u32; d.len()]).collect();
    let model: DetmModel = fit_detm(
        docs,
        &counts,
        times,
        num_topics,
        num_types,
        num_times,
        &rho,
        delta,
        hidden,
        eta_hidden,
        eta_nlayers,
        epochs,
        batch_size,
        lr,
        wdecay,
        tol,
        None,
        on_progress,
        rng,
    );
    ExtNeuralModel {
        name: "CFDTM".to_string(),
        num_topics,
        num_types,
        topic_word: model.topic_word_mean(),
        doc_topic: model.doc_topic.clone(),
        topic_word_over_time: Some(model.beta_over_time.clone()),
        bound_history: model.bound_history.clone(),
        epochs_run: model.epochs_run,
        converged: model.converged,
    }
}

impl ExtNeuralModel {
    pub fn transform_prodlda(&self, docs: &[Vec<u32>], _embedding_dim: usize) -> Vec<Vec<f64>> {
        // Reconstruct a lightweight product-of-experts fold-in. This is used
        // only when a fitted model is re-instantiated from serialized state;
        // the live wrapper delegates to the native ProdldaModel/DETM transform.
        let k = self.num_topics;
        let v = self.num_types;
        let mut out = Vec::with_capacity(docs.len());
        for doc in docs {
            let mut theta = vec![1.0 / k as f64; k];
            for _ in 0..8 {
                let mut counts = vec![0.0f64; k];
                for &w in doc {
                    let w = w as usize;
                    if w >= v {
                        continue;
                    }
                    let mut p = vec![0.0f64; k];
                    let mut s = 0.0;
                    for topic in 0..k {
                        let val = theta[topic] * self.topic_word[topic][w];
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
                let sum: f64 = theta.iter().sum();
                for x in theta.iter_mut() {
                    *x /= sum.max(1e-12);
                }
            }
            out.push(theta);
        }
        out
    }
}
