//! Multi-term Topic Model (MTM) for short text.
//!
//! The model extends LDA by treating a phrase, a multi-word term, as one
//! sampling unit. A document is a sequence of multi-terms; each multi-term
//! inherits a single topic, while its words contribute to the topic-word counts.
//! Collapsed Gibbs sampling follows the IJCNN 2019 MTM formulation:
//!
//! ```text
//! p(z_m = k | rest) proportional to
//!   (n_z[k] + alpha) / (M + K alpha)
//!   * product_l (nwz[k][w_l] + beta) / (n_sumw_z[k] + V beta + l)
//! ```
//!
//! The implementation also exposes a deterministic document-topic estimate:
//! for each multi-term the conditional topic distribution is evaluated under
//! the final counts and averaged inside each document. This follows the
//! reference `save_pz_d` inference step and always yields a proper row-stochastic
//! document-topic matrix.

use rand::Rng;

/// Fitted MTM state.
#[derive(Clone, serde::Serialize, serde::Deserialize)]
pub struct MtmModel {
    pub num_topics: usize,
    pub num_types: usize,
    pub alpha: f64,
    pub beta: f64,
    pub topic_word: Vec<Vec<f64>>,
    pub doc_topic: Vec<Vec<f64>>,
    pub term_topic: Vec<usize>,
    pub num_terms: usize,
    pub iters_run: usize,
    pub bound_history: Vec<f64>,
}

fn normalise_counts(counts: &[f64]) -> Vec<f64> {
    let total: f64 = counts.iter().sum();
    if total > 0.0 && total.is_finite() {
        counts.iter().map(|v| v / total).collect()
    } else {
        vec![1.0 / counts.len().max(1) as f64; counts.len()]
    }
}

/// Fit MTM from a sequence of multi-term documents. Each inner vector is a
/// multi-term represented by its word ids; all ids must be in `0..num_types`.
#[allow(clippy::too_many_arguments)]
pub fn fit_mtm<R: Rng, F: FnMut(usize, usize) -> bool>(
    docs: &[Vec<Vec<u32>>],
    num_topics: usize,
    num_types: usize,
    alpha: f64,
    beta: f64,
    iters: usize,
    rng: &mut R,
    mut on_progress: F,
) -> MtmModel {
    let k = num_topics;
    let v = num_types;
    let mut all_terms: Vec<&Vec<u32>> = Vec::new();
    let mut doc_offsets: Vec<(usize, usize)> = Vec::with_capacity(docs.len());
    for doc in docs {
        let start = all_terms.len();
        for term in doc {
            if !term.is_empty() && term.iter().all(|&w| (w as usize) < v) {
                all_terms.push(term);
            }
        }
        doc_offsets.push((start, all_terms.len()));
    }
    let m_total = all_terms.len();
    let mut term_topic = vec![0usize; m_total];
    let mut nz = vec![0usize; k];
    let mut n_sumw_z = vec![0usize; k];
    let mut nwz = vec![vec![0usize; v]; k];
    for (m, term) in all_terms.iter().enumerate() {
        let topic = (rng.gen::<f64>() * k as f64).floor() as usize % k;
        term_topic[m] = topic;
        nz[topic] += 1;
        n_sumw_z[topic] += term.len();
        for &w in term.iter() {
            nwz[topic][w as usize] += 1;
        }
    }
    let mut history: Vec<f64> = Vec::with_capacity(iters);
    let mut iters_run = 0usize;
    for it in 0..iters {
        let mut log_lik = 0.0f64;
        for m in 0..m_total {
            let term = all_terms[m];
            let old = term_topic[m];
            nz[old] -= 1;
            n_sumw_z[old] -= term.len();
            for &w in term.iter() {
                nwz[old][w as usize] -= 1;
            }
            let mut pz = vec![0.0f64; k];
            for topic in 0..k {
                let mut p = (nz[topic] as f64 + alpha) / (m_total as f64 + k as f64 * alpha);
                let denom_base = n_sumw_z[topic] as f64 + v as f64 * beta;
                for (l, &w) in term.iter().enumerate() {
                    p *= (nwz[topic][w as usize] as f64 + beta) / (denom_base + l as f64);
                }
                pz[topic] = p;
                log_lik += p.max(1e-300).ln();
            }
            let total: f64 = pz.iter().sum();
            let u = rng.gen::<f64>() * total;
            let mut acc = 0.0;
            let mut chosen = k - 1;
            for topic in 0..k {
                acc += pz[topic];
                if acc >= u {
                    chosen = topic;
                    break;
                }
            }
            term_topic[m] = chosen;
            nz[chosen] += 1;
            n_sumw_z[chosen] += term.len();
            for &w in term.iter() {
                nwz[chosen][w as usize] += 1;
            }
        }
        history.push(log_lik / m_total.max(1) as f64);
        iters_run = it + 1;
        if !on_progress(it + 1, iters) {
            break;
        }
    }
    let topic_word: Vec<Vec<f64>> = (0..k)
        .map(|topic| -> Vec<f64> {
            (0..v)
                .map(|w| {
                    (nwz[topic][w] as f64 + beta)
                        / (n_sumw_z[topic] as f64 + v as f64 * beta + 1e-12)
                })
                .collect()
        })
        .map(|row| normalise_counts(&row))
        .collect();
    let p_z: Vec<f64> = (0..k)
        .map(|topic| -> f64 {
            (nz[topic] as f64 + alpha) / (m_total as f64 + k as f64 * alpha)
        })
        .collect();
    let mut doc_topic = Vec::with_capacity(docs.len());
    for &(start, end) in &doc_offsets {
        if start == end {
            doc_topic.push(vec![1.0 / k as f64; k]);
            continue;
        }
        let mut acc = vec![0.0f64; k];
        for m in start..end {
            let term = all_terms[m];
            let mut pz_m = vec![0.0f64; k];
            for topic in 0..k {
                let mut p = p_z[topic];
                for &w in term.iter() {
                    p *= topic_word[topic][w as usize];
                }
                pz_m[topic] = p;
            }
            let sum: f64 = pz_m.iter().sum();
            if sum > 0.0 {
                for topic in 0..k {
                    acc[topic] += pz_m[topic] / sum;
                }
            } else {
                for topic in 0..k {
                    acc[topic] += 1.0 / k as f64;
                }
            }
        }
        let count = (end - start) as f64;
        for value in acc.iter_mut() {
            *value /= count;
        }
        doc_topic.push(acc);
    }
    MtmModel {
        num_topics: k,
        num_types: v,
        alpha,
        beta,
        topic_word,
        doc_topic,
        term_topic,
        num_terms: m_total,
        iters_run,
        bound_history: history,
    }
}

impl MtmModel {
    /// Document-topic distribution for new multi-term documents.
    pub fn transform(&self, docs: &[Vec<Vec<u32>>]) -> Vec<Vec<f64>> {
        let k = self.num_topics;
        let v = self.num_types;
        let mut out = Vec::with_capacity(docs.len());
        for doc in docs {
            let terms: Vec<&Vec<u32>> = doc
                .iter()
                .filter(|t| !t.is_empty() && t.iter().all(|&w| (w as usize) < v))
                .collect();
            if terms.is_empty() {
                out.push(vec![1.0 / k as f64; k]);
                continue;
            }
            let mut acc = vec![0.0f64; k];
            let p_z = vec![1.0 / k as f64; k];
            for term in &terms {
                let mut pz_m = vec![0.0f64; k];
                for topic in 0..k {
                    let mut p = p_z[topic];
                    for &w in term.iter() {
                        p *= self.topic_word[topic][w as usize];
                    }
                    pz_m[topic] = p;
                }
                let sum: f64 = pz_m.iter().sum();
                if sum > 0.0 {
                    for topic in 0..k {
                        acc[topic] += pz_m[topic] / sum;
                    }
                } else {
                    for topic in 0..k {
                        acc[topic] += 1.0 / k as f64;
                    }
                }
            }
            let count = terms.len() as f64;
            for x in acc.iter_mut() {
                *x /= count;
            }
            out.push(acc);
        }
        out
    }
}


