//! Rolling LDA with fixed topic identifiers across time chunks.
//!
//! Each chunk is modelled by collapsed Gibbs sampling. The previous chunk's
//! memory documents are warm-started from their saved assignments and enter the
//! next chunk as pseudo-observations. Topic indices are preserved across chunks,
//! so document-topic proportions remain comparable over time. The vocabulary is
//! expanded only when a word in the new chunk clears the absolute-frequency or
//! relative-frequency threshold; `vocab_fallback` guarantees a minimum active
//! vocabulary for tiny chunks.

use rand::Rng;

#[derive(Clone, serde::Serialize, serde::Deserialize)]
pub struct ChunkInfo {
    pub chunk_id: usize,
    pub start_doc: usize,
    pub end_doc: usize,
    pub memory_docs: usize,
    pub num_docs: usize,
    pub num_vocab: usize,
    pub skipped: bool,
}

#[derive(Clone, serde::Serialize, serde::Deserialize)]
pub struct RollingLdaModel {
    pub num_topics: usize,
    pub num_types: usize,
    pub alpha: f64,
    pub beta: f64,
    pub topic_word: Vec<Vec<f64>>,
    pub doc_topic: Vec<Vec<f64>>,
    pub chunk_info: Vec<ChunkInfo>,
    pub active_vocab: Vec<usize>,
    pub doc_assignments: Vec<Vec<i32>>,
}

fn normalise(row: &mut [f64]) {
    let s: f64 = row.iter().sum();
    if s > 0.0 && s.is_finite() {
        for v in row.iter_mut() {
            *v /= s;
        }
    } else {
        let u = 1.0 / row.len().max(1) as f64;
        for v in row.iter_mut() {
            *v = u;
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub fn fit_rolling_lda<R: Rng, F: FnMut(usize, usize) -> bool>(
    docs: &[Vec<u32>],
    chunk_ids: &[usize],
    num_topics: usize,
    num_types: usize,
    num_chunks: usize,
    alpha: f64,
    beta: f64,
    iters: usize,
    memory_chunks: usize,
    vocab_abs: usize,
    vocab_rel: f64,
    vocab_fallback: usize,
    doc_abs: usize,
    memory_fallback: usize,
    rng: &mut R,
    mut on_progress: F,
) -> RollingLdaModel {
    let k = num_topics;
    let v = num_types;
    let n_docs = docs.len();
    let mut doc_topic = vec![vec![1.0 / k as f64; k]; n_docs];
    let mut doc_assignments: Vec<Vec<i32>> = docs.iter().map(|d| vec![-1i32; d.len()]).collect();
    let mut active = vec![false; v];
    let mut active_vocab: Vec<usize> = Vec::new();
    let mut topic_word = vec![vec![0.0f64; v]; k];
    let mut chunk_info: Vec<ChunkInfo> = Vec::with_capacity(num_chunks);
    let mut seen_docs: Vec<usize> = Vec::new();
    let total_steps = (num_chunks * iters.max(1)).max(1);

    for c in 0..num_chunks {
        let new_docs: Vec<usize> = (0..n_docs)
            .filter(|&d| chunk_ids.get(d).copied().unwrap_or(0) == c)
            .collect();
        if new_docs.is_empty() {
            chunk_info.push(ChunkInfo {
                chunk_id: c,
                start_doc: 0,
                end_doc: 0,
                memory_docs: 0,
                num_docs: 0,
                num_vocab: active_vocab.len(),
                skipped: true,
            });
            continue;
        }
        // Vocabulary expansion on the new chunk. Kept word ids are stable.
        let mut freq = vec![0usize; v];
        let mut total_tokens = 0usize;
        for &d in &new_docs {
            total_tokens += docs[d].len();
            for &w in &docs[d] {
                if (w as usize) < v {
                    freq[w as usize] += 1;
                }
            }
        }
        let threshold_rel = (vocab_rel * total_tokens as f64).ceil() as usize;
        let threshold = threshold_rel.max(vocab_abs);
        let mut added = 0usize;
        for w in 0..v {
            if !active[w] && freq[w] >= threshold.max(1) {
                active[w] = true;
                active_vocab.push(w);
                added += 1;
            }
        }
        if active_vocab.len() < vocab_fallback && vocab_fallback > 0 {
            let mut remaining: Vec<(usize, usize)> = (0..v)
                .filter(|&w| !active[w] && freq[w] > 0)
                .map(|w| (w, freq[w]))
                .collect();
            remaining.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
            for (w, _) in remaining.into_iter().take(vocab_fallback - active_vocab.len()) {
                active[w] = true;
                active_vocab.push(w);
                added += 1;
            }
        }
        let _ = added;
        // Memory documents: docs from the preceding `memory_chunks` chunks,
        // falling back to the most recent seen documents when requested.
        let mut mem_docs: Vec<usize> = Vec::new();
        if memory_chunks > 0 {
            let lo = c.saturating_sub(memory_chunks);
            mem_docs = seen_docs
                .iter()
                .copied()
                .filter(|&d| {
                    let cd = chunk_ids.get(d).copied().unwrap_or(0);
                    cd >= lo && cd < c
                })
                .collect();
        }
        if mem_docs.is_empty() && memory_fallback > 0 {
            let take = memory_fallback.min(seen_docs.len());
            mem_docs = seen_docs[seen_docs.len().saturating_sub(take)..].to_vec();
        }
        let mut train_docs: Vec<(usize, bool)> = mem_docs
            .iter()
            .map(|&d| (d, false))
            .chain(new_docs.iter().map(|&d| (d, true)))
            .collect();
        // Drop memory/new docs below the minimum token count; new docs below
        // doc_abs are reported as retained with a uniform fallback.
        train_docs.retain(|&(d, is_new)| {
            let len = docs[d].iter().filter(|&&w| active[w as usize]).count();
            !is_new || len >= doc_abs
        });
        if train_docs.is_empty() {
            chunk_info.push(ChunkInfo {
                chunk_id: c,
                start_doc: new_docs[0],
                end_doc: new_docs[new_docs.len() - 1] + 1,
                memory_docs: mem_docs.len(),
                num_docs: new_docs.len(),
                num_vocab: active_vocab.len(),
                skipped: true,
            });
            continue;
        }
        let n_train = train_docs.len();
        let mut nwz = vec![vec![0usize; v]; k];
        let mut nz_topic = vec![0usize; k];
        let mut nd = vec![vec![0usize; k]; n_train];
        let mut padded_assign: Vec<Vec<i32>> = Vec::with_capacity(n_train);
        // Warm-start memory documents; random-initialize new documents.
        for (ti, &(d, is_new)) in train_docs.iter().enumerate() {
            let mut zrow = vec![-1i32; docs[d].len()];
            for (pos, &w) in docs[d].iter().enumerate() {
                let w = w as usize;
                if w >= v || !active[w] {
                    continue;
                }
                let z = if !is_new && doc_assignments[d].get(pos).copied().unwrap_or(-1) >= 0 {
                    doc_assignments[d][pos] as usize
                } else {
                    (rng.gen::<f64>() * k as f64).floor() as usize % k
                };
                zrow[pos] = z as i32;
                nwz[z][w] += 1;
                nz_topic[z] += 1;
                nd[ti][z] += 1;
            }
            padded_assign.push(zrow);
        }
        let v_active = active_vocab.len().max(1);
        for it in 0..iters {
            for ti in 0..n_train {
                let d = train_docs[ti].0;
                let len_doc = docs[d].iter().filter(|&&w| active[w as usize]).count();
                if len_doc == 0 {
                    continue;
                }
                for (pos, &w) in docs[d].iter().enumerate() {
                    let w = w as usize;
                    if w >= v || !active[w] {
                        continue;
                    }
                    let old = padded_assign[ti][pos] as usize;
                    if old >= k {
                        continue;
                    }
                    nwz[old][w] -= 1;
                    nz_topic[old] -= 1;
                    nd[ti][old] -= 1;
                    let mut p = vec![0.0f64; k];
                    let mut sum = 0.0;
                    for topic in 0..k {
                        let val = (nd[ti][topic] as f64 + alpha)
                            * ((nwz[topic][w] as f64 + beta)
                                / (nz_topic[topic] as f64 + v_active as f64 * beta));
                        p[topic] = val;
                        sum += val;
                    }
                    let u = rng.gen::<f64>() * sum;
                    let mut acc = 0.0;
                    let mut chosen = k - 1;
                    for topic in 0..k {
                        acc += p[topic];
                        if acc >= u {
                            chosen = topic;
                            break;
                        }
                    }
                    padded_assign[ti][pos] = chosen as i32;
                    nwz[chosen][w] += 1;
                    nz_topic[chosen] += 1;
                    nd[ti][chosen] += 1;
                }
            }
            if !on_progress(c * iters + it + 1, total_steps) {
                break;
            }
        }
        // Save assignments and proportions for every doc that entered training.
        for (ti, &(d, _is_new)) in train_docs.iter().enumerate() {
            doc_assignments[d] = padded_assign[ti].clone();
            let mut row = vec![0.0f64; k];
            for topic in 0..k {
                row[topic] = nd[ti][topic] as f64 + alpha;
            }
            normalise(&mut row);
            doc_topic[d] = row;
        }
        // Docs dropped by doc_abs keep a zero-token fallback.
        for &d in &new_docs {
            if !train_docs.iter().any(|&(td, _)| td == d) {
                doc_topic[d] = vec![1.0 / k as f64; k];
            }
        }
        // Topic-word matrix from the current chunk counts.
        for topic in 0..k {
            let mut row = vec![0.0f64; v];
            for &w in &active_vocab {
                row[w] = (nwz[topic][w] as f64 + beta)
                    / (nz_topic[topic] as f64 + v_active as f64 * beta);
            }
            let s: f64 = row.iter().sum();
            if s > 0.0 {
                for x in row.iter_mut() {
                    *x /= s;
                }
            }
            topic_word[topic] = row;
        }
        chunk_info.push(ChunkInfo {
            chunk_id: c,
            start_doc: *new_docs.first().unwrap(),
            end_doc: new_docs.last().copied().unwrap_or(0) + 1,
            memory_docs: mem_docs.len(),
            num_docs: new_docs.len(),
            num_vocab: active_vocab.len(),
            skipped: false,
        });
        for &d in &new_docs {
            if !seen_docs.contains(&d) {
                seen_docs.push(d);
            }
        }
    }
    RollingLdaModel {
        num_topics: k,
        num_types: v,
        alpha,
        beta,
        topic_word: topic_word
            .into_iter()
            .map(|mut row| {
                normalise(&mut row);
                row
            })
            .collect(),
        doc_topic,
        chunk_info,
        active_vocab,
        doc_assignments,
    }
}

impl RollingLdaModel {
    /// Fold new documents into the final topic space using a few collapsed
    /// variational updates. Topic identifiers are the final chunk's identifiers.
    pub fn transform(&self, docs: &[Vec<u32>], iters: usize) -> Vec<Vec<f64>> {
        let k = self.num_topics;
        let mut out = Vec::with_capacity(docs.len());
        for doc in docs {
            let words: Vec<usize> = doc
                .iter()
                .map(|&w| w as usize)
                .filter(|&w| w < self.num_types)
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
                        let val = theta[topic] * self.topic_word[topic][w];
                        p[topic] = val;
                        s += val;
                    }
                    if s > 0.0 {
                        for topic in 0..k {
                            counts[topic] += p[topic] / s;
                        }
                    } else {
                        for topic in 0..k {
                            counts[topic] += theta[topic];
                        }
                    }
                }
                for topic in 0..k {
                    theta[topic] = counts[topic] + self.alpha;
                }
                normalise(&mut theta);
            }
            out.push(theta);
        }
        out
    }
}