mod coh {
    use super::HashMap;

pub const SENTINEL: u32 = u32::MAX;

fn merged_starts(positions: &[u32], w: u32, s_max: u32) -> Vec<(u32, u32)> {
    let mut out: Vec<(u32, u32)> = Vec::with_capacity(positions.len());
    for &p in positions {
        let lo = p.saturating_sub(w - 1);
        let hi = p.min(s_max);
        if lo > hi {
            continue;
        }
        if let Some(last) = out.last_mut() {
            if lo <= last.1 + 1 {
                // Overlapping or adjacent: extend the current run.
                if hi > last.1 {
                    last.1 = hi;
                }
                continue;
            }
        }
        out.push((lo, hi));
    }
    out
}

fn interval_len(merged: &[(u32, u32)]) -> u64 {
    merged.iter().map(|&(lo, hi)| (hi - lo + 1) as u64).sum()
}

fn intersect_len(a: &[(u32, u32)], b: &[(u32, u32)]) -> u64 {
    let (mut i, mut j) = (0usize, 0usize);
    let mut total = 0u64;
    while i < a.len() && j < b.len() {
        let lo = a[i].0.max(b[j].0);
        let hi = a[i].1.min(b[j].1);
        if lo <= hi {
            total += (hi - lo + 1) as u64;
        }
        if a[i].1 < b[j].1 {
            i += 1;
        } else {
            j += 1;
        }
    }
    total
}

pub fn cooccurrence(
    docs: &[Vec<u32>],
    num_relevant: usize,
    pairs: &[(u32, u32)],
    window: u32,
) -> (Vec<f64>, Vec<f64>, f64) {
    let mut occ = vec![0.0f64; num_relevant];
    let mut co = vec![0.0f64; pairs.len()];
    let mut n_windows = 0.0f64;

    // Adjacency keyed on the smaller endpoint, so each pair is visited once.
    let mut adj: Vec<Vec<(u32, u32)>> = vec![Vec::new(); num_relevant];
    for (pidx, &(a, b)) in pairs.iter().enumerate() {
        adj[a as usize].push((b, pidx as u32));
    }

    let mut posmap: HashMap<u32, Vec<u32>> = HashMap::new();
    let mut merged: HashMap<u32, Vec<(u32, u32)>> = HashMap::new();

    for doc in docs {
        let l = doc.len();
        if l == 0 {
            continue;
        }
        let w = if window > 0 { window as usize } else { l };
        let num_win = if l <= w { 1 } else { l - w + 1 };
        n_windows += num_win as f64;

        // Group the relevant tokens by word; positions stay ascending.
        posmap.clear();
        for (i, &id) in doc.iter().enumerate() {
            if id != SENTINEL {
                posmap.entry(id).or_default().push(i as u32);
            }
        }
        if posmap.is_empty() {
            continue;
        }

        if l <= w {
            // One whole-document window: boolean presence per word / pair.
            for &a in posmap.keys() {
                occ[a as usize] += 1.0;
                for &(b, pidx) in &adj[a as usize] {
                    if posmap.contains_key(&b) {
                        co[pidx as usize] += 1.0;
                    }
                }
            }
        } else {
            let s_max = (l - w) as u32; // valid starts: [0, s_max], count l - w + 1
            merged.clear();
            for (&a, positions) in posmap.iter() {
                let m = merged_starts(positions, w as u32, s_max);
                occ[a as usize] += interval_len(&m) as f64;
                merged.insert(a, m);
            }
            for &a in posmap.keys() {
                let ma = &merged[&a];
                for &(b, pidx) in &adj[a as usize] {
                    if let Some(mb) = merged.get(&b) {
                        co[pidx as usize] += intersect_len(ma, mb) as f64;
                    }
                }
            }
        }
    }
    (occ, co, n_windows)
}
}
