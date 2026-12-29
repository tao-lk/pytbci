//! Gaussian Fisher-z conditional independence kernels and PC-stable skeleton
//! search used by `tbci.empirical.discovery`.
//!
//! All routines operate on a correlation matrix so row counts only enter the
//! degrees of freedom. The linear algebra is dense Gauss-Jordan elimination
//! with partial pivoting; inputs are validated at the Python boundary.

use numpy::ndarray::{Array2, ArrayView2};
use numpy::{PyArray1, PyArray2, PyReadonlyArray2, ToPyArray};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

#[cfg(unix)]
#[link(name = "m")]
extern "C" {
    fn erfc(x: f64) -> f64;
}

#[cfg(windows)]
extern "C" {
    fn erfc(x: f64) -> f64;
}

fn erfc_value(x: f64) -> f64 {
    // The C runtime supplies a correctly rounded erfc on every supported
    // platform; routing through an extern avoids unstable Rust libm APIs.
    unsafe { erfc(x) }
}

fn invert(matrix: &[Vec<f64>]) -> Option<Vec<Vec<f64>>> {
    let n = matrix.len();
    if n == 0 {
        return Some(Vec::new());
    }
    let mut aug: Vec<Vec<f64>> = Vec::with_capacity(n);
    for i in 0..n {
        let mut row = matrix[i].clone();
        row.extend((0..n).map(|j| if i == j { 1.0 } else { 0.0 }));
        aug.push(row);
    }
    for col in 0..n {
        let mut pivot = col;
        let mut best = aug[col][col].abs();
        for row in (col + 1)..n {
            let value = aug[row][col].abs();
            if value > best {
                best = value;
                pivot = row;
            }
        }
        if !best.is_finite() || best < 1e-14 {
            return None;
        }
        if pivot != col {
            aug.swap(col, pivot);
        }
        let scale = aug[col][col];
        for value in aug[col].iter_mut() {
            *value /= scale;
        }
        for row in 0..n {
            if row == col {
                continue;
            }
            let factor = aug[row][col];
            if factor == 0.0 {
                continue;
            }
            for j in 0..(2 * n) {
                aug[row][j] -= factor * aug[col][j];
            }
        }
    }
    Some(
        aug.into_iter()
            .map(|row| row[n..].to_vec())
            .collect::<Vec<_>>(),
    )
}

fn partial_correlation(
    corr: &ArrayView2<'_, f64>,
    x: usize,
    y: usize,
    cond: &[usize],
) -> Option<f64> {
    let dim = corr.shape()[0];
    if x >= dim || y >= dim || cond.iter().any(|&v| v >= dim) {
        return None;
    }
    if cond.is_empty() {
        let r = corr[[x, y]];
        return if r.is_finite() { Some(r) } else { None };
    }
    let mut idx = Vec::with_capacity(cond.len() + 2);
    idx.push(x);
    idx.push(y);
    idx.extend_from_slice(cond);
    let m = idx.len();
    let mut sub = vec![vec![0.0f64; m]; m];
    for i in 0..m {
        for j in 0..m {
            sub[i][j] = corr[[idx[i], idx[j]]];
        }
    }
    let inv = invert(&sub)?;
    let denom = (inv[0][0] * inv[1][1]).abs().sqrt();
    if denom < 1e-15 {
        return Some(0.0);
    }
    Some(-inv[0][1] / denom)
}

fn fisher_z_pvalue(
    corr: &ArrayView2<'_, f64>,
    n: f64,
    x: usize,
    y: usize,
    cond: &[usize],
) -> Option<f64> {
    let r = partial_correlation(corr, x, y, cond)?;
    let r = r.clamp(-1.0 + 1e-10, 1.0 - 1e-10);
    let z = 0.5 * ((1.0 + r) / (1.0 - r)).ln();
    let dof = n - cond.len() as f64 - 3.0;
    if dof < 1.0 {
        return Some(1.0);
    }
    let stat = dof.sqrt() * z.abs();
    Some(erfc_value(stat / std::f64::consts::SQRT_2).min(1.0))
}

#[pyfunction]
pub fn fisher_z_batch<'py>(
    py: Python<'py>,
    corr: PyReadonlyArray2<'py, f64>,
    n: usize,
    queries: Vec<(usize, usize, Vec<usize>)>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let view = corr.as_array();
    if view.shape()[0] != view.shape()[1] {
        return Err(PyValueError::new_err("corr must be square"));
    }
    let mut out = Vec::with_capacity(queries.len());
    for (x, y, cond) in queries {
        let p = fisher_z_pvalue(&view, n as f64, x, y, &cond)
            .ok_or_else(|| PyValueError::new_err("singular correlation submatrix"))?;
        out.push(p);
    }
    Ok(out.to_pyarray_bound(py))
}

fn combinations(n: usize, k: usize, start: usize, current: &mut Vec<usize>, out: &mut Vec<Vec<usize>>) {
    if current.len() == k {
        out.push(current.clone());
        return;
    }
    if k == 0 {
        out.push(Vec::new());
        return;
    }
    for v in start..n {
        current.push(v);
        combinations(n, k, v + 1, current, out);
        current.pop();
    }
}

#[pyfunction]
pub fn pc_skeleton<'py>(
    py: Python<'py>,
    corr: PyReadonlyArray2<'py, f64>,
    n: usize,
    alpha: f64,
    max_k: usize,
    forbidden: Vec<(usize, usize)>,
    required: Vec<(usize, usize)>,
) -> PyResult<(Bound<'py, PyArray2<i64>>, Vec<(usize, usize, Vec<usize>)>)> {
    let view = corr.as_array();
    let dim = view.shape()[0];
    if view.shape()[1] != dim {
        return Err(PyValueError::new_err("corr must be square"));
    }
    let mut adj = vec![vec![1i64; dim]; dim];
    for i in 0..dim {
        adj[i][i] = 0;
    }
    let mut required_pairs = std::collections::HashSet::new();
    for (a, b) in required {
        if a < dim && b < dim && a != b {
            required_pairs.insert((a.min(b), a.max(b)));
        }
    }
    for (a, b) in forbidden {
        if a < dim && b < dim && a != b {
            let key = (a.min(b), a.max(b));
            if !required_pairs.contains(&key) {
                adj[a][b] = 0;
                adj[b][a] = 0;
            }
        }
    }
    let mut sep_sets: Vec<(usize, usize, Vec<usize>)> = Vec::new();
    for k in 0..=max_k {
        let frozen = adj.clone();
        let mut active = false;
        'scan: for x in 0..dim {
            for y in 0..dim {
                if x != y && frozen[x][y] != 0 {
                    let degree: i64 = frozen[x].iter().sum();
                    if degree - 1 >= k as i64 {
                        active = true;
                        break 'scan;
                    }
                }
            }
        }
        if !active {
            break;
        }
        for x in 0..dim {
            for y in 0..dim {
                if x == y || adj[x][y] == 0 || frozen[x][y] == 0 {
                    continue;
                }
                if required_pairs.contains(&(x.min(y), x.max(y))) {
                    continue;
                }
                let nbrs: Vec<usize> = (0..dim)
                    .filter(|&v| frozen[x][v] != 0 && v != y)
                    .collect();
                if nbrs.len() < k {
                    continue;
                }
                let mut subsets = Vec::new();
                if k == 0 {
                    subsets.push(Vec::new());
                } else {
                    let mut current = Vec::with_capacity(k);
                    combinations(nbrs.len(), k, 0, &mut current, &mut subsets);
                }
                for subset in subsets {
                    let cond: Vec<usize> = subset.iter().map(|&idx| nbrs[idx]).collect();
                    let p = fisher_z_pvalue(&view, n as f64, x, y, &cond)
                        .ok_or_else(|| PyValueError::new_err("singular correlation submatrix"))?;
                    if p > alpha {
                        adj[x][y] = 0;
                        adj[y][x] = 0;
                        let key = (x.min(y), x.max(y));
                        if !sep_sets.iter().any(|(a, b, _)| *a == key.0 && *b == key.1) {
                            sep_sets.push((key.0, key.1, cond));
                        }
                        break;
                    }
                }
            }
        }
    }
    let flat: Vec<i64> = adj.into_iter().flatten().collect();
    let array = Array2::from_shape_vec((dim, dim), flat)
        .map_err(|err| PyValueError::new_err(err.to_string()))?
        .to_pyarray_bound(py);
    Ok((array, sep_sets))
}