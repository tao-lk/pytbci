"""Design-matrix helpers: categorical encoding and spline bases."""

from __future__ import annotations

import numpy as np

def one_hot(values, *, drop_first=True, reference=None, prefix=""):
    """One-hot encode a categorical covariate for use as DMR features.

    Given a sequence of category labels (one per document), returns
    ``(matrix, names)`` where ``matrix`` is a ``(num_docs, num_categories)``
    float array of 0/1 indicators and ``names`` are the corresponding column
    names. One category is omitted as the reference (baseline) level, which
    avoids collinearity with the DMR/STM intercept; every coefficient is then a
    contrast *against that reference*, so which level is the reference sets what
    the effects mean.

    ``reference`` names the level to drop. When ``None`` (and ``drop_first=True``,
    the default), the alphabetically-first category is dropped; with three or more
    levels a warning names it, since which of several baselines is the reference
    shapes the whole story and a silent choice is easy to misread — pass
    ``reference=`` to choose it explicitly (and silence the warning).
    ``drop_first=False`` keeps every level (full dummy set, e.g. for a model
    without an intercept). Pass the result straight to ``DMR.fit(docs, matrix,
    feature_names=names)``; combine multiple covariates with ``numpy.hstack``.
    """
    import numpy as np
    import warnings

    values = list(values)
    categories = sorted(set(values))
    if reference is not None:
        if reference not in categories:
            raise ValueError(
                f"reference={reference!r} is not one of the categories "
                f"{categories}"
            )
        categories = [c for c in categories if c != reference]
    elif drop_first and categories:
        dropped = categories[0]
        categories = categories[1:]
        # Binary covariate: the baseline is unambiguous (only one other level), so
        # warning would be noise. With 3+ levels the reference genuinely shapes the
        # contrasts and a silent alphabetical choice is a Tier-1 footgun.
        if len(categories) >= 2:
            warnings.warn(
                f"one_hot: dropped the alphabetically-first level {dropped!r} as "
                "the reference, so every coefficient is a contrast against it. "
                "Pass reference= to choose the baseline explicitly (and silence "
                "this warning), or drop_first=False to keep all levels.",
                UserWarning,
                stacklevel=2,
            )
    index = {c: j for j, c in enumerate(categories)}
    matrix = np.zeros((len(values), len(categories)), dtype=np.float64)
    for i, v in enumerate(values):
        j = index.get(v)
        if j is not None:
            matrix[i, j] = 1.0
    names = [f"{prefix}{c}" for c in categories]
    return matrix, names

def _coerce_column(values):
    """Coerce a 1-D covariate column to a numpy array."""
    return np.asarray(values)


def _is_numeric(values):
    try:
        np.asarray(values, dtype=np.float64)
        return True
    except (TypeError, ValueError):
        return False


def _categories(values):
    return sorted(set(values), key=lambda v: str(v))


def _encode(values, levels):
    return np.array([[1.0 if v == lv else 0.0 for lv in levels] for v in values], dtype=np.float64)


def _ordered_levels(values):
    return _categories(values)


def spline(x, df=4, knots=None, name="x"):
    """Restricted (natural) cubic-spline basis for a covariate — the building
    block for nonlinear prevalence terms like R ``stm``'s ``~ s(day)``.

    Uses Harrell's restricted-cubic-spline parameterization: `df+1` knots (at
    evenly spaced quantiles of `x` unless `knots` is given) yield `df` basis
    columns whose first is the linear term. ``np.column_stack`` the result into
    your design matrix and extend ``feature_names`` with the returned names.

    Columns are named ``spline(<name>, df=<df>)[<i>]`` — the same convention the
    ``spline(...)`` term in a formula produces (#775 T4.2), so a raw-``X`` design
    built with this helper labels its columns identically to
    :func:`design_matrix`. Pass ``name=`` (the covariate's name) to match a
    specific formula column; it defaults to ``"x"``.

    Returns ``(basis (n, df), names)``.
    """
    x = np.asarray(x, dtype=np.float64).ravel()
    if df < 2:
        raise ValueError("spline df must be >= 2")
    if knots is None:
        knots = np.quantile(x, np.linspace(0.0, 1.0, df + 1))
    t = np.asarray(knots, dtype=np.float64)
    k = len(t)
    if k < 3:
        raise ValueError("need at least 3 knots (df >= 2)")
    denom = (t[-1] - t[0]) ** 2

    def cube(u):
        return np.clip(u, 0.0, None) ** 3

    cols = [x]
    for j in range(k - 2):
        term = (
            cube(x - t[j])
            - cube(x - t[k - 2]) * (t[k - 1] - t[j]) / (t[k - 1] - t[k - 2])
            + cube(x - t[k - 1]) * (t[k - 2] - t[j]) / (t[k - 1] - t[k - 2])
        ) / denom
        cols.append(term)
    basis = np.column_stack(cols)
    names = [f"spline({name}, df={df})[{j}]" for j in range(basis.shape[1])]
    return basis, names


def _bspline_order_bases(x, knots, order):
    """Cox--de Boor: order-1..`order` B-spline bases on the augmented knot vector.

    Returns a list ``Nk`` where ``Nk[k]`` is the order-``k`` (degree ``k-1``)
    basis evaluated at ``x``, shape ``(len(x), len(knots) - k)``. The last
    positive-width knot span is right-closed so ``x`` at the right boundary knot
    lands in the final basis function -- ``splines::splineDesign``'s endpoint rule.
    """
    x = np.asarray(x, dtype=np.float64)
    t = np.asarray(knots, dtype=np.float64)
    nk = len(t)
    last_pos = max(i for i in range(nk - 1) if t[i + 1] > t[i])
    n1 = np.zeros((len(x), nk - 1), dtype=np.float64)
    for i in range(nk - 1):
        left, right = t[i], t[i + 1]
        if right <= left:
            continue  # zero-width span from a repeated knot
        if i == last_pos:
            n1[:, i] = (x >= left) & (x <= right)
        else:
            n1[:, i] = (x >= left) & (x < right)
    nk_list = [None, n1]
    for k in range(2, order + 1):
        prev = nk_list[k - 1]
        cur = np.zeros((len(x), nk - k), dtype=np.float64)
        for i in range(nk - k):
            d1 = t[i + k - 1] - t[i]
            d2 = t[i + k] - t[i + 1]
            term = np.zeros(len(x))
            if d1 > 0:
                term = term + (x - t[i]) / d1 * prev[:, i]
            if d2 > 0:
                term = term + (t[i + k] - x) / d2 * prev[:, i + 1]
            cur[:, i] = term
        nk_list.append(cur)
    return nk_list


def _bspline_derivs(x, knots, order, max_deriv):
    """Value and derivatives 0..`max_deriv` of the order-`order` B-spline basis.

    Returns a list ``D`` of length ``max_deriv + 1`` where ``D[r]`` is the
    ``r``-th derivative, shape ``(len(x), len(knots) - order)``. Used both for
    the basis itself (``r=0``) and for R's boundary Taylor extrapolation.
    """
    x = np.asarray(x, dtype=np.float64)
    t = np.asarray(knots, dtype=np.float64)
    nk = len(t)
    bases = _bspline_order_bases(x, t, order)
    table = {0: {m: bases[m] for m in range(1, order + 1)}}
    for r in range(1, max_deriv + 1):
        table[r] = {1: np.zeros((len(x), nk - 1))}  # derivative of a step basis is 0
        for m in range(2, order + 1):
            lower = table[r - 1][m - 1]
            cur = np.zeros((len(x), nk - m), dtype=np.float64)
            for i in range(nk - m):
                d1 = t[i + m - 1] - t[i]
                d2 = t[i + m] - t[i + 1]
                val = np.zeros(len(x))
                if d1 > 0:
                    val = val + lower[:, i] / d1
                if d2 > 0:
                    val = val - lower[:, i + 1] / d2
                cur[:, i] = (m - 1) * val
            table[r][m] = cur
    return [table[r][order] for r in range(max_deriv + 1)]


def _shove_boundary_knots(interior, b0, b1):
    """Replicate R ``splines::bs``: an interior (quantile) knot that lands exactly
    on a boundary knot is shoved 1/8 of the gap toward the nearest distinct
    interior knot, so a spike-at-boundary covariate still yields a well-defined
    basis. Matches R's warning-free shove for the not-all-equal case.
    """
    interior = np.array(interior, dtype=np.float64)  # already sorted (quantiles)
    if interior.size == 0:
        return interior
    if interior.min() == b0:  # R: range(knots)[1] %in% Boundary.knots
        i = interior == b0
        above = interior[interior > b0]
        if above.size:  # not all interior knots equal the boundary
            interior[i] = b0 + (above.min() - b0) / 8.0
    if interior.max() == b1:
        i = interior == b1
        below = interior[interior < b1]
        if below.size:
            interior[i] = b1 - (b1 - below.max()) / 8.0
    return np.sort(interior)


def _bs_knots(x, df, degree, knots=None, boundary_knots=None):
    """Interior and boundary knots for a B-spline basis (R ``splines::bs`` rule).

    Boundary knots default to ``range(x)``; interior knots to the ``df - degree``
    type-7 quantiles of ``x`` (numpy's default interpolation matches R's), with any
    knot coinciding with a boundary shoved inside as R does. Returns
    ``(interior (k,), (b0, b1))``. The formula layer captures these at fit time and
    replays them on the prediction grid so both share one basis.

    When boundary knots are derived from ``x`` (the training call), ``x`` must be
    finite and non-constant -- R ``stm`` likewise needs complete, varying metadata.
    On the prediction path ``boundary_knots`` is supplied, so the grid is not
    re-checked (R extrapolates beyond the boundary there).
    """
    x = np.asarray(x, dtype=np.float64).ravel()
    if boundary_knots is None:
        if not np.all(np.isfinite(x)):
            raise ValueError(
                "covariate for a B-spline (bs/s) contains non-finite values (NaN "
                "or inf). Prevalence covariates must be complete, as R stm's "
                "metadata must be; drop or impute the missing values first."
            )
        b0, b1 = float(np.min(x)), float(np.max(x))
        if b1 <= b0:
            raise ValueError(
                "covariate for a B-spline (bs/s) is constant (all values equal); a "
                "spline basis needs a covariate that varies."
            )
    else:
        b0, b1 = float(boundary_knots[0]), float(boundary_knots[1])
    if knots is None:
        n_interior = df - degree
        if n_interior > 0:
            probs = np.linspace(0.0, 1.0, n_interior + 2)[1:-1]
            interior = _shove_boundary_knots(np.quantile(x, probs), b0, b1)
        else:
            interior = np.array([], dtype=np.float64)
    else:
        interior = np.sort(np.asarray(knots, dtype=np.float64).ravel())
    return interior, (b0, b1)


def bs(x, df=10, *, degree=3, knots=None, boundary_knots=None, name="x"):
    """B-spline basis, **column-identical to R** ``splines::bs`` (and so to
    ``stm``'s ``s()`` smooth prevalence term).

    This is the polynomial-spline basis R ``stm`` puts on a continuous prevalence
    covariate when you write ``prevalence = ~ s(day)``. Prefer it over
    :func:`spline` (a restricted natural cubic spline) when you want a design that
    matches R ``stm`` term for term -- for example when ``tbci.STM`` is a
    baseline in a comparison study. For a fair full-strength STM, wrap every
    continuous prevalence covariate in ``bs``/``s`` (or the ``s(...)`` formula
    term); a raw linear covariate is a weaker model than R ``stm``'s default.

    Interior knots are placed at type-7 quantiles of ``x`` (R's default), boundary
    knots at ``range(x)``. Points outside the boundary use R's degree-``degree``
    Taylor extrapolation, so the basis matches ``predict(bs_obj, newx)`` off the
    data range too. Pass ``knots=`` (interior) and ``boundary_knots=`` to re-apply
    a training basis to new data -- this is what the ``bs(...)`` formula term does
    under the hood so a fitted design and a prediction grid share one basis.

    ``df`` counts columns (``df - degree`` interior knots); the default ``df=10``
    matches R ``stm``'s ``s()``. No intercept column is produced (R's
    ``intercept=FALSE``), because :meth:`STM.fit` prepends its own intercept.

    Returns ``(basis (n, df), names)``; column ``i`` is named
    ``bs(<name>, df=<df>)[<i>]``.
    """
    x = np.asarray(x, dtype=np.float64).ravel()
    order = degree + 1
    interior, (b0, b1) = _bs_knots(x, df, degree, knots, boundary_knots)
    all_knots = np.concatenate(
        [np.repeat(b0, order), np.sort(interior), np.repeat(b1, order)]
    )
    n_basis = len(all_knots) - order
    basis = np.zeros((len(x), n_basis), dtype=np.float64)

    inside = (x >= b0) & (x <= b1)
    if np.any(inside):
        basis[inside] = _bspline_derivs(x[inside], all_knots, order, 0)[0]

    # Out-of-boundary: order-`degree` Taylor expansion at the nearest boundary
    # knot, exactly as splines::bs does for predict() beyond the data range.
    from math import factorial

    for outside, pivot in ((x < b0, b0), (x > b1, b1)):
        if not np.any(outside):
            continue
        derivs = _bspline_derivs(np.array([pivot]), all_knots, order, degree)
        tt = np.vstack([d[0] for d in derivs])  # (degree+1, n_basis)
        dx = x[outside] - pivot
        powers = np.vstack([dx ** r for r in range(degree + 1)]).T
        fact = np.array([factorial(r) for r in range(degree + 1)], dtype=np.float64)
        basis[outside] = powers @ (tt / fact[:, None])

    basis = basis[:, 1:]  # intercept=FALSE: drop the first B-spline column
    names = [f"bs({name}, df={df})[{j}]" for j in range(basis.shape[1])]
    return basis, names


def s(x, df=None, *, degree=3, knots=None, boundary_knots=None, name="x"):
    """R ``stm``'s smooth prevalence term ``s(x)`` -- a thin wrapper over
    :func:`bs` with ``stm``'s default degrees of freedom.

    ``stm::s`` uses ``df = min(10, n_unique(x) - 1)`` when ``df`` is not given, so
    a low-cardinality covariate (say an integer ``depth`` with only a handful of
    distinct values) gets a smaller, well-conditioned basis while a continuous
    covariate gets the full ``df=10``. This is the term to reach for when porting
    an R ``stm`` ``prevalence = ~ s(day)`` design; on the data range the columns
    are identical to R's to machine precision (R's polynomial extrapolation off the
    range is reproduced to a looser tolerance).

    Returns ``(basis, names)`` -- see :func:`bs`.
    """
    x = np.asarray(x, dtype=np.float64).ravel()
    if df is None:
        df = min(10, len(np.unique(x)) - 1)
    basis, _ = bs(x, df=df, degree=degree, knots=knots,
                  boundary_knots=boundary_knots, name=name)
    names = [f"s({name}, df={df})[{j}]" for j in range(basis.shape[1])]
    return basis, names


def interaction(a, b, name="interaction"):
    """Interaction columns between two covariate blocks (all pairwise products of
    their columns) — for terms like R ``stm``'s ``~ treatment * party``.

    `a`, `b` are 1-D or 2-D arrays with the same number of rows. Returns
    ``(products (n, ncols), names)``; ``np.column_stack`` into your design matrix.
    """
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    a = a.reshape(a.shape[0], -1)
    b = b.reshape(b.shape[0], -1)
    if a.shape[0] != b.shape[0]:
        raise ValueError("a and b must have the same number of rows")
    cols = []
    names = []
    multi = a.shape[1] > 1 or b.shape[1] > 1
    for i in range(a.shape[1]):
        for j in range(b.shape[1]):
            cols.append(a[:, i] * b[:, j])
            names.append(f"{name}_{i}x{j}" if multi else name)
    return np.column_stack(cols), names


def align_corpus(new_docs, model):
    """Restrict token lists to the fitted model's vocabulary before transform.

    Each document in `new_docs` is filtered to keep only tokens that appear in
    ``model.vocabulary``. Tokens outside that vocabulary are silently dropped.
    Documents that become empty after filtering are represented as empty lists.

    Parameters
    ----------
    new_docs : list[list[str]]
        Token lists for the new documents (one list per document).
    model : fitted STM or CTM
        A fitted model with a ``vocabulary`` attribute (list of strings).

    Returns
    -------
    list[list[str]]
        Aligned token lists ready to pass to ``model.transform`` or
        ``tbci.stm.transform``. Each output list is a subset of the
        corresponding input list, with out-of-vocabulary tokens removed.
    """
    vocab_set = set(model.vocabulary)
    return [[tok for tok in doc if tok in vocab_set] for doc in new_docs]

from .formulas import design_matrix, design_matrix_predict

__all__ = ["one_hot", "spline", "bs", "s", "interaction", "align_corpus", "design_matrix", "design_matrix_predict"]
