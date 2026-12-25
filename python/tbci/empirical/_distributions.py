"""Distribution functions implemented with the Python standard library.

No SciPy dependency is used at runtime. Accuracy is checked against SciPy in the
test suite. Algorithms follow standard regularized incomplete gamma and beta
continued fractions and bisection for quantiles.
"""

from __future__ import annotations

import math


_SQRT2 = math.sqrt(2.0)
_EPS = 2.220446049250313e-16


def normal_cdf(x):
    return 0.5 * math.erfc(-float(x) / _SQRT2)


def normal_sf(x):
    return 0.5 * math.erfc(float(x) / _SQRT2)


def normal_pdf(x):
    x = float(x)
    return math.exp(-0.5 * x * x) / math.sqrt(2.0 * math.pi)


def _normal_ppf_acklam(p):
    """Acklam's rational approximation followed by one Halley refinement."""
    a = [-3.969683028665376e01, 2.209460984245205e02, -2.759285104469687e02,
         1.383577518672690e02, -3.066479806614716e01, 2.506628277459239e00]
    b = [-5.447609879822406e01, 1.615858368580409e02, -1.556989798598866e02,
         6.680131188771972e01, -1.328068155288572e01]
    c = [-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e00,
         -2.549732539343734e00, 4.374664141464968e00, 2.938163982698783e00]
    d = [7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e00,
         3.754408661907416e00]
    plow = 0.02425
    phigh = 1.0 - plow
    if p < plow:
        q = math.sqrt(-2.0 * math.log(p))
        x = (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5])
        x /= ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0)
    elif p <= phigh:
        q = p - 0.5
        r = q * q
        x = (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5])
        x *= q
        x /= (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1.0)
    else:
        q = math.sqrt(-2.0 * math.log(1.0 - p))
        x = -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5])
        x /= ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0)
    # Halley step improves the approximation to near machine precision.
    for _ in range(2):
        error = normal_cdf(x) - p
        pdf = normal_pdf(x)
        if pdf == 0.0:
            break
        u = error / pdf
        x = x - u / (1.0 + 0.5 * x * u)
    return x


def normal_ppf(p):
    p = float(p)
    if not (0.0 < p < 1.0):
        if p == 0.0:
            return -math.inf
        if p == 1.0:
            return math.inf
        raise ValueError("p must lie in [0, 1]")
    return _normal_ppf_acklam(p)


def _gammainc_series(a, x):
    if x == 0.0:
        return 0.0
    ap = a
    term = 1.0 / a
    total = term
    for _ in range(100000):
        ap += 1.0
        term *= x / ap
        total += term
        if abs(term) <= abs(total) * _EPS:
            break
    return total * math.exp(-x + a * math.log(x) - math.lgamma(a))


def _gammainc_cf(a, x):
    tiny = 1.0e-300
    b = x + 1.0 - a
    c = 1.0 / tiny
    d = 1.0 / b if abs(b) > tiny else 1.0 / tiny
    h = d
    for i in range(1, 100000):
        an = -i * (i - a)
        b += 2.0
        d = an * d + b
        if abs(d) < tiny:
            d = tiny
        c = b + an / c
        if abs(c) < tiny:
            c = tiny
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) <= 10.0 * _EPS:
            break
    return math.exp(-x + a * math.log(x) - math.lgamma(a)) * h


def regularized_gamma_p(a, x):
    """Lower regularized incomplete gamma P(a, x)."""
    a = float(a)
    x = float(x)
    if a <= 0.0 or x < 0.0:
        raise ValueError("a must be positive and x must be non-negative")
    if x == 0.0:
        return 0.0
    if math.isinf(x):
        return 1.0
    if x < a + 1.0:
        return _gammainc_series(a, x)
    return 1.0 - _gammainc_cf(a, x)


def regularized_gamma_q(a, x):
    """Upper regularized incomplete gamma Q(a, x)."""
    a = float(a)
    x = float(x)
    if a <= 0.0 or x < 0.0:
        raise ValueError("a must be positive and x must be non-negative")
    if x == 0.0:
        return 1.0
    if math.isinf(x):
        return 0.0
    if x < a + 1.0:
        return 1.0 - _gammainc_series(a, x)
    return _gammainc_cf(a, x)


def chi2_cdf(x, df):
    df = float(df)
    x = float(x)
    if df <= 0.0:
        raise ValueError("df must be positive")
    if x <= 0.0:
        return 0.0
    return regularized_gamma_p(0.5 * df, 0.5 * x)


def chi2_sf(x, df):
    df = float(df)
    x = float(x)
    if df <= 0.0:
        raise ValueError("df must be positive")
    if x <= 0.0:
        return 1.0
    return regularized_gamma_q(0.5 * df, 0.5 * x)


def chi2_pvalue(x, df):
    if x <= 0.0:
        return 1.0
    return chi2_sf(x, df)


def _chi2_ppf_initial(p, df):
    if df == 1.0:
        z = normal_ppf(p)
        return z * z
    # Wilson-Hilferty approximation.
    z = normal_ppf(p)
    a = 2.0 / (9.0 * df)
    value = 1.0 - a + z * math.sqrt(a)
    if value <= 0.0:
        return max(df * 0.01, 1.0e-12)
    return df * value * value * value


def _bisect_quantile(cdf, p, lo, hi, tol=1e-13, max_iter=200):
    lo = float(lo)
    hi = float(hi)
    for _ in range(max_iter):
        mid = 0.5 * (lo + hi)
        pm = cdf(mid)
        if pm < p:
            lo = mid
        else:
            hi = mid
        if hi - lo <= tol * max(1.0, abs(mid)):
            break
    return 0.5 * (lo + hi)


def chi2_ppf(p, df):
    p = float(p)
    df = float(df)
    if not (0.0 < p < 1.0):
        if p == 0.0:
            return 0.0
        if p == 1.0:
            return math.inf
        raise ValueError("p must lie in [0, 1]")
    guess = _chi2_ppf_initial(p, df)
    width = max(1.0, guess * 0.5, math.sqrt(df))
    lo = max(0.0, guess - 4.0 * width)
    hi = guess + 4.0 * width
    while chi2_cdf(hi, df) < p:
        hi *= 2.0
    while chi2_cdf(lo, df) > p:
        lo = max(0.0, lo * 0.5)
    return _bisect_quantile(lambda x: chi2_cdf(x, df), p, lo, hi)


def _betacf(a, b, x):
    tiny = 1.0e-300
    qab = a + b
    qap = a + 1.0
    qam = a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < tiny:
        d = tiny
    d = 1.0 / d
    h = d
    for m in range(1, 100000):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < tiny:
            d = tiny
        c = 1.0 + aa / c
        if abs(c) < tiny:
            c = tiny
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < tiny:
            d = tiny
        c = 1.0 + aa / c
        if abs(c) < tiny:
            c = tiny
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) <= 10.0 * _EPS:
            break
    return h


def regularized_beta(x, a, b):
    """Regularized incomplete beta I_x(a, b)."""
    x = float(x)
    a = float(a)
    b = float(b)
    if a <= 0.0 or b <= 0.0:
        raise ValueError("a and b must be positive")
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    log_front = (
        math.lgamma(a + b)
        - math.lgamma(a)
        - math.lgamma(b)
        + a * math.log(x)
        + b * math.log1p(-x)
    )
    front = math.exp(log_front)
    if x < (a + 1.0) / (a + b + 2.0):
        return front * _betacf(a, b, x) / a
    return 1.0 - front * _betacf(b, a, 1.0 - x) / b


def t_cdf(t, df):
    df = float(df)
    t = float(t)
    if df <= 0.0:
        raise ValueError("df must be positive")
    if math.isnan(t):
        return float("nan")
    if math.isinf(t):
        return 1.0 if t > 0.0 else 0.0
    if df == 1.0:
        return 0.5 + math.atan(t) / math.pi
    x = df / (df + t * t)
    ib = regularized_beta(x, 0.5 * df, 0.5)
    if t >= 0.0:
        return 1.0 - 0.5 * ib
    return 0.5 * ib


def t_sf(t, df):
    df = float(df)
    t = float(t)
    if df <= 0.0:
        raise ValueError("df must be positive")
    if math.isnan(t):
        return float("nan")
    if math.isinf(t):
        return 0.0 if t > 0.0 else 1.0
    if df == 1.0:
        return 0.5 - math.atan(t) / math.pi
    x = df / (df + t * t)
    ib = regularized_beta(x, 0.5 * df, 0.5)
    if t >= 0.0:
        return 0.5 * ib
    return 1.0 - 0.5 * ib


def t_ppf(p, df):
    p = float(p)
    df = float(df)
    if not (0.0 < p < 1.0):
        if p == 0.0:
            return -math.inf
        if p == 1.0:
            return math.inf
        raise ValueError("p must lie in [0, 1]")
    if df <= 0.0:
        raise ValueError("df must be positive")
    if df == 1.0:
        return math.tan(math.pi * (p - 0.5))
    if p == 0.5:
        return 0.0
    if p < 0.5:
        return -t_ppf(1.0 - p, df)
    # Bracket the positive quantile and refine by bisection.
    lo = 0.0
    hi = max(1.0, normal_ppf(min(p, 1.0 - 1.0e-12)))
    iterations = 0
    while t_cdf(hi, df) < p and iterations < 100:
        hi *= 2.0
        iterations += 1
    return _bisect_quantile(lambda x: t_cdf(x, df), p, lo, hi)


def t_two_sided_pvalue(t, df):
    t = abs(float(t))
    if math.isnan(t):
        return float("nan")
    return min(1.0, 2.0 * t_sf(t, df))


def f_cdf(x, df1, df2):
    df1 = float(df1)
    df2 = float(df2)
    x = float(x)
    if df1 <= 0.0 or df2 <= 0.0:
        raise ValueError("degrees of freedom must be positive")
    if x <= 0.0:
        return 0.0
    if math.isinf(x):
        return 1.0
    z = df1 * x / (df1 * x + df2)
    return regularized_beta(z, 0.5 * df1, 0.5 * df2)


def f_sf(x, df1, df2):
    df1 = float(df1)
    df2 = float(df2)
    x = float(x)
    if df1 <= 0.0 or df2 <= 0.0:
        raise ValueError("degrees of freedom must be positive")
    if x <= 0.0:
        return 1.0
    if math.isinf(x):
        return 0.0
    z = df1 * x / (df1 * x + df2)
    return regularized_beta(df2 / (df1 * x + df2),
                            0.5 * df2, 0.5 * df1)


def f_pvalue(x, df1, df2):
    if x <= 0.0:
        return 1.0
    return f_sf(x, df1, df2)


def f_ppf(p, df1, df2):
    p = float(p)
    df1 = float(df1)
    df2 = float(df2)
    if not (0.0 < p < 1.0):
        if p == 0.0:
            return 0.0
        if p == 1.0:
            return math.inf
        raise ValueError("p must lie in [0, 1]")
    hi = max(1.0, float(df1))
    while f_cdf(hi, df1, df2) < p:
        hi *= 2.0
    return _bisect_quantile(lambda x: f_cdf(x, df1, df2), p, 0.0, hi)


def two_sided_normal_pvalue(stat):
    return min(1.0, 2.0 * normal_sf(abs(float(stat))))


def pvalue_for_stat(stat, df_denom=None, chi2=False):
    if chi2:
        return chi2_pvalue(float(stat), dt_min(df_denom, 1.0))
    if df_denom is not None:
        return t_two_sided_pvalue(float(stat), float(df_denom))
    return two_sided_normal_pvalue(stat)


def dt_min(value, default):
    return default if value is None else value