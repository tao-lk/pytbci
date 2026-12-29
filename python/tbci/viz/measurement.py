"""Panels for measurement-error correction, reliability and validation debiasing."""

from __future__ import annotations

import numpy as np

from . import theme
from .base import Panel


def _normal_z(level):
    from ..empirical._distributions import normal_ppf

    return float(normal_ppf(0.5 + float(level) / 2.0))


def _result_ci(result, level):
    if hasattr(result, "conf_int"):
        try:
            ci = np.asarray(result.conf_int(level=level), dtype=np.float64)
            if ci.ndim == 2 and ci.shape[1] == 2:
                return ci[:, 0], ci[:, 1]
        except Exception:
            pass
    params = np.asarray(result.params, dtype=np.float64).reshape(-1)
    se = np.asarray(result.std_errors, dtype=np.float64).reshape(-1)
    z = _normal_z(level)
    return params - z * se, params + z * se


def _block_ci(params, se, level):
    params = np.asarray(params, dtype=np.float64).reshape(-1)
    se = np.asarray(se, dtype=np.float64).reshape(-1)
    z = _normal_z(level)
    return params - z * se, params + z * se


def _names_of(result, count):
    names = [str(name) for name in getattr(result, "names", [])]
    if len(names) != count:
        names = ["b%d" % (j + 1) for j in range(count)]
    return names


def _keep_mask(names, exclude):
    blocked = {str(item).lower() for item in exclude}
    mask = [name.lower() not in blocked for name in names]
    if not any(mask):
        mask = [True] * len(names)
    return np.asarray(mask, dtype=bool)


class ReliabilityPlot(Panel):
    """Reliability of observed or model-generated scores."""

    title = "Score reliability"

    def __init__(self, result, *, threshold=0.7, exclude=("const", "intercept")):
        rows = []
        variance = None
        n_obs = int(getattr(result, "n_obs", 0) or getattr(result, "nobs", 0) or 0)
        if hasattr(result, "reliability_single") and hasattr(result, "reliability_average"):
            single = float(result.reliability_single)
            average = float(result.reliability_average)
            rows = [
                {"item": "single measurement", "value": single, "kind": "single"},
                {"item": "replicate average", "value": average, "kind": "average"},
            ]
            variance = {
                "between": float(getattr(result, "variance_between", np.nan)),
                "within": float(getattr(result, "variance_within", np.nan)),
                "replicates": int(getattr(result, "n_replicates", 0) or 0),
            }
        else:
            rel = getattr(result, "reliability", result)
            names = _names_of(result, int(np.asarray(getattr(result, "params", [])).size))
            if isinstance(rel, dict):
                rows = [
                    {"item": str(key), "value": float(value), "kind": "reliability"}
                    for key, value in rel.items()
                ]
            else:
                arr = np.asarray(rel, dtype=np.float64).reshape(-1)
                if arr.size == 0:
                    raise ValueError("result carries no reliability values")
                if arr.size == 1 and len(names) > 1:
                    names = [str(getattr(result, "method", "score"))]
                if arr.size == 1:
                    names = names[:1]
                keep = _keep_mask(names[: arr.size], exclude)
                rows = [
                    {"item": names[i], "value": float(arr[i]), "kind": "reliability"}
                    for i in range(arr.size) if keep[i]
                ]
        if not rows:
            raise ValueError("no reliability values to plot")
        self._rows = rows
        self._threshold = float(threshold)
        self._variance = variance
        self._nobs = n_obs

    def to_frame(self):
        import pandas as pd

        return pd.DataFrame(self._rows, columns=["item", "value", "kind"])

    def _figsize(self):
        return (6.4, max(2.6, 0.46 * len(self._rows) + 1.6))

    def _draw(self, fig):
        t = theme.tokens()
        ax = fig.subplots()
        theme.style_axes(ax, grid="x", spines=("top", "right", "left"))
        rows = self._rows
        y = np.arange(len(rows))
        colors = [t["primary"] if row["kind"] != "average" else t["accent"] for row in rows]
        ax.barh(y, [row["value"] for row in rows], color=colors, height=0.56, zorder=2)
        ax.axvline(self._threshold, color=t["muted"], lw=1.0, ls=(0, (3, 2)), zorder=1)
        for i, row in enumerate(rows):
            ax.text(min(max(row["value"], 0.0), 1.0) + 0.015, i, f"{row['value']:.3f}",
                    va="center", ha="left", fontsize=9.4, color=t["muted"], zorder=3)
        ax.set_xlim(0.0, 1.08)
        ax.set_ylim(-0.6, len(rows) - 0.4)
        ax.set_yticks(y)
        ax.set_yticklabels([row["item"] for row in rows], fontsize=9.8, color=t["ink_soft"])
        ax.tick_params(axis="y", length=0, pad=6)
        ax.set_xlabel(theme.tr("Reliability", "信度"))
        parts = []
        if self._nobs:
            parts.append(theme.tr("n = {n}", "n={n}", n=self._nobs))
        if self._variance is not None:
            between = self._variance["between"]
            within = self._variance["within"]
            if np.isfinite(between) and np.isfinite(within):
                parts.append(theme.tr(
                    "between variance {b:.3f} · within variance {w:.3f}",
                    "组间方差{b:.3f} · 组内方差{w:.3f}", b=between, w=within,
                ))
            if self._variance["replicates"]:
                parts.append(theme.tr("replicates {r}", "重复次数{r}", r=self._variance["replicates"]))
        subtitle = " · ".join(parts)
        theme.left_title(ax, theme.tr(self.title, "评分信度"), subtitle)


def _paired_rows(names, estimates, lows, highs, names_other, estimates_other,
                 lows_other, highs_other, exclude):
    count = min(len(names), len(estimates), len(estimates_other))
    rows = []
    for i in range(count):
        if names[i].lower() in {str(item).lower() for item in exclude}:
            continue
        rows.append({
            "term": names[i],
            "estimate": float(estimates[i]),
            "low": float(lows[i]),
            "high": float(highs[i]),
            "estimate_other": float(estimates_other[i]),
            "low_other": float(lows_other[i]),
            "high_other": float(highs_other[i]),
        })
    if not rows:
        for i in range(count):
            rows.append({
                "term": names[i],
                "estimate": float(estimates[i]),
                "low": float(lows[i]),
                "high": float(highs[i]),
                "estimate_other": float(estimates_other[i]),
                "low_other": float(lows_other[i]),
                "high_other": float(highs_other[i]),
            })
    return rows


def _draw_paired(fig, rows, *, label_a, label_b, title, subtitle, xlabel):
    t = theme.tokens()
    ax = fig.subplots()
    theme.style_axes(ax, grid="x", spines=("top", "right", "left"))
    if not rows:
        ax.text(0.5, 0.5, theme.tr("No estimates to plot", "没有可绘制的估计"),
                ha="center", va="center", transform=ax.transAxes, color=t["muted"])
        ax.set_axis_off()
        return
    y = np.arange(len(rows))
    ax.axvline(0.0, color=t["zero"], lw=1.0, zorder=1)
    finite = [
        abs(value)
        for row in rows
        for value in (row["low"], row["high"], row["low_other"], row["high_other"],
                      row["estimate"], row["estimate_other"])
        if np.isfinite(value)
    ]
    span = max(finite) if finite else 1.0
    span = max(span, 1e-12)
    for i, row in enumerate(rows):
        ax.errorbar(
            row["estimate_other"], i - 0.14,
            xerr=[[row["estimate_other"] - row["low_other"]],
                  [row["high_other"] - row["estimate_other"]]],
            fmt="o", color=t["muted"], ecolor=t["muted"], ms=5.2, lw=1.6,
            capsize=2.0, zorder=2, alpha=0.9,
        )
        ax.errorbar(
            row["estimate"], i + 0.14,
            xerr=[[row["estimate"] - row["low"]], [row["high"] - row["estimate"]]],
            fmt="o", color=t["primary"], ecolor=t["primary"], ms=5.6, lw=1.8,
            capsize=2.0, zorder=3,
        )
    ax.plot([], [], "o", color=t["muted"], ms=5.2, lw=1.6, label=label_a)
    ax.plot([], [], "o", color=t["primary"], ms=5.6, lw=1.8, label=label_b)
    theme.auto_legend(ax, frameon=False, ncol=2)
    ax.set_xlim(-span * 1.25, span * 1.25)
    ax.set_ylim(-0.65, len(rows) - 0.35)
    ax.set_yticks(y)
    ax.set_yticklabels([row["term"] for row in rows], fontsize=9.7, color=t["ink_soft"])
    ax.tick_params(axis="y", length=0, pad=6)
    ax.set_xlabel(xlabel)
    theme.left_title(ax, title, subtitle)


class AttenuationPlot(Panel):
    """Observed and attenuation-corrected coefficients with intervals."""

    title = "Attenuation correction"

    def __init__(self, result, *, level=0.95, exclude=("const", "intercept")):
        if not hasattr(result, "params") or getattr(result, "uncorrected", None) is None:
            raise ValueError("result must carry corrected and uncorrected estimates")
        names = _names_of(result, int(np.asarray(result.params).size))
        corrected = np.asarray(result.params, dtype=np.float64).reshape(-1)
        low, high = _result_ci(result, level)
        uncorrected = result.uncorrected
        if hasattr(uncorrected, "params"):
            raw = np.asarray(uncorrected.params, dtype=np.float64).reshape(-1)
            raw_names = [str(name) for name in getattr(uncorrected, "names", names)]
            if hasattr(uncorrected, "std_errors"):
                raw_se = np.asarray(uncorrected.std_errors, dtype=np.float64).reshape(-1)
            else:
                raw_se = np.sqrt(np.maximum(np.diag(np.asarray(uncorrected.cov)), 0.0))
            raw_low, raw_high = _block_ci(raw, raw_se, level)
        else:
            raw = np.asarray(uncorrected.get("params", []), dtype=np.float64).reshape(-1)
            raw_names = [str(name) for name in uncorrected.get("names", names)]
            raw_se = np.asarray(uncorrected.get("std_errors", []), dtype=np.float64).reshape(-1)
            raw_low, raw_high = _block_ci(raw, raw_se, level)
        count = min(len(names), corrected.size, raw.size)
        names = names[:count]
        corrected = corrected[:count]
        low, high = low[:count], high[:count]
        raw = raw[:count]
        raw_low, raw_high = raw_low[:count], raw_high[:count]
        rows = _paired_rows(
            names, corrected, low, high, raw_names, raw, raw_low, raw_high, exclude,
        )
        self._rows = rows
        self._level = float(level)
        self._nobs = int(getattr(result, "nobs", 0) or 0)
        self._method = str(getattr(result, "method", ""))

    def to_frame(self):
        import pandas as pd

        columns = [
            "term", "estimate_corrected", "low_corrected", "high_corrected",
            "estimate_uncorrected", "low_uncorrected", "high_uncorrected",
        ]
        rows = [
            {
                "term": row["term"],
                "estimate_corrected": row["estimate"],
                "low_corrected": row["low"],
                "high_corrected": row["high"],
                "estimate_uncorrected": row["estimate_other"],
                "low_uncorrected": row["low_other"],
                "high_uncorrected": row["high_other"],
            }
            for row in self._rows
        ]
        return pd.DataFrame(rows, columns=columns)

    def _figsize(self):
        return (6.9, max(2.8, 0.48 * max(len(self._rows), 1) + 1.75))

    def _draw(self, fig):
        parts = []
        if self._nobs:
            parts.append(theme.tr("n = {n}", "n={n}", n=self._nobs))
        parts.append(theme.tr("{p:.0f}% intervals", "{p:.0f}%置信区间", p=self._level * 100))
        _draw_paired(
            fig, self._rows,
            label_a=theme.tr("Uncorrected", "未校正"),
            label_b=theme.tr("Corrected", "校正后"),
            title=theme.tr(self.title, "衰减校正"),
            subtitle=" · ".join(parts),
            xlabel=theme.tr("Coefficient with interval", "系数与置信区间"),
        )


class ValidationDebiasingPlot(Panel):
    """Labeled-only and validation-debiased estimates for external scores."""

    title = "Validation debiasing"

    def __init__(self, result, *, level=0.95, exclude=("const", "intercept")):
        if not hasattr(result, "params"):
            raise ValueError("result must carry fitted parameters")
        detail = getattr(result, "detail", None)
        diag = dict(getattr(result, "diagnostics", {}) or {})
        rows = []
        lambdas = []
        if isinstance(detail, dict) and "estimate" in detail:
            terms = [str(name) for name in detail.get("term", [])]
            estimate = np.asarray(detail["estimate"], dtype=np.float64).reshape(-1)
            se = np.asarray(detail["se"], dtype=np.float64).reshape(-1)
            low = np.asarray(detail.get("ci_low", []), dtype=np.float64).reshape(-1)
            high = np.asarray(detail.get("ci_high", []), dtype=np.float64).reshape(-1)
            if low.size != estimate.size or high.size != estimate.size:
                low, high = _block_ci(estimate, se, level)
            classical = np.asarray(detail.get("classical_estimate", []), dtype=np.float64).reshape(-1)
            classical_se = np.asarray(detail.get("classical_se", []), dtype=np.float64).reshape(-1)
            c_low, c_high = _block_ci(classical, classical_se, level)
            lambdas = np.asarray(detail.get("lambda", []), dtype=np.float64).reshape(-1)
            count = min(len(terms), estimate.size, classical.size)
            for i in range(count):
                if terms[i].lower() in {str(item).lower() for item in exclude}:
                    continue
                rows.append({
                    "term": terms[i], "estimate": float(estimate[i]),
                    "low": float(low[i]), "high": float(high[i]),
                    "estimate_other": float(classical[i]),
                    "low_other": float(c_low[i]), "high_other": float(c_high[i]),
                    "lambda": float(lambdas[i]) if i < lambdas.size else float("nan"),
                })
        else:
            names = _names_of(result, int(np.asarray(result.params).size))
            estimate = np.asarray(result.params, dtype=np.float64).reshape(-1)
            se = np.asarray(result.std_errors, dtype=np.float64).reshape(-1)
            low, high = _result_ci(result, level)
            if "classical_estimate" in diag and "classical_se" in diag:
                classical = np.asarray(diag["classical_estimate"], dtype=np.float64).reshape(-1)
                classical_se = np.asarray(diag["classical_se"], dtype=np.float64).reshape(-1)
            elif isinstance(detail, dict) and "classical_estimate" in detail:
                classical = np.asarray(detail["classical_estimate"], dtype=np.float64).reshape(-1)
                classical_se = np.asarray(detail["classical_se"], dtype=np.float64).reshape(-1)
            else:
                classical = estimate.copy()
                classical_se = se.copy()
            c_low, c_high = _block_ci(classical, classical_se, level)
            lambdas = np.asarray(diag.get("lambda", [np.nan]), dtype=np.float64).reshape(-1)
            count = min(len(names), estimate.size, classical.size)
            lam_scalar = float(lambdas[0]) if lambdas.size else float("nan")
            for i in range(count):
                if names[i].lower() in {str(item).lower() for item in exclude} and count > 1:
                    continue
                rows.append({
                    "term": names[i], "estimate": float(estimate[i]),
                    "low": float(low[i]), "high": float(high[i]),
                    "estimate_other": float(classical[i]),
                    "low_other": float(c_low[i]), "high_other": float(c_high[i]),
                    "lambda": lam_scalar,
                })
        if not rows:
            raise ValueError("no validation debiasing estimates to plot")
        self._rows = rows
        self._level = float(level)
        self._n_labeled = int(diag.get("n_labeled", 0) or 0)
        self._n_unlabeled = int(diag.get("n_unlabeled", 0) or 0)
        self._lambdas = lambdas

    def to_frame(self):
        import pandas as pd

        columns = [
            "term", "classical", "classical_low", "classical_high",
            "debiased", "debiased_low", "debiased_high", "lambda",
        ]
        rows = [
            {
                "term": row["term"],
                "classical": row["estimate_other"],
                "classical_low": row["low_other"],
                "classical_high": row["high_other"],
                "debiased": row["estimate"],
                "debiased_low": row["low"],
                "debiased_high": row["high"],
                "lambda": row["lambda"],
            }
            for row in self._rows
        ]
        return pd.DataFrame(rows, columns=columns)

    def _figsize(self):
        return (6.9, max(2.8, 0.48 * max(len(self._rows), 1) + 1.75))

    def _draw(self, fig):
        parts = []
        if self._n_labeled and self._n_unlabeled:
            parts.append(theme.tr(
                "labeled {a} · unlabeled {b}", "标注样本{a} · 未标注样本{b}",
                a=self._n_labeled, b=self._n_unlabeled,
            ))
        finite_lam = self._lambdas[np.isfinite(self._lambdas)] if self._lambdas.size else np.array([])
        if finite_lam.size:
            if finite_lam.size == 1:
                parts.append(theme.tr("lambda {v:.3f}", "lambda为{v:.3f}", v=float(finite_lam[0])))
            else:
                parts.append(theme.tr(
                    "lambda {lo:.2f} to {hi:.2f}", "lambda范围{lo:.2f}至{hi:.2f}",
                    lo=float(np.min(finite_lam)), hi=float(np.max(finite_lam)),
                ))
        parts.append(theme.tr("{p:.0f}% intervals", "{p:.0f}%置信区间", p=self._level * 100))
        _draw_paired(
            fig, self._rows,
            label_a=theme.tr("Labeled only", "仅标注样本"),
            label_b=theme.tr("Validation debiased", "验证集纠偏"),
            title=theme.tr(self.title, "验证集纠偏"),
            subtitle=" · ".join(parts),
            xlabel=theme.tr("Estimate with interval", "估计值与置信区间"),
        )


class MeasurementErrorSensitivityPlot(Panel):
    """Corrected effects and intervals across candidate reliability values."""

    title = "Measurement-error sensitivity"

    def __init__(self, result, *, exclude=("const", "intercept"), max_terms=8, level=0.95):
        grid = np.asarray(result.grid, dtype=np.float64).reshape(-1)
        params = np.asarray(result.params, dtype=np.float64)
        if params.ndim == 1:
            params = params.reshape(-1, 1)
        names = [str(name) for name in getattr(result, "names", [])]
        if len(names) != params.shape[1]:
            names = ["param%d" % (j + 1) for j in range(params.shape[1])]
        if hasattr(result, "lower") and hasattr(result, "upper"):
            lower = np.asarray(result.lower, dtype=np.float64)
            upper = np.asarray(result.upper, dtype=np.float64)
        else:
            se = np.asarray(result.std_errors, dtype=np.float64)
            z = _normal_z(level)
            lower = params - z * se
            upper = params + z * se
        keep = [
            j for j, name in enumerate(names)
            if name.lower() not in {str(item).lower() for item in exclude}
        ]
        if not keep:
            keep = list(range(len(names)))
        keep = keep[: int(max_terms)]
        rows = []
        for j in keep:
            curve = []
            for i, value in enumerate(grid):
                curve.append({
                    "grid": float(value),
                    "term": names[j],
                    "estimate": float(params[i, j]),
                    "low": float(lower[i, j]),
                    "high": float(upper[i, j]),
                })
            rows.extend(curve)
        self._rows = rows
        self._terms = [names[j] for j in keep]
        self._alpha = float(getattr(result, "alpha", 1.0 - level))

    def to_frame(self):
        import pandas as pd

        columns = ["grid", "term", "estimate", "low", "high"]
        return pd.DataFrame(self._rows, columns=columns)

    def _figsize(self):
        return (6.8, 4.4)

    def _draw(self, fig):
        t = theme.tokens()
        ax = fig.subplots()
        theme.style_axes(ax, grid="both", spines=("top", "right"))
        colors = theme.topic_colors(max(len(self._terms), 1))
        for term, color in zip(self._terms, colors):
            subset = [row for row in self._rows if row["term"] == term]
            xs = np.asarray([row["grid"] for row in subset], dtype=np.float64)
            ys = np.asarray([row["estimate"] for row in subset], dtype=np.float64)
            lo = np.asarray([row["low"] for row in subset], dtype=np.float64)
            hi = np.asarray([row["high"] for row in subset], dtype=np.float64)
            ax.plot(xs, ys, color=color, lw=1.9, marker="o", ms=4.0, label=term, zorder=3)
            ax.fill_between(xs, lo, hi, color=color, alpha=0.12, lw=0, zorder=1)
        ax.axhline(0.0, color=t["zero"], lw=1.0, zorder=1)
        if len(self._terms) > 1:
            theme.auto_legend(ax, frameon=False, ncol=min(3, len(self._terms)))
        ax.set_xlabel(theme.tr("Assumed reliability", "假设信度"))
        ax.set_ylabel(theme.tr("Corrected estimate", "校正后估计"))
        subtitle = theme.tr(
            "{k} terms · {a:.0f}% intervals", "{k}个参数 · {a:.0f}%置信区间",
            k=len(self._terms), a=(1.0 - self._alpha) * 100,
        )
        theme.left_title(ax, theme.tr(self.title, "测量误差敏感性"), subtitle)


class RubinDiagnosticsPlot(Panel):
    """Variance decomposition and missing-information shares under Rubin pooling."""

    title = "Rubin pooling diagnostics"

    def __init__(self, result):
        if not hasattr(result, "within_var") or not hasattr(result, "between_var"):
            raise ValueError("result must carry Rubin variance components")
        names = [str(name) for name in getattr(result, "names", [])]
        within = np.asarray(result.within_var, dtype=np.float64).reshape(-1)
        between = np.asarray(result.between_var, dtype=np.float64).reshape(-1)
        total = np.asarray(getattr(result, "total_var", within + between), dtype=np.float64).reshape(-1)
        count = min(within.size, between.size)
        if len(names) != count:
            names = ["b%d" % (j + 1) for j in range(count)]
        rel = np.asarray(getattr(result, "relative_increase", np.full(count, np.nan)),
                         dtype=np.float64).reshape(-1)
        fmi = np.asarray(getattr(result, "fraction_missing", np.full(count, np.nan)),
                         dtype=np.float64).reshape(-1)
        df = np.asarray(getattr(result, "df", np.full(count, np.nan)), dtype=np.float64).reshape(-1)
        rows = []
        for i in range(count):
            rows.append({
                "term": names[i],
                "within_var": float(within[i]),
                "between_var": float(between[i]),
                "total_var": float(total[i]) if i < total.size else float(within[i] + between[i]),
                "relative_increase": float(rel[i]) if i < rel.size else float("nan"),
                "fraction_missing": float(fmi[i]) if i < fmi.size else float("nan"),
                "df": float(df[i]) if i < df.size else float("nan"),
            })
        self._rows = rows
        self._m = int(getattr(result, "diagnostics", {}).get("imputations", 0) or 0)

    def to_frame(self):
        import pandas as pd

        columns = [
            "term", "within_var", "between_var", "total_var",
            "relative_increase", "fraction_missing", "df",
        ]
        return pd.DataFrame(self._rows, columns=columns)

    def _figsize(self):
        return (7.4, 4.1)

    def _draw(self, fig):
        t = theme.tokens()
        axes = fig.subplots(1, 2, gridspec_kw={"width_ratios": [1.35, 1.0], "wspace": 0.28})
        left, right = axes
        theme.style_axes(left, grid="x", spines=("top", "right", "left"))
        theme.style_axes(right, grid="x", spines=("top", "right", "left"))
        rows = self._rows
        y = np.arange(len(rows))
        within = np.asarray([row["within_var"] for row in rows], dtype=np.float64)
        between = np.asarray([row["between_var"] for row in rows], dtype=np.float64)
        total = np.maximum(np.asarray([row["total_var"] for row in rows], dtype=np.float64), 1e-300)
        within_share = within / total
        between_share = np.clip(1.0 - within_share, 0.0, 1.0)
        left.barh(y, within_share, color=t["primary"], height=0.56, label=theme.tr("Within", "组内"),
                  zorder=2)
        left.barh(y, between_share, left=within_share, color=t["accent"], height=0.56,
                  label=theme.tr("Between", "组间"), zorder=2)
        left.set_xlim(0.0, 1.0)
        left.set_yticks(y)
        left.set_yticklabels([row["term"] for row in rows], fontsize=9.7, color=t["ink_soft"])
        left.tick_params(axis="y", length=0, pad=6)
        left.set_xlabel(theme.tr("Share of total variance", "占总方差比例"))
        left.set_title(theme.tr("Variance components", "方差分解"), loc="center",
                       fontsize=10.6, color=t["ink_soft"], pad=8)
        theme.auto_legend(left, frameon=False, ncol=2, loc="lower right")

        fmi = np.asarray([row["fraction_missing"] for row in rows], dtype=np.float64)
        rel = np.asarray([row["relative_increase"] for row in rows], dtype=np.float64)
        ax2 = right
        ax2.barh(y - 0.14, fmi, color=t["muted"], height=0.32,
                 label=theme.tr("Fraction missing", "缺失信息比例"), zorder=2)
        ax2.barh(y + 0.14, rel, color=t["primary"], height=0.32,
                 label=theme.tr("Relative increase", "方差相对增加"), zorder=2)
        ax2.set_yticks(y)
        ax2.set_yticklabels([])
        ax2.set_ylim(-0.6, len(rows) - 0.4)
        ax2.set_xlabel(theme.tr("Share", "比例"))
        ax2.set_title(theme.tr("Missing information", "缺失信息"), loc="center",
                      fontsize=10.6, color=t["ink_soft"], pad=8)
        theme.auto_legend(ax2, frameon=False, ncol=1, loc="lower right")
        subtitle = theme.tr(
            "{k} parameters · {m} imputations", "{k}个参数 · {m}次插补",
            k=len(rows), m=self._m,
        )
        theme.figure_title(fig, theme.tr(self.title, "Rubin合并诊断"), subtitle, fontsize=12.5)


def reliability_plot(result, **kwargs):
    return ReliabilityPlot(result, **kwargs)


def attenuation_plot(result, **kwargs):
    return AttenuationPlot(result, **kwargs)


def validation_debiasing_plot(result, **kwargs):
    return ValidationDebiasingPlot(result, **kwargs)


def measurement_error_sensitivity_plot(result, **kwargs):
    return MeasurementErrorSensitivityPlot(result, **kwargs)


def rubin_diagnostics_plot(result, **kwargs):
    return RubinDiagnosticsPlot(result, **kwargs)