"""Panels for randomization inference, diagnostics, IV and sensitivity results."""

from __future__ import annotations

import math

import numpy as np

from . import theme
from .base import Panel


def _normal_z(level):
    from ..empirical._distributions import normal_ppf

    return float(normal_ppf(0.5 + float(level) / 2.0))


class EstimatePlot(Panel):
    """Single estimate with interval for experiment and negative-control results."""

    title = "Estimate"

    def __init__(self, result, *, label=None, level=0.95):
        if hasattr(result, "estimate"):
            estimate = float(result.estimate)
        else:
            params = np.asarray(getattr(result, "params", []), dtype=np.float64).reshape(-1)
            if params.size == 0:
                raise ValueError("result carries no estimate")
            estimate = float(params[0])
        se = getattr(result, "std_error", None)
        if se is None:
            se = getattr(result, "std_errors", None)
        if se is None:
            se = getattr(result, "se", None)
        if se is not None and np.asarray(se).size:
            se = float(np.asarray(se).reshape(-1)[0])
        else:
            se = float("nan")
        low = getattr(result, "ci_lower", None)
        high = getattr(result, "ci_upper", None)
        ci = getattr(result, "ci", None)
        if low is None and isinstance(ci, (list, tuple, np.ndarray)) and len(ci) == 2:
            low, high = float(ci[0]), float(ci[1])
        if low is None or high is None:
            if np.isfinite(se):
                z = _normal_z(level)
                low, high = estimate - z * se, estimate + z * se
            else:
                low, high = estimate, estimate
        pvalue = getattr(result, "pvalue", None)
        if pvalue is None:
            pvalue = getattr(result, "p_value", None)
        nobs = getattr(result, "nobs", None)
        if nobs is None and hasattr(result, "n_treated"):
            nobs = int(getattr(result, "n_treated", 0)) + int(getattr(result, "n_control", 0))
        self._row = {
            "label": str(label if label is not None else getattr(result, "method", type(result).__name__)),
            "estimate": estimate, "se": se, "low": float(low), "high": float(high),
            "pvalue": float(pvalue) if pvalue is not None else float("nan"),
            "nobs": int(nobs or 0),
        }
        self._level = float(level)
        if hasattr(result, "n_treated") and hasattr(result, "n_control"):
            self._counts = (int(result.n_treated), int(result.n_control))
        else:
            self._counts = None

    def to_frame(self):
        import pandas as pd

        columns = ["label", "estimate", "se", "low", "high", "pvalue", "nobs"]
        return pd.DataFrame([self._row], columns=columns)

    def _figsize(self):
        return (6.6, 2.6)

    def _draw(self, fig):
        t = theme.tokens()
        ax = fig.subplots()
        theme.style_axes(ax, grid="x", spines=("top", "right", "left"))
        row = self._row
        ax.axvline(0.0, color=t["zero"], lw=1.0, zorder=1)
        span = max(abs(row["estimate"]), abs(row["low"]), abs(row["high"]), 1e-12)
        ax.errorbar(
            row["estimate"], 0.0,
            xerr=[[row["estimate"] - row["low"]], [row["high"] - row["estimate"]]],
            fmt="o", color=t["primary"], ecolor=t["primary"], ms=6.2, lw=1.9,
            capsize=2.5, zorder=3,
        )
        ax.set_xlim(-span * 1.32, span * 1.32)
        ax.set_ylim(-0.65, 0.65)
        ax.set_yticks([0.0])
        ax.set_yticklabels([row["label"]], fontsize=9.6, color=t["ink_soft"])
        ax.tick_params(axis="y", length=0, pad=6)
        ax.set_xlabel(theme.tr("Estimate with {p:.0f}% interval",
                               "估计值与{p:.0f}%置信区间", p=self._level * 100))
        parts = [f"{row['estimate']:+.3f}"]
        if np.isfinite(row["se"]):
            parts.append(theme.tr("SE {s:.3f}", "标准误{s:.3f}", s=row["se"]))
        if np.isfinite(row["pvalue"]):
            parts.append(theme.tr("p = {p:.3f}", "p = {p:.3f}", p=row["pvalue"]))
        if self._counts:
            parts.append(theme.tr("treated {a} · control {b}", "处理组{a} · 对照组{b}",
                                  a=self._counts[0], b=self._counts[1]))
        elif row["nobs"]:
            parts.append(theme.tr("n = {n}", "n={n}", n=row["nobs"]))
        theme.left_title(ax, theme.tr(self.title, "效应估计"), " · ".join(parts))


class RandomizationInferencePlot(Panel):
    """Permutation or placebo distribution against the observed statistic."""

    title = "Randomization inference"

    def __init__(self, result, *, bins=None):
        draws = None
        for attr in ("permutation_distribution", "placebo", "null_distribution"):
            value = getattr(result, attr, None)
            if value is not None:
                draws = np.asarray(value, dtype=np.float64).reshape(-1)
                break
        if draws is None or draws.size == 0:
            raise ValueError("result carries no randomization or placebo distribution")
        draws = draws[np.isfinite(draws)]
        if draws.size == 0:
            raise ValueError("randomization distribution contains no finite draws")
        self._draws = draws
        self._observed = float(getattr(result, "observed", np.nan))
        pvalue = getattr(result, "pvalue_two_sided", None)
        if pvalue is None:
            pvalue = getattr(result, "pvalue", None)
        self._pvalue = float(pvalue) if pvalue is not None else float("nan")
        self._scheme = str(getattr(result, "scheme", "") or getattr(result, "design", ""))
        self._n_rep = int(getattr(result, "n_rep", draws.size) or draws.size)
        self._exact = bool(getattr(result, "exact", False))
        self._bins = int(bins) if bins is not None else min(
            32, max(8, int(np.sqrt(draws.size)) + 4),
        )
        self._is_placebo = hasattr(result, "placebo")

    def to_frame(self):
        import pandas as pd

        rows = [{"kind": "observed", "value": self._observed}]
        rows.extend({"kind": "null_draw", "value": float(value)} for value in self._draws)
        return pd.DataFrame(rows, columns=["kind", "value"])

    def _figsize(self):
        return (6.8, 4.2)

    def _draw(self, fig):
        t = theme.tokens()
        ax = fig.subplots()
        theme.style_axes(ax, grid="y", spines=("top", "right"))
        ax.hist(self._draws, bins=self._bins, color=t["primary"], alpha=0.78,
                edgecolor=t["surface"], linewidth=0.8, zorder=2)
        if np.isfinite(self._observed):
            ax.axvline(self._observed, color=t["accent"], lw=1.9, zorder=4)
        if self._draws.min() < 0.0 < self._draws.max():
            ax.axvline(0.0, color=t["zero"], lw=1.0, zorder=1)
        ax.set_xlabel(
            theme.tr("Placebo estimate", "安慰剂估计")
            if self._is_placebo else theme.tr("Permutation estimate", "置换估计")
        )
        ax.set_ylabel(theme.tr("Frequency", "频数"))
        parts = []
        if self._scheme:
            parts.append(self._scheme)
        parts.append(theme.tr("replications {n}", "重复次数{n}", n=self._n_rep))
        if self._exact:
            parts.append(theme.tr("exact", "精确分布"))
        if np.isfinite(self._pvalue):
            parts.append(theme.tr("two-sided p = {p:.3f}", "双侧p={p:.3f}", p=self._pvalue))
        title = theme.tr("Placebo test", "安慰剂检验") if self._is_placebo else theme.tr(
            "Randomization test", "随机化检验",
        )
        theme.left_title(ax, title, " · ".join(parts))


class RandomizationBalancePlot(Panel):
    """Normalized covariate differences across randomized arms."""

    title = "Randomization balance"

    def __init__(self, result, *, threshold=0.1):
        diffs = dict(getattr(result, "normalized_diffs", {}) or {})
        table = {str(row.get("variable")): row for row in getattr(result, "table", []) or []}
        if not diffs:
            raise ValueError("result carries no normalized differences")
        rows = []
        for variable, value in diffs.items():
            row = table.get(str(variable), {})
            rows.append({
                "variable": str(variable),
                "norm_diff": float(value),
                "p_value": float(row.get("p_value", np.nan)),
                "mean_treat": float(row.get("mean_treat", np.nan)),
                "mean_control": float(row.get("mean_control", np.nan)),
                "diff": float(row.get("diff", np.nan)),
            })
        rows.sort(key=lambda row: abs(row["norm_diff"]), reverse=True)
        self._rows = rows
        self._threshold = float(threshold)
        self._omnibus_f = float(getattr(result, "omnibus_f", np.nan))
        self._omnibus_p = float(getattr(result, "omnibus_p", np.nan))
        self._n_treat = int(getattr(result, "n_treat", 0) or 0)
        self._n_control = int(getattr(result, "n_control", 0) or 0)

    def to_frame(self):
        import pandas as pd

        columns = ["variable", "norm_diff", "p_value", "mean_treat", "mean_control", "diff"]
        return pd.DataFrame(self._rows, columns=columns)

    def _figsize(self):
        return (6.7, max(2.8, 0.42 * len(self._rows) + 1.65))

    def _draw(self, fig):
        t = theme.tokens()
        ax = fig.subplots()
        theme.style_axes(ax, grid="x", spines=("top", "right", "left"))
        rows = self._rows
        y = np.arange(len(rows))
        values = np.asarray([row["norm_diff"] for row in rows], dtype=np.float64)
        colors = [
            t["accent"] if abs(value) > self._threshold else t["primary"] for value in values
        ]
        ax.barh(y, values, color=colors, height=0.56, zorder=2)
        ax.axvline(0.0, color=t["zero"], lw=1.0, zorder=1)
        for sign in (-1.0, 1.0):
            ax.axvline(sign * self._threshold, color=t["muted"], lw=1.0,
                       ls=(0, (3, 2)), zorder=1)
        span = max(float(np.max(np.abs(values))) * 1.28, self._threshold * 2.2)
        if float(np.max(np.abs(values))) <= self._threshold:
            span = self._threshold * 2.6
        for i, row in enumerate(rows):
            offset = span * 0.025 * (1.0 if row["norm_diff"] >= 0 else -1.0)
            ax.text(row["norm_diff"] + offset, i, f"{row['norm_diff']:+.3f}",
                    va="center", ha="left" if row["norm_diff"] >= 0 else "right",
                    fontsize=9.0, color=t["muted"], zorder=4)
        ax.set_xlim(-span, span)
        ax.set_ylim(-0.65, len(rows) - 0.35)
        ax.set_yticks(y)
        ax.set_yticklabels([row["variable"] for row in rows], fontsize=9.6, color=t["ink_soft"])
        ax.tick_params(axis="y", length=0, pad=6)
        ax.set_xlabel(theme.tr("Normalized mean difference", "标准化均值差异"))
        parts = []
        if self._n_treat or self._n_control:
            parts.append(theme.tr("treated {a} · control {b}", "处理组{a} · 对照组{b}",
                                  a=self._n_treat, b=self._n_control))
        if np.isfinite(self._omnibus_f):
            parts.append(theme.tr("omnibus F {f:.3f}", "联合F={f:.3f}", f=self._omnibus_f))
        if np.isfinite(self._omnibus_p):
            parts.append(theme.tr("p = {p:.3f}", "p={p:.3f}", p=self._omnibus_p))
        theme.left_title(ax, theme.tr(self.title, "随机化平衡"), " · ".join(parts))


class IVDiagnosticsPlot(Panel):
    """First-stage strength and weak-instrument-robust intervals."""

    title = "Instrumental variable diagnostics"

    def __init__(self, result, *, level=0.95):
        self._level = float(level)
        frame_rows = []
        interval_rows = []
        f_rows = []
        if hasattr(result, "estimate") and hasattr(result, "std_error"):
            estimate = float(result.estimate)
            low = float(getattr(result, "ci_lower", np.nan))
            high = float(getattr(result, "ci_upper", np.nan))
            if not np.isfinite(low) or not np.isfinite(high):
                se = float(result.std_error)
                z = _normal_z(level)
                low, high = estimate - z * se, estimate + z * se
            interval_rows.append({
                "label": theme.tr("IV estimate", "IV估计"), "value": estimate,
                "low": low, "high": high,
            })
            frame_rows.append({
                "panel": "interval", "label": "IV estimate", "value": estimate,
                "low": low, "high": high, "threshold": float("nan"), "pvalue": float("nan"),
            })
            for attr, title in (("ar_ci", "AR set"), ("ar_robust_ci", "Robust AR set")):
                conf = getattr(result, attr, None)
                if conf is None:
                    continue
                bounded = bool(getattr(conf, "bounded", True))
                intervals = list(getattr(conf, "intervals", []) or [])
                if not intervals:
                    frame_rows.append({
                        "panel": "interval", "label": title + " empty", "value": float("nan"),
                        "low": float("nan"), "high": float("nan"),
                        "threshold": float("nan"), "pvalue": float("nan"),
                    })
                    continue
                for index, pair in enumerate(intervals):
                    low, high = float(pair[0]), float(pair[1])
                    label = title if len(intervals) == 1 else "%s %d" % (title, index + 1)
                    frame_rows.append({
                        "panel": "interval", "label": label, "value": float("nan"),
                        "low": low, "high": high, "threshold": float("nan"),
                        "pvalue": float("nan"),
                    })
                    interval_rows.append({
                        "label": label, "value": float("nan"), "low": low, "high": high,
                    })
                if not bounded:
                    frame_rows.append({
                        "panel": "interval", "label": title + " unbounded",
                        "value": float("nan"), "low": float("nan"), "high": float("nan"),
                        "threshold": float("nan"), "pvalue": float("nan"),
                    })
        first = getattr(result, "first_stage", None)
        robust = getattr(result, "first_stage_robust", None)
        effective = getattr(result, "effective_f", None)
        for obj, label in (
            (first, "First-stage F"),
            (robust, "Robust first-stage F"),
            (effective, "Effective F"),
        ):
            if obj is None:
                continue
            value = getattr(obj, "f_stat", None)
            if value is None:
                value = getattr(obj, "f_eff", None)
            if value is None:
                continue
            threshold = float(getattr(obj, "threshold", 10.0))
            pvalue = float(getattr(obj, "pvalue", np.nan))
            weak = bool(getattr(obj, "weak", False))
            f_rows.append({
                "label": label, "value": float(value), "threshold": threshold,
                "pvalue": pvalue, "weak": weak,
            })
            frame_rows.append({
                "panel": "first_stage", "label": label, "value": float(value),
                "low": float("nan"), "high": float("nan"),
                "threshold": threshold, "pvalue": pvalue,
            })
        if not f_rows and hasattr(result, "f_stat"):
            f_rows.append({
                "label": "First-stage F", "value": float(result.f_stat),
                "threshold": float(getattr(result, "threshold", 10.0)),
                "pvalue": float(getattr(result, "pvalue", np.nan)),
                "weak": bool(getattr(result, "weak", False)),
            })
            frame_rows.append({
                "panel": "first_stage", "label": "First-stage F",
                "value": float(result.f_stat), "low": float("nan"), "high": float("nan"),
                "threshold": float(getattr(result, "threshold", 10.0)),
                "pvalue": float(getattr(result, "pvalue", np.nan)),
            })
        if not frame_rows:
            raise ValueError("result carries no IV diagnostics to plot")
        self._frame_rows = frame_rows
        self._interval_rows = interval_rows
        self._f_rows = f_rows
        self._nobs = int(getattr(first, "nobs", 0) or getattr(result, "nobs", 0) or 0)

    def to_frame(self):
        import pandas as pd

        columns = ["panel", "label", "value", "low", "high", "threshold", "pvalue"]
        return pd.DataFrame(self._frame_rows, columns=columns)

    def _figsize(self):
        if self._interval_rows and self._f_rows:
            return (7.4, max(3.2, 0.48 * max(len(self._interval_rows), len(self._f_rows)) + 1.7))
        return (6.8, max(2.7, 0.48 * max(len(self._interval_rows), len(self._f_rows)) + 1.65))

    def _draw(self, fig):
        t = theme.tokens()
        if self._interval_rows and self._f_rows:
            axes = fig.subplots(1, 2, gridspec_kw={"width_ratios": [1.35, 1.0], "wspace": 0.42})
        elif self._interval_rows:
            axes = [fig.subplots()]
        else:
            axes = [fig.subplots()]
        if self._interval_rows:
            ax = axes[0]
            theme.style_axes(ax, grid="x", spines=("top", "right", "left"))
            rows = self._interval_rows
            y = np.arange(len(rows))
            ax.axvline(0.0, color=t["zero"], lw=1.0, zorder=1)
            finite = [
                abs(value) for row in rows
                for value in (row["value"], row["low"], row["high"]) if np.isfinite(value)
            ]
            span = max(finite) if finite else 1.0
            span = max(span, 1e-12)
            for i, row in enumerate(rows):
                color = t["primary"] if np.isfinite(row["value"]) else t["muted"]
                if np.isfinite(row["low"]) and np.isfinite(row["high"]):
                    ax.plot([row["low"], row["high"]], [i, i], color=color, lw=2.4,
                            solid_capstyle="butt", alpha=0.8, zorder=2)
                if np.isfinite(row["value"]):
                    ax.plot(row["value"], i, "o", color=color, ms=5.6,
                            mec=t["surface"], mew=0.9, zorder=3)
            ax.set_xlim(-span * 1.3, span * 1.3)
            ax.set_ylim(-0.65, len(rows) - 0.35)
            ax.set_yticks(y)
            ax.set_yticklabels([row["label"] for row in rows], fontsize=9.3, color=t["ink_soft"])
            ax.tick_params(axis="y", length=0, pad=6)
            ax.set_xlabel(theme.tr("Coefficient with interval", "系数与区间"))
            ax.set_title(theme.tr("Estimate and robust sets", "估计与稳健置信集"),
                         loc="center", fontsize=10.5, color=t["ink_soft"], pad=8)
        f_ax_index = 1 if (self._interval_rows and self._f_rows) else 0
        if self._f_rows:
            ax = axes[f_ax_index]
            theme.style_axes(ax, grid="x", spines=("top", "right", "left"))
            rows = self._f_rows
            y = np.arange(len(rows))
            values = np.asarray([row["value"] for row in rows], dtype=np.float64)
            colors = [t["accent"] if row["weak"] else t["primary"] for row in rows]
            ax.barh(y, values, color=colors, height=0.54, zorder=2)
            for i, row in enumerate(rows):
                ax.axvline(row["threshold"], color=t["muted"], lw=0.9,
                           ls=(0, (3, 2)), zorder=1)
                ax.text(max(row["value"], 0.0) + max(float(np.max(values)) * 0.02, 0.1),
                        i, f"{row['value']:.1f}", va="center", ha="left",
                        fontsize=9.0, color=t["muted"], zorder=4)
            upper = max(float(np.max(values)) * 1.25, 1.0)
            ax.set_xlim(0.0, upper)
            ax.set_ylim(-0.65, len(rows) - 0.35)
            ax.set_yticks(y)
            ax.set_yticklabels([row["label"] for row in rows], fontsize=9.3, color=t["ink_soft"])
            ax.tick_params(axis="y", length=0, pad=6)
            ax.set_xlabel(theme.tr("F statistic", "F统计量"))
            ax.set_title(theme.tr("Instrument strength", "工具变量强度"),
                         loc="center", fontsize=10.5, color=t["ink_soft"], pad=8)
        parts = []
        if self._nobs:
            parts.append(theme.tr("n = {n}", "n={n}", n=self._nobs))
        parts.append(theme.tr("{p:.0f}% level", "{p:.0f}%置信水平", p=self._level * 100))
        theme.figure_title(
            fig, theme.tr(self.title, "工具变量诊断"), " · ".join(parts), fontsize=12.5,
        )


class SensitivityPlot(Panel):
    """Benchmark-adjusted estimates and DML sensitivity bounds."""

    title = "Sensitivity analysis"

    def __init__(self, result, *, level=0.95):
        rows = []
        parts = []
        if hasattr(result, "stats") and hasattr(result, "bounds"):
            stats = result.stats
            alpha = float(getattr(stats, "alpha", 1.0 - level))
            dof = int(getattr(stats, "dof", 0) or 0)
            if dof > 0:
                from ..empirical._distributions import t_ppf

                critical = abs(float(t_ppf(alpha / 2.0, dof)))
            else:
                critical = _normal_z(1.0 - alpha)
            estimate = float(stats.estimate)
            se = float(stats.se)
            rows.append({
                "label": "baseline", "estimate": estimate,
                "low": estimate - critical * se, "high": estimate + critical * se,
                "kind": "baseline",
            })
            for index, bound in enumerate(list(result.bounds) or []):
                label = str(bound.get("bound_label", "bound %d" % (index + 1)))
                rows.append({
                    "label": label,
                    "estimate": float(bound.get("adjusted_estimate", np.nan)),
                    "low": float(bound.get("adjusted_lower_CI", np.nan)),
                    "high": float(bound.get("adjusted_upper_CI", np.nan)),
                    "kind": "bound",
                })
            for key, fmt in (
                ("rv_q", theme.tr("RV q = {v:.3f}", "稳健性值q={v:.3f}")),
                ("rv_qa", theme.tr("RV q alpha = {v:.3f}", "显著性稳健性值={v:.3f}")),
            ):
                value = getattr(stats, key, None)
                if value is not None and np.isfinite(float(value)):
                    parts.append(fmt.format(v=float(value)))
        elif hasattr(result, "theta") and hasattr(result, "theta_lower"):
            theta = float(result.theta)
            se = float(result.se)
            z = _normal_z(level if level else 0.95)
            rows.append({
                "label": "DML estimate", "estimate": theta,
                "low": theta - z * se, "high": theta + z * se, "kind": "baseline",
            })
            bound_low = min(float(result.theta_lower), float(result.theta_upper))
            bound_high = max(float(result.theta_lower), float(result.theta_upper))
            rows.append({
                "label": "confounding bound", "estimate": theta,
                "low": bound_low, "high": bound_high, "kind": "bound",
            })
            ci_low = min(float(result.ci_lower), float(result.ci_upper))
            ci_high = max(float(result.ci_lower), float(result.ci_upper))
            rows.append({
                "label": "bias-aware CI", "estimate": theta,
                "low": ci_low, "high": ci_high, "kind": "bound",
            })
            parts.append(theme.tr("cf_y {a:.2f} · cf_d {b:.2f}",
                                  "cf_y={a:.2f} · cf_d={b:.2f}",
                                  a=float(getattr(result, "cf_y", np.nan)),
                                  b=float(getattr(result, "cf_d", np.nan))))
            parts.append(theme.tr("RV {a:.3f} · RV alpha {b:.3f}",
                                  "稳健性值{a:.3f} · 显著性稳健性值{b:.3f}",
                                  a=float(getattr(result, "rv", np.nan)),
                                  b=float(getattr(result, "rva", np.nan))))
        else:
            raise ValueError("result must be a SensitivityResult or DMLSensitivityResult")
        self._rows = rows
        self._parts = [part for part in parts if part and "nan" not in part]

    def to_frame(self):
        import pandas as pd

        columns = ["label", "estimate", "low", "high", "kind"]
        return pd.DataFrame(self._rows, columns=columns)

    def _figsize(self):
        return (6.8, max(2.8, 0.46 * len(self._rows) + 1.65))

    def _draw(self, fig):
        t = theme.tokens()
        ax = fig.subplots()
        theme.style_axes(ax, grid="x", spines=("top", "right", "left"))
        rows = self._rows
        y = np.arange(len(rows))
        ax.axvline(0.0, color=t["zero"], lw=1.0, zorder=1)
        finite = [
            abs(value) for row in rows
            for value in (row["estimate"], row["low"], row["high"]) if np.isfinite(value)
        ]
        span = max(finite) if finite else 1.0
        span = max(span, 1e-12)
        bounds = [row for row in rows if row["kind"] == "bound"]
        if bounds:
            bound_low = min(row["low"] for row in bounds if np.isfinite(row["low"]))
            bound_high = max(row["high"] for row in bounds if np.isfinite(row["high"]))
            ax.axvspan(bound_low, bound_high, color=t["surface_alt"], zorder=0, lw=0)
        for i, row in enumerate(rows):
            color = t["primary"] if row["kind"] == "baseline" else t["muted"]
            if np.isfinite(row["low"]) and np.isfinite(row["high"]):
                ax.errorbar(
                    row["estimate"], i,
                    xerr=[[row["estimate"] - row["low"]], [row["high"] - row["estimate"]]],
                    fmt="o", color=color, ecolor=color, ms=5.4, lw=1.7,
                    capsize=2.0, zorder=3,
                )
            elif np.isfinite(row["estimate"]):
                ax.plot(row["estimate"], i, "o", color=color, ms=5.4, zorder=3)
            if np.isfinite(row["estimate"]):
                ax.text(row["estimate"], i, f" {row['estimate']:+.3f}", va="center",
                        ha="left" if row["estimate"] >= 0 else "right",
                        fontsize=8.9, color=t["muted"], zorder=4)
        ax.set_xlim(-span * 1.32, span * 1.32)
        ax.set_ylim(-0.65, len(rows) - 0.35)
        ax.set_yticks(y)
        ax.set_yticklabels([row["label"] for row in rows], fontsize=9.3, color=t["ink_soft"])
        ax.tick_params(axis="y", length=0, pad=6)
        ax.set_xlabel(theme.tr("Bias-adjusted estimate", "偏误调整后估计"))
        theme.left_title(ax, theme.tr(self.title, "敏感性分析"), " · ".join(self._parts))


class SensitivityContourPlot(Panel):
    """Contour map of adjusted estimates over partial-R2 confounding planes."""

    title = "Sensitivity contour"

    def __init__(self, result):
        if not hasattr(result, "adjusted_estimate"):
            raise ValueError("result must be a ContourGrid")
        x = np.asarray(result.r2dz_x, dtype=np.float64)
        y = np.asarray(result.r2yz_dx, dtype=np.float64)
        z = np.asarray(result.adjusted_estimate, dtype=np.float64)
        if z.ndim != 2:
            raise ValueError("adjusted_estimate must be a two-dimensional grid")
        if x.ndim == 1 and y.ndim == 1:
            x_grid, y_grid = np.meshgrid(x, y, indexing="ij")
        else:
            x_grid, y_grid = x, y
        if x_grid.shape != z.shape or y_grid.shape != z.shape:
            raise ValueError("contour coordinates and estimates have inconsistent shapes")
        rows = []
        for i in range(z.shape[0]):
            for j in range(z.shape[1]):
                rows.append({
                    "r2dz_x": float(x_grid[i, j]),
                    "r2yz_dx": float(y_grid[i, j]),
                    "adjusted_estimate": float(z[i, j]),
                })
        self._rows = rows
        self._x = x_grid
        self._y = y_grid
        self._z = z
        self._t_critical = float(getattr(result, "t_critical", np.nan))

    def to_frame(self):
        import pandas as pd

        columns = ["r2dz_x", "r2yz_dx", "adjusted_estimate"]
        return pd.DataFrame(self._rows, columns=columns)

    def _figsize(self):
        return (6.9, 4.6)

    def _draw(self, fig):
        t = theme.tokens()
        ax = fig.subplots()
        finite = self._z[np.isfinite(self._z)]
        limit = float(np.max(np.abs(finite))) if finite.size else 1.0
        limit = max(limit, 1e-12)
        levels = np.linspace(-limit, limit, 25)
        contour = ax.contourf(
            self._x, self._y, np.clip(self._z, -limit, limit),
            levels=levels, cmap=theme.div_cmap(), zorder=1,
        )
        if float(np.min(self._z)) <= 0.0 <= float(np.max(self._z)):
            zero = ax.contour(self._x, self._y, self._z, levels=[0.0],
                              colors=[t["ink"]], linewidths=1.2, zorder=2)
            ax.clabel(zero, fmt="0", fontsize=8.4)
        cbar = fig.colorbar(contour, ax=ax, fraction=0.045, pad=0.03)
        theme.style_colorbar(cbar, theme.tr("Adjusted estimate", "调整后估计"))
        ax.set_xlabel(theme.tr("Partial R2 of confounder with treatment",
                               "混杂因素对处理的偏R²"))
        ax.set_ylabel(theme.tr("Partial R2 of confounder with outcome",
                               "混杂因素对结果的偏R²"))
        subtitle = theme.tr(
            "Zero contour marks sign reversal · {n} grid cells",
            "零等值线标记方向反转 · {n}个网格点", n=len(self._rows),
        )
        if np.isfinite(self._t_critical):
            subtitle += theme.tr(" · critical t {v:.2f}", " · 临界t值{v:.2f}",
                                 v=self._t_critical)
        theme.left_title(ax, theme.tr(self.title, "敏感性等高线"), subtitle)


class DesignDiagnosticsPlot(Panel):
    """DID pre-trend sensitivity, RD density checks and RD diagnostic forests."""

    title = "Design diagnostics"

    def __init__(self, result, *, level=0.95):
        self._kind = None
        self._summary_parts = []
        rows = []
        if hasattr(result, "relative_times") and hasattr(result, "coefficients"):
            self._kind = "did"
            times = list(result.relative_times)
            coefs = list(result.coefficients)
            for time_value, coef in zip(times, coefs):
                rows.append({
                    "kind": "event", "label": "",
                    "relative_time": float(time_value), "value": float(coef),
                    "low": float("nan"), "high": float("nan"),
                })
            rows.append({
                "kind": "summary", "label": "raw_post_average", "relative_time": float("nan"),
                "value": float(result.raw_post_average),
                "low": float("nan"), "high": float("nan"),
            })
            rows.append({
                "kind": "summary", "label": "adjusted_post_average", "relative_time": float("nan"),
                "value": float(result.adjusted_post_average),
                "low": float("nan"), "high": float("nan"),
            })
            pvalue = result.pretrend_pvalue
            parts = [theme.tr("pre-slope {v:+.3f}", "事前斜率{v:+.3f}",
                              v=float(result.pre_slope))]
            if pvalue is not None and np.isfinite(float(pvalue)):
                parts.append(theme.tr("pre-trend p = {p:.3f}", "事前趋势p={p:.3f}",
                                      p=float(pvalue)))
            parts.append(theme.tr("raw {r:+.3f} · adjusted {a:+.3f}",
                                  "原始{r:+.3f} · 调整后{a:+.3f}",
                                  r=float(result.raw_post_average),
                                  a=float(result.adjusted_post_average)))
            self._summary_parts = parts
        elif hasattr(result, "n_left") and hasattr(result, "n_right"):
            self._kind = "rd_density"
            rows = [
                {"kind": "count", "label": "left", "relative_time": float("nan"),
                 "value": float(result.n_left), "low": float("nan"), "high": float("nan")},
                {"kind": "count", "label": "right", "relative_time": float("nan"),
                 "value": float(result.n_right), "low": float("nan"), "high": float("nan")},
            ]
            self._summary_parts = [
                theme.tr("density ratio {v:.3f}", "密度比{v:.3f}", v=float(result.density_ratio)),
                theme.tr("z = {v:.3f}", "z={v:.3f}", v=float(result.z_statistic)),
                theme.tr("p = {v:.3f}", "p={v:.3f}", v=float(result.pvalue)),
            ]
        elif hasattr(result, "rows") and hasattr(result, "kind"):
            self._kind = "rd_rows"
            for index, item in enumerate(list(result.rows)):
                if isinstance(item, dict):
                    row = item
                else:
                    row = {
                        "estimate": getattr(item, "estimate", np.nan),
                        "std_error": getattr(item, "std_error", np.nan),
                        "pvalue": getattr(item, "pvalue", np.nan),
                        "ci_lower": getattr(item, "ci_lower", np.nan),
                        "ci_upper": getattr(item, "ci_upper", np.nan),
                        "label": getattr(item, "label", "row %d" % (index + 1)),
                    }
                estimate = float(row.get("estimate", np.nan))
                se = float(row.get("std_error", np.nan))
                low = float(row.get("ci_lower", row.get("ci_low", np.nan)))
                high = float(row.get("ci_upper", row.get("ci_high", np.nan)))
                if not np.isfinite(low) or not np.isfinite(high):
                    if np.isfinite(se):
                        z = _normal_z(level)
                        low, high = estimate - z * se, estimate + z * se
                    else:
                        low, high = estimate, estimate
                rows.append({
                    "kind": "diagnostic", "label": str(row.get("label", "row %d" % (index + 1))),
                    "relative_time": float("nan"), "value": estimate,
                    "low": low, "high": high,
                })
            self._summary_parts = [str(result.kind)]
        if not rows:
            raise ValueError("result is not a supported design diagnostics output")
        self._rows = rows

    def to_frame(self):
        import pandas as pd

        columns = ["kind", "label", "relative_time", "value", "low", "high"]
        return pd.DataFrame(self._rows, columns=columns)

    def _figsize(self):
        if self._kind == "did":
            return (7.0, 4.3)
        if self._kind == "rd_density":
            return (6.4, 4.0)
        return (6.8, max(2.8, 0.46 * len(self._rows) + 1.65))

    def _draw(self, fig):
        t = theme.tokens()
        ax = fig.subplots()
        if self._kind == "did":
            theme.style_axes(ax, grid="both", spines=("top", "right"))
            event_rows = [row for row in self._rows if row["kind"] == "event"]
            ax.axhline(0.0, color=t["zero"], lw=1.0, zorder=1)
            ax.axvline(-1.0, color=t["border"], lw=0.9, ls=(0, (3, 3)), zorder=1)
            xs = np.asarray([row["relative_time"] for row in event_rows], dtype=np.float64)
            ys = np.asarray([row["value"] for row in event_rows], dtype=np.float64)
            ax.plot(xs, ys, color=t["primary"], lw=1.8, marker="o", ms=5.0, zorder=3)
            pre = xs < 0.0
            if np.any(pre):
                ax.plot(xs[pre], ys[pre], "o", color=t["muted"], ms=5.0, zorder=4)
            raw = [row for row in self._rows if row["label"] == "raw_post_average"][0]["value"]
            adjusted = [row for row in self._rows if row["label"] == "adjusted_post_average"][0]["value"]
            ax.axhline(raw, color=t["muted"], lw=1.3, ls=(0, (4, 2)), zorder=2)
            ax.axhline(adjusted, color=t["accent"], lw=1.6, zorder=2)
            ax.set_xlabel(theme.tr("Time relative to treatment", "相对处理时间"))
            ax.set_ylabel(theme.tr("Event-study coefficient", "事件研究系数"))
            theme.left_title(ax, theme.tr("DID pre-trend sensitivity", "DID事前趋势敏感性"),
                             " · ".join(self._summary_parts))
        elif self._kind == "rd_density":
            theme.style_axes(ax, grid="y", spines=("top", "right"))
            rows = self._rows
            counts = np.asarray([row["value"] for row in rows], dtype=np.float64)
            colors = [t["muted"], t["primary"]]
            ax.bar([0, 1], counts, color=colors, width=0.56, zorder=2)
            for i, row in enumerate(rows):
                ax.text(i, row["value"], "%d" % int(row["value"]), ha="center",
                        va="bottom", fontsize=9.4, color=t["ink_soft"], zorder=3)
            ax.set_xticks([0, 1])
            ax.set_xticklabels([
                theme.tr("Left of cutoff", "断点左侧"),
                theme.tr("Right of cutoff", "断点右侧"),
            ])
            ax.set_ylabel(theme.tr("Observations", "观测数量"))
            theme.left_title(ax, theme.tr("RD density check", "断点密度检验"),
                             " · ".join(self._summary_parts))
        else:
            theme.style_axes(ax, grid="x", spines=("top", "right", "left"))
            rows = self._rows
            y = np.arange(len(rows))
            ax.axvline(0.0, color=t["zero"], lw=1.0, zorder=1)
            finite = [
                abs(value) for row in rows
                for value in (row["value"], row["low"], row["high"]) if np.isfinite(value)
            ]
            span = max(finite) if finite else 1.0
            span = max(span, 1e-12)
            for i, row in enumerate(rows):
                color = t["primary"] if row["kind"] == "balanced" else t["accent"]
                if np.isfinite(row["low"]) and np.isfinite(row["high"]):
                    ax.errorbar(
                        row["value"], i,
                        xerr=[[row["value"] - row["low"]], [row["high"] - row["value"]]],
                        fmt="o", color=color, ecolor=color, ms=5.4, lw=1.7,
                        capsize=2.0, zorder=3,
                    )
                else:
                    ax.plot(row["value"], i, "o", color=color, ms=5.4, zorder=3)
            ax.set_xlim(-span * 1.3, span * 1.3)
            ax.set_ylim(-0.65, len(rows) - 0.35)
            ax.set_yticks(y)
            ax.set_yticklabels([row["label"] for row in rows], fontsize=9.4, color=t["ink_soft"])
            ax.tick_params(axis="y", length=0, pad=6)
            ax.set_xlabel(theme.tr("Diagnostic estimate with interval", "诊断估计与区间"))
            theme.left_title(ax, theme.tr("RD design diagnostics", "断点设计诊断"),
                             " · ".join(self._summary_parts))


def estimate_plot(result, **kwargs):
    return EstimatePlot(result, **kwargs)


def randomization_inference_plot(result, **kwargs):
    return RandomizationInferencePlot(result, **kwargs)


def randomization_balance_plot(result, **kwargs):
    return RandomizationBalancePlot(result, **kwargs)


def iv_diagnostics_plot(result, **kwargs):
    return IVDiagnosticsPlot(result, **kwargs)


def sensitivity_plot(result, **kwargs):
    return SensitivityPlot(result, **kwargs)


def sensitivity_contour_plot(result, **kwargs):
    return SensitivityContourPlot(result, **kwargs)


def design_diagnostics_plot(result, **kwargs):
    return DesignDiagnosticsPlot(result, **kwargs)