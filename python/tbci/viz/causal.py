"""Academic figures for empirical and causal-learning results.

Every panel consumes a standard result object, exposes its numbers through
``to_frame()`` and renders with the shared visualization theme in the active
language. No estimator is re-run here; the figures only read fitted quantities.
"""

from __future__ import annotations

import numpy as np

from . import theme
from .base import Panel


def _as_1d(value, name):
    arr = np.asarray(value, dtype=np.float64)
    if arr.ndim != 1:
        arr = arr.reshape(-1)
    if arr.size == 0:
        raise ValueError(f"{name} is empty")
    return arr


def _result_ci(result, level):
    if hasattr(result, "conf_int"):
        try:
            ci = np.asarray(result.conf_int(level=level), dtype=np.float64)
            if ci.ndim == 2 and ci.shape[1] == 2:
                return ci[:, 0], ci[:, 1]
        except Exception:
            pass
    coef = np.asarray(result.params, dtype=np.float64).reshape(-1)
    if hasattr(result, "std_errors"):
        se = np.asarray(result.std_errors, dtype=np.float64).reshape(-1)
    elif hasattr(result, "se"):
        se = np.broadcast_to(np.asarray(result.se, dtype=np.float64), coef.shape)
    else:
        raise ValueError("result exposes neither conf_int nor standard errors")
    from ..empirical._distributions import normal_ppf

    z = normal_ppf(0.5 + float(level) / 2.0)
    return coef - z * se, coef + z * se


def _topic_or_term_labels(names):
    return [str(name) for name in names]


class CoefPlot(Panel):
    """Coefficient forest plot for one empirical regression fit."""

    title = "Coefficient estimates"

    def __init__(self, result, *, level=0.95, exclude=("const", "intercept"), sort=True,
                 max_params=24, labels=None):
        names = [str(name) for name in getattr(result, "names", [])]
        coef = np.asarray(result.params, dtype=np.float64).reshape(-1)
        if not names or len(names) != coef.size:
            names = [f"b{i}" for i in range(coef.size)]
        lo, hi = _result_ci(result, level)
        keep = [
            i for i, name in enumerate(names)
            if name.lower() not in {str(e).lower() for e in exclude}
        ]
        if not keep:
            keep = list(range(coef.size))
        rows = [
            {
                "term": names[i],
                "coef": float(coef[i]),
                "ci_low": float(lo[i]),
                "ci_high": float(hi[i]),
                "n": int(getattr(result, "nobs", 0) or 0),
            }
            for i in keep
        ]
        for row in rows:
            row["reliable"] = bool(np.isfinite(row["coef"]) and np.isfinite(row["ci_low"])
                                   and np.isfinite(row["ci_high"]))
        if sort:
            rows.sort(key=lambda row: abs(row["coef"]), reverse=True)
        if max_params is not None and len(rows) > int(max_params):
            rows = rows[: int(max_params)]
        rows.sort(key=lambda row: row["coef"])
        if labels is not None:
            lookup = dict(labels) if isinstance(labels, dict) else {}
            for row in rows:
                row["display"] = str(lookup.get(row["term"], row["term"]))
        else:
            for row in rows:
                row["display"] = row["term"]
        self._rows = rows
        self._level = float(level)
        self._nobs = int(getattr(result, "nobs", 0) or 0)

    def to_frame(self):
        import pandas as pd

        columns = ["term", "display", "coef", "ci_low", "ci_high", "reliable", "n"]
        return pd.DataFrame(self._rows, columns=columns)

    def _figsize(self):
        n = max(len(self._rows), 1)
        return (6.8, max(2.8, 0.36 * n + 1.55))

    def _draw(self, fig):
        t = theme.tokens()
        rows = self._rows
        ax = fig.subplots()
        theme.style_axes(ax, grid="x", spines=("top", "right", "left"))
        if not rows:
            ax.text(0.5, 0.5, theme.tr("No coefficients to plot", "没有可绘制的系数"),
                    ha="center", va="center", transform=ax.transAxes, color=t["muted"])
            ax.set_axis_off()
            return
        y = np.arange(len(rows))
        for i in range(len(rows)):
            if i % 2 == 0:
                ax.axhspan(i - 0.44, i + 0.44, color=t["surface_alt"], zorder=0, lw=0)
        ax.axvline(0.0, color=t["zero"], lw=1.0, zorder=1)
        span = max(
            max(abs(row["ci_low"]), abs(row["ci_high"]), abs(row["coef"]))
            for row in rows
            if row["reliable"]
        ) if any(row["reliable"] for row in rows) else 1.0
        span = max(span, 1e-12)
        for i, row in enumerate(rows):
            color = t["primary"] if row["reliable"] else t["dead"]
            if row["reliable"]:
                ax.plot(
                    [row["ci_low"], row["ci_high"]], [i, i], color=color,
                    lw=2.0, solid_capstyle="butt", zorder=2, alpha=0.86,
                )
                ax.plot(
                    row["coef"], i, "o", color=color, ms=5.8,
                    mec=t["surface"], mew=0.9, zorder=3,
                )
                ax.text(
                    max(row["ci_high"], row["coef"]) + span * 0.035, i,
                    f"{row['coef']:+.3f}", va="center", ha="left",
                    fontsize=9.2, color=t["muted"], zorder=4,
                )
            else:
                ax.plot(row["coef"], i, "x", color=color, ms=6.4, mew=1.6, zorder=3)
        ax.set_xlim(-span * 1.32, span * 1.32)
        ax.set_ylim(-0.65, len(rows) - 0.35)
        ax.set_yticks(y)
        ax.set_yticklabels(
            [row["display"] for row in rows], fontsize=9.8, color=t["ink_soft"]
        )
        ax.tick_params(axis="y", length=0, pad=6)
        ax.set_xlabel(theme.tr("Coefficient with {p:.0f}% interval",
                               "系数与{p:.0f}%置信区间", p=self._level * 100))
        subtitle = theme.tr(
            "{n} observations · interval excludes zero marks a stable sign",
            "{n}个观测 · 区间不跨零表示方向稳定", n=self._nobs,
        )
        theme.left_title(ax, theme.tr(self.title, "系数估计"), subtitle)


class EventStudyPlot(Panel):
    """Event-study coefficients with a reference period and pre-trend test."""

    title = "Event study"

    def __init__(self, result, *, level=0.95):
        event = getattr(result, "event_study", None)
        if event is None:
            raise ValueError(
                "result has no event_study metadata; pass the output of event_study()"
            )
        names = [str(name) for name in getattr(result, "names", [])]
        coef = np.asarray(result.params, dtype=np.float64).reshape(-1)
        lo, hi = _result_ci(result, level)
        idx = {name: i for i, name in enumerate(names)}
        rows = []
        for rel, term in zip(event.get("relative_times", []), event.get("terms", [])):
            if term not in idx:
                continue
            i = idx[term]
            rows.append({
                "relative_time": float(rel), "term": str(term),
                "coef": float(coef[i]), "ci_low": float(lo[i]), "ci_high": float(hi[i]),
                "reference": False,
            })
        if "reference" in event:
            rows.append({
                "relative_time": float(event["reference"]),
                "term": "reference", "coef": 0.0, "ci_low": 0.0, "ci_high": 0.0,
                "reference": True,
            })
        rows.sort(key=lambda row: row["relative_time"])
        self._rows = rows
        self._pretrend = event.get("pretrend")
        self._reference = event.get("reference")
        self._window = event.get("window")
        self._level = float(level)
        self._nobs = int(getattr(result, "nobs", 0) or 0)

    def to_frame(self):
        import pandas as pd

        columns = ["relative_time", "term", "coef", "ci_low", "ci_high", "reference"]
        return pd.DataFrame(self._rows, columns=columns)

    def _figsize(self):
        return (6.9, 4.2)

    def _draw(self, fig):
        t = theme.tokens()
        rows = self._rows
        ax = fig.subplots()
        theme.style_axes(ax, grid="both", spines=("top", "right"))
        if not rows:
            ax.text(0.5, 0.5, theme.tr("No event-study coefficients", "没有事件研究系数"),
                    ha="center", va="center", transform=ax.transAxes, color=t["muted"])
            ax.set_axis_off()
            return
        ax.axhline(0.0, color=t["zero"], lw=1.0, zorder=1)
        if self._reference is not None:
            ax.axvline(float(self._reference), color=t["border"], lw=0.9,
                       ls=(0, (3, 3)), zorder=1)
        xs = [row["relative_time"] for row in rows]
        if min(xs) < 0 < max(xs):
            ax.axvspan(min(xs) - 0.5, 0.0, color=t["surface_alt"], zorder=0, lw=0)
        color_pre = t["muted"]
        color_post = t["primary"]
        for i, row in enumerate(rows):
            color = t["subtle"] if row["reference"] else (
                color_pre if row["relative_time"] < 0 else color_post
            )
            if row["reference"]:
                ax.plot(row["relative_time"], 0.0, "o", mfc=t["surface"],
                        mec=color, mew=1.5, ms=5.8, zorder=4)
                continue
            ax.plot([row["relative_time"], row["relative_time"]],
                    [row["ci_low"], row["ci_high"]],
                    color=color, lw=1.8, zorder=2)
            ax.plot(row["relative_time"], row["coef"], "o", color=color,
                    ms=5.6, mec=t["surface"], mew=0.9, zorder=3)
        ax.set_xlabel(theme.tr("Time relative to treatment", "相对处理时间"))
        ax.set_ylabel(theme.tr("Estimate", "估计值"))
        raw = [row["relative_time"] for row in rows]
        if raw:
            span = max(max(raw) - min(raw), 1.0)
            ax.set_xlim(min(raw) - 0.08 * span, max(raw) + 0.08 * span)
        pre = self._pretrend
        pval = None
        if isinstance(pre, dict):
            pval = pre.get("pvalue")
        elif pre is not None:
            pval = getattr(pre, "pvalue", None)
        note = ""
        if pval is not None and np.isfinite(float(pval)):
            note = theme.tr(" · pre-trend p = {p:.3f}", " · 事前趋势p = {p:.3f}",
                            p=float(pval))
        elif self._reference is not None:
            note = theme.tr(" · reference period {r}", " · 参照期{r}", r=self._reference)
        subtitle = theme.tr(
            "{n} observations · {level:.0f}% intervals{note}",
            "{n}个观测 · {level:.0f}%置信区间{note}",
            n=self._nobs, level=self._level * 100, note=note,
        )
        theme.left_title(ax, theme.tr(self.title, "事件研究"), subtitle)


class RDPlot(Panel):
    """Binned outcome, local polynomial fits and jump at the RD cutoff."""

    title = "Regression discontinuity"

    def __init__(self, result, y, x, *, bins=24, degree=None, level=0.95):
        self._result = result
        self._y = _as_1d(y, "y")
        self._x = _as_1d(x, "x")
        if self._x.size != self._y.size:
            raise ValueError("y and x must have the same length")
        self._cutoff = float(result.cutoff)
        self._p = int(degree[0] if isinstance(degree, (tuple, list)) else
                      (degree if degree is not None else result.p))
        self._q = int(degree[1] if isinstance(degree, (tuple, list)) else
                      (degree if degree is not None else result.q))
        self._bins = int(bins)
        self._level = float(level)
        self._h_left = float(result.h_left)
        self._h_right = float(result.h_right)
        self._kernel = str(result.kernel)

    def _weights(self, distance, bandwidth):
        u = np.abs(distance) / max(float(bandwidth), 1e-12)
        u = np.clip(u, 0.0, 1.0)
        kernel = self._kernel.lower()
        if "tri" in kernel:
            return 1.0 - u
        if "epan" in kernel:
            return 1.5 * (1.0 - u ** 2)
        if "gauss" in kernel:
            return np.exp(-0.5 * (u * 2.0) ** 2)
        return (u < 1.0).astype(np.float64)

    def _bin_means(self, mask, low, high):
        x = self._x[mask]
        y = self._y[mask]
        if x.size == 0:
            return np.array([]), np.array([])
        edges = np.linspace(low, high, self._bins + 1)
        idx = np.clip(np.searchsorted(edges, x, side="right") - 1, 0, self._bins - 1)
        bx, by = [], []
        for b in range(self._bins):
            hit = idx == b
            if hit.any():
                bx.append(float(x[hit].mean()))
                by.append(float(y[hit].mean()))
        return np.asarray(bx), np.asarray(by)

    def to_frame(self):
        import pandas as pd

        c = self._cutoff
        rows = []
        for side, mask, bw, deg in (
            ("left", self._x < c, self._h_left, self._p),
            ("right", self._x >= c, self._h_right, self._q),
        ):
            local = mask & (np.abs(self._x - c) <= bw)
            if not np.any(local):
                continue
            w = self._weights(self._x[local] - c, bw)
            try:
                coef = np.polyfit(self._x[local] - c, self._y[local], deg, w=np.sqrt(w))
            except Exception:
                continue
            grid = np.linspace(-bw if side == "left" else 0.0,
                               0.0 if side == "left" else bw, 80)
            fit = np.polyval(coef, grid)
            for gx, gy in zip(grid + c, fit):
                rows.append({"side": side, "x": float(gx), "fit": float(gy)})
        return pd.DataFrame(rows)

    def _figsize(self):
        return (6.9, 4.5)

    def _draw(self, fig):
        t = theme.tokens()
        ax = fig.subplots()
        theme.style_axes(ax, grid="both", spines=("top", "right"))
        c = self._cutoff
        left = self._x < c
        right = ~left
        x_min = float(max(self._x.min(), c - self._h_left))
        x_max = float(min(self._x.max(), c + self._h_right))
        if not np.isfinite(x_min) or not np.isfinite(x_max) or x_min >= x_max:
            x_min, x_max = float(self._x.min()), float(self._x.max())
        for mask, side, low, high, bw, deg, color in (
            (left, "left", x_min, c, self._h_left, self._p, t["muted"]),
            (right, "right", c, x_max, self._h_right, self._q, t["primary"]),
        ):
            local = mask & (np.abs(self._x - c) <= bw) & (self._x >= x_min) & (self._x <= x_max)
            if np.any(local):
                w = self._weights(self._x[local] - c, bw)
                try:
                    coef = np.polyfit(self._x[local] - c, self._y[local], deg,
                                      w=np.sqrt(np.clip(w, 0.0, None)))
                    grid = np.linspace(low, high, 160)
                    ax.plot(grid, np.polyval(coef, grid - c), color=color,
                            lw=1.9, zorder=4)
                except Exception:
                    pass
            bx, by = self._bin_means(mask, low, high)
            if bx.size:
                ax.scatter(bx, by, s=18, color=color, alpha=0.52,
                           edgecolor=t["surface"], linewidth=0.5, zorder=3)
        ax.axvline(c, color=t["zero"], lw=1.1, ls=(0, (4, 3)), zorder=2)
        ax.set_xlim(x_min, x_max)
        ax.set_xlabel(theme.tr("Running variable", "断点变量"))
        ax.set_ylabel(theme.tr("Outcome", "结果变量"))
        est = float(self._result.estimate)
        se = float(self._result.se)
        ci = [est - 1.96 * se, est + 1.96 * se] if np.isfinite(se) else [np.nan, np.nan]
        subtitle = theme.tr(
            "Cutoff {c:g} · RD {e:+.3f} [{lo:+.3f}, {hi:+.3f}] · n = {nl} / {nr}",
            "断点{c:g} · RD {e:+.3f} [{lo:+.3f}, {hi:+.3f}] · 左右样本{nl}/{nr}",
            c=c, e=est, lo=ci[0], hi=ci[1],
            nl=int(getattr(self._result, "n_left", np.sum(left))),
            nr=int(getattr(self._result, "n_right", np.sum(right))),
        )
        theme.left_title(ax, theme.tr(self.title, "断点回归"), subtitle)


class PropensityOverlapPlot(Panel):
    """Propensity-score density for treated and control units with support."""

    title = "Propensity score overlap"

    def __init__(self, result, treatment, *, bins=30):
        scores = getattr(result, "propensity", result)
        self._score = _as_1d(scores, "scores")
        self._treat = _as_1d(treatment, "treatment").astype(int)
        if self._score.size != self._treat.size:
            raise ValueError("scores and treatment must have the same length")
        if not np.any(self._treat == 1) or not np.any(self._treat == 0):
            raise ValueError("treatment must contain both arms")
        self._bins = int(bins)
        hi_t = float(self._score[self._treat == 1].max())
        hi_c = float(self._score[self._treat == 0].max())
        lo_t = float(self._score[self._treat == 1].min())
        lo_c = float(self._score[self._treat == 0].min())
        self._support = (max(lo_t, lo_c), min(hi_t, hi_c))
        common = (self._score >= self._support[0]) & (self._score <= self._support[1])
        self._common = common

    def to_frame(self):
        import pandas as pd

        return pd.DataFrame({"propensity": self._score, "treatment": self._treat})

    def _figsize(self):
        return (6.6, 4.0)

    def _draw(self, fig):
        t = theme.tokens()
        ax = fig.subplots()
        theme.style_axes(ax, grid="y", spines=("top", "right"))
        lo = max(0.0, float(self._score.min()) - 0.02)
        hi = min(1.0, float(self._score.max()) + 0.02)
        bins = np.linspace(lo, hi, self._bins + 1)
        for arm, color, label in (
            (0, t["muted"], theme.tr("Control", "对照组")),
            (1, t["primary"], theme.tr("Treated", "处理组")),
        ):
            vals = self._score[self._treat == arm]
            ax.hist(vals, bins=bins, density=True, histtype="step", lw=1.8,
                    color=color, label=label, zorder=3)
            ax.hist(vals, bins=bins, density=True, histtype="stepfilled",
                    alpha=0.10, color=color, zorder=2)
        if self._support[0] < self._support[1]:
            ax.axvspan(self._support[0], self._support[1], color=t["primary_soft"],
                       alpha=0.35, zorder=0, lw=0)
            ax.axvline(self._support[0], color=t["border"], lw=0.9, ls=(0, (3, 2)))
            ax.axvline(self._support[1], color=t["border"], lw=0.9, ls=(0, (3, 2)))
        ax.set_xlim(lo, hi)
        ax.set_xlabel(theme.tr("Estimated propensity score", "估计倾向得分"))
        ax.set_ylabel(theme.tr("Density", "密度"))
        ax.legend(loc="upper center", frameon=False, ncol=2)
        share = float(self._common.mean()) if self._common.size else 0.0
        subtitle = theme.tr(
            "Common support [{a:.3f}, {b:.3f}] · {p:.0%} of units inside",
            "共同支撑[{a:.3f}, {b:.3f}] · {p:.0%}样本落在支撑内",
            a=self._support[0], b=self._support[1], p=share,
        )
        theme.left_title(ax, theme.tr(self.title, "倾向得分重叠"), subtitle)


class BalancePlot(Panel):
    """Love plot of standardized mean differences before and after matching."""

    title = "Covariate balance"

    def __init__(self, after, *, before=None, names=None, threshold=0.1):
        if hasattr(after, "balance"):
            if before is None:
                before = getattr(after, "before_balance", None)
            after = after.balance
        after_arr = _as_1d(after, "after balance")
        if after_arr.size == 1 and before is not None:
            after_arr = np.asarray(after_arr)
        before_arr = None if before is None else _as_1d(before, "before balance")
        if before_arr is not None and before_arr.size != after_arr.size:
            raise ValueError("before and after balance must have the same length")
        labels = [str(n) for n in names] if names is not None else [
            f"x{i + 1}" for i in range(after_arr.size)
        ]
        if len(labels) != after_arr.size:
            raise ValueError("names must match the number of covariates")
        rows = []
        for i, label in enumerate(labels):
            rows.append({
                "covariate": label,
                "before": None if before_arr is None else float(before_arr[i]),
                "after": float(after_arr[i]),
                "abs_after": float(abs(after_arr[i])),
                "threshold": float(threshold),
            })
        rows.sort(key=lambda row: row["abs_after"], reverse=True)
        self._rows = rows
        self._threshold = float(threshold)

    def to_frame(self):
        import pandas as pd

        return pd.DataFrame(self._rows, columns=[
            "covariate", "before", "after", "abs_after", "threshold"
        ])

    def _figsize(self):
        n = max(len(self._rows), 1)
        return (6.4, max(2.8, 0.34 * n + 1.4))

    def _draw(self, fig):
        t = theme.tokens()
        rows = self._rows
        ax = fig.subplots()
        theme.style_axes(ax, grid="x", spines=("top", "right", "left"))
        if not rows:
            ax.text(0.5, 0.5, theme.tr("No balance diagnostics", "没有平衡性诊断"),
                    ha="center", va="center", transform=ax.transAxes, color=t["muted"])
            ax.set_axis_off()
            return
        y = np.arange(len(rows))
        ax.axvline(0.0, color=t["zero"], lw=1.0, zorder=1)
        for sign in (-1.0, 1.0):
            ax.axvline(sign * self._threshold, color=t["accent"], lw=1.0,
                       ls=(0, (3, 3)), zorder=1)
        for i, row in enumerate(rows):
            if row["before"] is not None:
                ax.plot(row["before"], i, "o", mfc=t["surface"], mec=t["muted"],
                        ms=5.6, mew=1.4, zorder=3)
            ax.plot(row["after"], i, "o", color=t["primary"], ms=6.0,
                    mec=t["surface"], mew=0.9, zorder=4)
            if row["before"] is not None:
                ax.plot([row["before"], row["after"]], [i, i],
                        color=t["border"], lw=0.9, zorder=2)
        span = max(
            [abs(row["after"]) for row in rows]
            + ([abs(row["before"]) for row in rows if row["before"] is not None])
        )
        span = max(span, self._threshold * 1.5, 1e-6)
        ax.set_xlim(-span * 1.25, span * 1.25)
        ax.set_ylim(-0.65, len(rows) - 0.35)
        ax.set_yticks(y)
        ax.set_yticklabels([row["covariate"] for row in rows],
                           fontsize=9.8, color=t["ink_soft"])
        ax.tick_params(axis="y", length=0, pad=6)
        ax.set_xlabel(theme.tr("Standardized mean difference",
                               "标准化均值差"))
        has_before = any(row["before"] is not None for row in rows)
        handles = []
        if has_before:
            handles.append(ax.plot([], [], "o", mfc=t["surface"], mec=t["muted"],
                                   ms=5.6, mew=1.4, label=theme.tr("Before matching", "匹配前"))[0])
        handles.append(ax.plot([], [], "o", color=t["primary"], ms=6.0,
                               mec=t["surface"], mew=0.9,
                               label=theme.tr("After matching", "匹配后"))[0])
        ax.legend(handles=handles, loc="lower right", frameon=False)
        subtitle = theme.tr(
            "Dashed lines mark ±{t:g}; dots beyond are imbalanced",
            "虚线为±{t:g}；超出该范围表示不平衡", t=self._threshold,
        )
        theme.left_title(ax, theme.tr(self.title, "协变量平衡"), subtitle)


class CATEPlot(Panel):
    """Conditional average treatment effect distribution and heterogeneity."""

    title = "Conditional treatment effects"

    def __init__(self, source, *, X=None, covariate=None, covariate_name=None,
                 bins=12):
        if hasattr(source, "effect"):
            if X is None:
                raise ValueError("pass X to evaluate a fitted CATE learner")
            cate = np.asarray(source.effect(X), dtype=np.float64).reshape(-1)
        elif hasattr(source, "cate"):
            cate = np.asarray(source.cate, dtype=np.float64).reshape(-1)
        else:
            cate = np.asarray(source, dtype=np.float64).reshape(-1)
        if cate.size == 0:
            raise ValueError("CATE values are empty")
        if covariate is None and X is not None and isinstance(X, np.ndarray) and X.ndim == 2:
            if X.shape[1] == 1:
                covariate = X[:, 0]
                if covariate_name is None:
                    covariate_name = "x1"
        if isinstance(covariate, str):
            if X is None or not hasattr(X, "columns"):
                raise ValueError("covariate as a column name needs a DataFrame X")
            covariate_name = covariate_name or str(covariate)
            covariate = np.asarray(X[covariate], dtype=np.float64)
        elif covariate is not None:
            covariate = np.asarray(covariate, dtype=np.float64).reshape(-1)
            if covariate.size != cate.size:
                raise ValueError("covariate must have one entry per CATE")
            if covariate_name is None:
                covariate_name = "covariate"
        self._cate = cate
        self._covariate = covariate
        self._covariate_name = covariate_name or "covariate"
        self._bins = int(bins)

    def to_frame(self):
        import pandas as pd

        data = {"cate": self._cate}
        if self._covariate is not None:
            data["covariate"] = self._covariate
        return pd.DataFrame(data)

    def _figsize(self):
        return (9.8, 4.2)

    def _draw(self, fig):
        t = theme.tokens()
        axes = fig.subplots(1, 2, gridspec_kw={"width_ratios": [1.0, 1.25],
                                              "wspace": 0.28})
        left, right = axes
        theme.style_axes(left, grid="y", spines=("top", "right"))
        cate = self._cate
        mean_cate = float(np.mean(cate))
        median_cate = float(np.median(cate))
        left.hist(cate, bins=min(30, max(8, int(np.sqrt(cate.size)) + 4)),
                  color=t["primary"], alpha=0.78, edgecolor=t["surface"],
                  linewidth=0.8, zorder=2)
        left.axvline(0.0, color=t["zero"], lw=1.0, zorder=1)
        left.axvline(mean_cate, color=t["accent"], lw=1.8, zorder=4)
        left.set_xlabel(theme.tr("Estimated CATE", "估计CATE"))
        left.set_ylabel(theme.tr("Frequency", "频数"))
        left.set_title(theme.tr("Distribution", "CATE分布"), loc="left",
                       fontsize=10.6, color=t["ink_soft"], pad=8)

        theme.style_axes(right, grid="y", spines=("top", "right"))
        if self._covariate is not None:
            cov = self._covariate
            order = np.argsort(cov)
            xs = cov[order]
            ys = cate[order]
            n = xs.size
            chunks = np.array_split(np.arange(n), max(2, min(self._bins, n)))
            bx = np.asarray([xs[c].mean() for c in chunks])
            bmean = np.asarray([ys[c].mean() for c in chunks])
            bse = np.asarray([
                ys[c].std(ddof=1) / np.sqrt(max(c.size, 1)) if c.size > 1 else 0.0
                for c in chunks
            ])
            lo = np.clip(bmean - 1.96 * bse, None, None)
            hi = bmean + 1.96 * bse
            right.scatter(xs, ys, s=9, color=t["primary"], alpha=0.18,
                          linewidths=0, zorder=1)
            right.errorbar(bx, bmean, yerr=[bmean - lo, hi - bmean], fmt="o-",
                           color=t["primary"], lw=1.6, ms=5.0,
                           mec=t["surface"], mew=0.8, ecolor=t["border"],
                           elinewidth=1.0, capsize=2.0, zorder=3)
            right.set_xlabel(self._covariate_name)
            right.set_title(theme.tr("CATE by covariate", "CATE随协变量变化"),
                            loc="left", fontsize=10.6, color=t["ink_soft"], pad=8)
        else:
            sorted_cate = np.sort(cate)
            share = np.arange(1, sorted_cate.size + 1) / sorted_cate.size
            right.plot(sorted_cate, share, color=t["primary"], lw=1.8, zorder=2)
            right.axvline(0.0, color=t["zero"], lw=1.0, zorder=1)
            right.axvline(mean_cate, color=t["accent"], lw=1.5, ls=(0, (3, 2)), zorder=1)
            right.set_xlabel(theme.tr("Estimated CATE", "估计CATE"))
            right.set_ylabel(theme.tr("Cumulative share", "累计占比"))
            right.set_title(theme.tr("Sorted CATE", "CATE排序曲线"), loc="left",
                            fontsize=10.6, color=t["ink_soft"], pad=8)
        right.axhline(0.0, color=t["zero"], lw=1.0, zorder=1)
        right.axhline(mean_cate, color=t["accent"], lw=1.2, ls=(0, (3, 2)), zorder=2)
        positive = float(np.mean(cate > 0.0)) if cate.size else 0.0
        subtitle = theme.tr(
            "Mean {m:+.3f} · median {md:+.3f} · positive share {p:.0%} · n = {n}",
            "均值{m:+.3f} · 中位数{md:+.3f} · 正值占比{p:.0%} · n = {n}",
            m=mean_cate, md=median_cate, p=positive, n=cate.size,
        )
        theme.figure_title(
            fig, theme.tr(self.title, "条件平均处理效应"),
            subtitle, fontsize=12.5,
        )


class SyntheticControlPlot(Panel):
    """Treated trajectory against its synthetic control and the gap."""

    title = "Synthetic control"

    def __init__(self, result):
        self._result = result
        self._times = np.asarray(getattr(result, "times", []), dtype=object)
        self._treated = _as_1d(result.treated, "treated")
        self._synthetic = _as_1d(result.synthetic, "synthetic")
        self._gap = _as_1d(result.gap, "gap")
        if self._times.size != self._treated.size:
            self._times = np.arange(self._treated.size)
        self._pre = np.asarray(getattr(result, "pre_mask", []), dtype=bool)
        self._post = np.asarray(getattr(result, "post_mask", []), dtype=bool)

    def to_frame(self):
        import pandas as pd

        period = np.where(self._post, "post", np.where(self._pre, "pre", "other"))
        return pd.DataFrame({
            "time": self._times, "treated": self._treated,
            "synthetic": self._synthetic, "gap": self._gap,
            "period": period,
        })

    def _figsize(self):
        return (7.1, 5.2)

    def _draw(self, fig):
        t = theme.tokens()
        n = self._treated.size
        x = np.arange(n, dtype=float)
        numeric = all(isinstance(v, (int, float, np.integer, np.floating))
                      for v in self._times)
        axes = fig.subplots(2, 1, sharex=True, gridspec_kw={"hspace": 0.22})
        top, bottom = axes
        theme.style_axes(top, grid="y", spines=("top", "right"))
        theme.style_axes(bottom, grid="y", spines=("top", "right"))
        post_idx = np.flatnonzero(self._post)
        if post_idx.size:
            cut = float(x[post_idx[0]]) - 0.5
            for ax in axes:
                ax.axvspan(cut, x[-1] + 0.5, color=t["surface_alt"], zorder=0, lw=0)
                ax.axvline(cut, color=t["border"], lw=0.9, ls=(0, (3, 2)), zorder=1)
        top.plot(x, self._synthetic, color=t["muted"], lw=1.6, ls=(0, (4, 2)),
                 label=theme.tr("Synthetic", "合成控制"), zorder=2)
        top.plot(x, self._treated, color=t["primary"], lw=1.9,
                 label=theme.tr("Treated", "处理单位"), zorder=3)
        top.set_ylabel(theme.tr("Outcome", "结果变量"))
        top.legend(loc="upper left", frameon=False, ncol=2)
        top.set_title(theme.tr("Observed and counterfactual trajectory",
                               "观测轨迹与反事实轨迹"),
                      loc="left", fontsize=10.6, color=t["ink_soft"], pad=8)
        bottom.axhline(0.0, color=t["zero"], lw=1.0, zorder=1)
        bottom.plot(x, self._gap, color=t["accent"], lw=1.8, zorder=3)
        bottom.fill_between(x, 0.0, self._gap, color=t["accent"], alpha=0.13, lw=0)
        bottom.set_ylabel(theme.tr("Gap", "差距"))
        bottom.set_title(theme.tr("Treated minus synthetic", "处理单位减合成控制"),
                         loc="left", fontsize=10.6, color=t["ink_soft"], pad=8)
        if numeric:
            bottom.set_xlabel(theme.tr("Time", "时间"))
        else:
            bottom.set_xticks(x[::max(1, n // 8)])
            bottom.set_xticklabels([str(self._times[i]) for i in range(0, n, max(1, n // 8))],
                                   rotation=25, ha="right")
        att = float(getattr(self._result, "att", np.nan))
        se = float(getattr(self._result, "se", np.nan))
        pval = float(getattr(self._result, "pvalue", np.nan))
        pre_rmspe = float(getattr(self._result, "pre_rmspe", np.nan))
        post_rmspe = float(getattr(self._result, "post_rmspe", np.nan))
        parts = []
        if np.isfinite(att):
            parts.append(theme.tr("ATT {a:+.3f}", "ATT {a:+.3f}", a=att))
        if np.isfinite(se):
            parts.append(theme.tr("SE {s:.3f}", "标准误{s:.3f}", s=se))
        if np.isfinite(pval):
            parts.append(theme.tr("p = {p:.3f}", "p = {p:.3f}", p=pval))
        if np.isfinite(pre_rmspe) and np.isfinite(post_rmspe):
            parts.append(theme.tr("RMSPE {a:.3f} → {b:.3f}",
                                  "RMSPE {a:.3f} → {b:.3f}", a=pre_rmspe, b=post_rmspe))
        theme.figure_title(
            fig, theme.tr(self.title, "合成控制"),
            " · ".join(parts), fontsize=12.5,
        )


def coef_plot(result, **kwargs) -> CoefPlot:
    return CoefPlot(result, **kwargs)


def event_study_plot(result, **kwargs) -> EventStudyPlot:
    return EventStudyPlot(result, **kwargs)


def rd_plot(result, y, x, **kwargs) -> RDPlot:
    return RDPlot(result, y, x, **kwargs)


def propensity_overlap_plot(result, treatment, **kwargs) -> PropensityOverlapPlot:
    return PropensityOverlapPlot(result, treatment, **kwargs)


def balance_plot(after, **kwargs) -> BalancePlot:
    return BalancePlot(after, **kwargs)


def cate_plot(source, **kwargs) -> CATEPlot:
    return CATEPlot(source, **kwargs)


def synthetic_control_plot(result) -> SyntheticControlPlot:
    return SyntheticControlPlot(result)