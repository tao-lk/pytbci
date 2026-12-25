"""Result containers shared across the tbci diagnostic helper families."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

class FrameDict(dict):
    """A ``dict`` result that also renders as a tidy ``pandas.DataFrame``.

    Behaves exactly like the ``dict`` it subclasses; adds :meth:`to_frame`.
    """

    def to_frame(self):
        """Render as a ``pandas.DataFrame`` (raises if pandas is absent)."""
        import pandas as pd

        return pd.DataFrame(dict(self))


class KeywordDiagnostics(FrameDict):
    """:func:`~tbci.visualize_keywords` result: ``{set_name: [row, ...]}``.
    :meth:`to_frame` stacks every set's rows into one long frame with a leading
    ``set`` column."""

    _COLUMNS = ["set", "keyword", "count", "proportion", "doc_freq", "in_vocab"]

    def to_frame(self):
        """The per-keyword rows across all sets as one long DataFrame, with a
        ``set`` column naming the keyword set each row came from."""
        import pandas as pd

        rows = [{"set": name, **row} for name, items in self.items() for row in items]
        return pd.DataFrame(rows, columns=self._COLUMNS)


class TimePrevalenceCI(FrameDict):
    """:func:`~tbci.time_prevalence_ci` result: ``labels`` plus ``(T, K)``
    arrays ``mean``/``ci_low``/``ci_high``/``sd``. :meth:`to_frame` melts them to
    one row per (period, topic)."""

    _COLUMNS = ["period", "topic", "mean", "ci_low", "ci_high", "sd"]

    def to_frame(self):
        """Long tidy frame, one row per (period, topic), with columns
        ``period``, ``topic``, ``mean``, ``ci_low``, ``ci_high``, ``sd``."""
        import numpy as np
        import pandas as pd

        labels = list(self["labels"])
        mean = np.asarray(self["mean"])
        lo = np.asarray(self["ci_low"])
        hi = np.asarray(self["ci_high"])
        sd = np.asarray(self["sd"])
        T, K = mean.shape
        rows = [
            {
                "period": labels[t],
                "topic": k,
                "mean": float(mean[t, k]),
                "ci_low": float(lo[t, k]),
                "ci_high": float(hi[t, k]),
                "sd": float(sd[t, k]),
            }
            for t in range(T)
            for k in range(K)
        ]
        return pd.DataFrame(rows, columns=self._COLUMNS)


@dataclass
class StrataPrevalence:
    """Mean topic prevalence within one covariate stratum, with intervals."""

    stratum: object
    n: int
    topic_names: list
    mean: np.ndarray
    ci_low: np.ndarray
    ci_high: np.ndarray

    def as_dict(self) -> dict:
        return {
            "stratum": self.stratum,
            "n": self.n,
            **{
                name: {
                    "mean": float(self.mean[t]),
                    "ci": (float(self.ci_low[t]), float(self.ci_high[t])),
                }
                for t, name in enumerate(self.topic_names)
            },
        }
