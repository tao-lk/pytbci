"""Live progress bars shared by Rust model fits and Python driver loops.

The callback contract is ``callback(iteration, total, info)``. ``info`` is a
mapping with optional keys such as ``ll`` or ``perplexity``. ``progress=None``
shows a bar only when stderr is an interactive terminal, matching the Rust
fit bindings; ``True`` forces the bar on, ``False`` disables it, and a callable
is forwarded unchanged.
"""

from __future__ import annotations

import sys
import time


class ProgressBar:
    """Minimal terminal progress bar with elapsed time and ETA."""

    def __init__(self, label="tbci", *, stream=None, width=24,
                 min_interval=0.05):
        self.label = str(label) if label else "tbci"
        self.stream = stream if stream is not None else sys.stderr
        self.width = max(8, int(width))
        self.min_interval = max(0.0, float(min_interval))
        self._start = time.perf_counter()
        self._last = 0.0
        self._last_iter = None
        self._closed = False
        self._printed = False

    def _render(self, iteration, total, info):
        total = max(int(total), 0)
        iteration = max(0, min(int(iteration), total)) if total else max(0, int(iteration))
        frac = 1.0 if total == 0 else iteration / total
        filled = int(round(self.width * frac))
        bar = "#" * filled + "-" * (self.width - filled)
        elapsed = max(time.perf_counter() - self._start, 1e-9)
        if 0 < iteration < total:
            remaining = elapsed * (total - iteration) / iteration
            eta = "%.1fs" % remaining
        else:
            eta = "0.0s"
        parts = [
            "%s" % self.label,
            "[%s]" % bar,
            "%d/%d" % (iteration, total) if total else "%d" % iteration,
            "%.0f%%" % (100.0 * frac),
            "%.1fs" % elapsed,
            "ETA %s" % eta,
        ]
        if isinstance(info, dict):
            if "ll" in info:
                try:
                    parts.append("ll=%.4f" % float(info["ll"]))
                except (TypeError, ValueError):
                    pass
            if "perplexity" in info:
                try:
                    parts.append("ppl=%.2f" % float(info["perplexity"]))
                except (TypeError, ValueError):
                    pass
        return " ".join(parts)

    def __call__(self, iteration, total, info=None):
        now = time.perf_counter()
        total = int(total) if total is not None else 0
        iteration = int(iteration)
        done = total <= 0 or iteration >= total
        if not done and self._last_iter == iteration:
            return True
        if self._printed and not done and now - self._last < self.min_interval:
            return True
        line = self._render(iteration, total, info)
        try:
            self.stream.write("\r" + line + "   ")
            if done:
                self.stream.write("\n")
                self._closed = True
            self.stream.flush()
        except Exception:
            return True
        self._printed = True
        self._last = now
        self._last_iter = iteration
        return True

    def close(self):
        if self._printed and not self._closed:
            try:
                self.stream.write("\n")
                self.stream.flush()
            except Exception:
                pass
        self._closed = True

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()
        return False


def progress(label="", *, stream=None, **kwargs):
    """Return a progress callback; exported as ``tbci.progress``."""
    return ProgressBar(label=label, stream=stream, **kwargs)


def resolve_progress(value, label="", *, stream=None):
    """Normalize None / bool / callable into a callback or ``None``."""
    if value is False:
        return None
    if value is True:
        return ProgressBar(label=label, stream=stream)
    if value is None:
        target = stream if stream is not None else sys.stderr
        try:
            interactive = bool(target.isatty())
        except Exception:
            interactive = False
        if not interactive:
            return None
        return ProgressBar(label=label, stream=target)
    if callable(value):
        return value
    raise TypeError(
        "progress must be callable, a bool, or None, got %s"
        % type(value).__name__
    )


def report(callback, iteration, total, info=None):
    """Invoke a progress callback, ignoring ordinary display failures."""
    if callback is None:
        return
    try:
        callback(iteration, total, {} if info is None else info)
    except Exception:
        pass


__all__ = ["ProgressBar", "progress", "resolve_progress", "report"]