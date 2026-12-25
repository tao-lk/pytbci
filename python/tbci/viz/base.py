"""Backend-neutral panel contract and shared figure lifecycle.

Every panel computes its numbers once and exposes three renderers:

- ``.to_frame()`` returns the numbers behind the picture as a DataFrame.
- ``.to_png(path=None)`` returns a matplotlib figure and saves PNG/PDF/SVG.
- ``.to_html(path=None)`` returns a Plotly build where interaction earns its keep.

Visual tokens live in :mod:`tbci.viz.theme`. Panels read them at draw time, so a
palette switch applies to already-constructed panels on their next render.
"""

from __future__ import annotations

from . import theme


def _configure_fonts(plt):
    """Legacy entry point kept for callers that configured fonts themselves."""
    theme.apply_matplotlib(plt)


def _require(module: str, extra: str):
    """Import an optional backend or raise an actionable install hint."""
    import importlib

    try:
        return importlib.import_module(module)
    except ImportError as exc:  # pragma: no cover - message path
        top = module.split(".")[0]
        raise ImportError(
            f"this needs {top}; install it with `pip install pytbci[{extra}]`"
        ) from exc


def __getattr__(name):
    """Resolve the legacy ``SEQ_CMAP`` / ``DIV_CMAP`` names lazily."""
    if name == "SEQ_CMAP":
        return theme.seq_cmap().name
    if name == "DIV_CMAP":
        return theme.div_cmap().name
    raise AttributeError(name)


class Panel:
    """A computed view with matplotlib, Plotly and DataFrame renderers."""

    #: Short human title, used as the default figure or axes title.
    title: str = ""
    #: Whether ``to_html`` produces a genuine interactive Plotly build.
    interactive: bool = False

    # --- subclasses implement these -----------------------------------------
    def to_frame(self):
        """The numbers behind the picture, as a pandas DataFrame."""
        raise NotImplementedError

    def _draw(self, fig, **kwargs):
        """Draw into a matplotlib Figure or SubFigure.

        Must create its own axes inside ``fig`` and must not call tight_layout.
        """
        raise NotImplementedError

    def _figsize(self):
        """Standalone figure size in inches."""
        return (6.0, 4.5)

    def _figure(self, *, figsize=None, **kwargs):
        """Build a standalone Figure around ``_draw``."""
        plt = _require("matplotlib.pyplot", "viz")
        theme.apply_matplotlib(plt)
        fig = plt.figure(
            figsize=figsize or self._figsize(), layout="constrained",
        )
        self._draw(fig, **kwargs)
        return fig

    def _interactive(self, **kwargs):
        raise NotImplementedError(
            f"{type(self).__name__} has no interactive build; use to_png() or to_frame()"
        )

    # --- public renderers ---------------------------------------------------
    def to_png(self, path: str | None = None, *, dpi: int = 150, **kwargs):
        """Render to matplotlib and optionally save by extension."""
        fig = self._figure(**kwargs)
        if path is not None:
            fig.savefig(
                path, dpi=dpi, bbox_inches="tight",
                facecolor=fig.get_facecolor(),
            )
        return fig

    def to_pdf(self, path: str, *, dpi: int = 300, **kwargs):
        """Vector PDF with selectable text."""
        return self.to_png(path, dpi=dpi, **kwargs)

    def to_html(self, path: str | None = None, **kwargs):
        """Render the interactive build and optionally save it."""
        fig = self._interactive(**kwargs)
        if path is not None:
            fig.write_html(path)
        return fig

    def __repr__(self) -> str:
        return f"{type(self).__name__}({self.title!r})"