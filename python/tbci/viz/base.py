"""Backend-neutral panel contract and shared figure lifecycle.

Every panel computes its numbers once and exposes three renderers:

- ``.to_frame()`` returns the numbers behind the picture as a DataFrame.
- ``.to_png(path=None)`` returns a matplotlib figure and saves PNG/PDF/SVG.
- ``.to_html(path=None)`` returns a Plotly build where interaction earns its keep.

Visual tokens live in :mod:`tbci.viz.theme`. Panels read them at draw time, so a
palette switch applies to already-constructed panels on their next render.
"""

from __future__ import annotations

import functools
from contextlib import contextmanager

from . import captions, theme

_UNSET = theme.UNSET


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

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        init = cls.__init__
        if getattr(init, "_tbci_style_wrapped", False):
            return

        @functools.wraps(init)
        def wrapped(self, *args, **call_kwargs):
            style = {
                key: call_kwargs.pop(key, _UNSET)
                for key in ("font", "title", "subtitle", "caption")
            }
            self._tbci_style = style
            init(self, *args, **call_kwargs)

        wrapped._tbci_style_wrapped = True
        cls.__init__ = wrapped

    def _style_get(self, key):
        style = getattr(self, "_tbci_style", None)
        if style is None:
            return _UNSET
        return style.get(key, _UNSET)

    def _font_value(self):
        font = self._style_get("font")
        return None if font is _UNSET else font

    def _title_hidden(self):
        title = self._style_get("title")
        return title is None or (title is not _UNSET and not str(title).strip())

    def _subtitle_hidden(self):
        subtitle = self._style_get("subtitle")
        return subtitle is None or (subtitle is not _UNSET and not str(subtitle).strip())

    def _default_caption(self):
        return captions.caption_for(self)

    @contextmanager
    def _style_scope(self):
        token = theme.push_style(
            font=self._style_get("font"),
            title=self._style_get("title"),
            subtitle=self._style_get("subtitle"),
            caption=self._style_get("caption"),
        )
        try:
            yield
        finally:
            theme.pop_style(token)

    def _finish_figure(self, fig):
        if not getattr(fig, "_tbci_caption_drawn", False):
            caption = self._style_get("caption")
            if caption is None or (caption is not _UNSET and not str(caption).strip()):
                pass
            else:
                text = self._default_caption() if caption is _UNSET else caption
                if text is not None and str(text).strip():
                    theme.note_text(fig, text)
        theme.apply_figure_font(fig, self._font_value())
        return fig

    def _finish_plotly(self, fig):
        font = self._font_value()
        target = getattr(fig, "figure", fig)
        if font is not None:
            try:
                target.update_layout(font=dict(family=theme.plotly_font_family(font)))
            except Exception:
                pass
        caption = self._style_get("caption")
        if caption is None or (caption is not _UNSET and not str(caption).strip()):
            return fig
        if caption is _UNSET and self._title_hidden():
            return fig
        text = self._default_caption() if caption is _UNSET else caption
        if text is None or not str(text).strip():
            return fig
        existing = []
        try:
            existing = [getattr(item, "text", "") for item in target.layout.annotations]
        except Exception:
            pass
        if str(text) not in existing:
            theme.add_plotly_caption(target, text)
        return fig

    def _rc_context(self, plt):
        existing = list(plt.rcParams.get("font.sans-serif", []))
        return plt.rc_context(theme.matplotlib_rc(self._font_value(), existing=existing))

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
        with self._style_scope():
            with self._rc_context(plt):
                theme.apply_matplotlib(plt, font=self._font_value())
                fig = plt.figure(
                    figsize=figsize or self._figsize(), layout="constrained",
                )
                fig._tbci_style = dict(getattr(self, "_tbci_style", {}))
                self._draw(fig, **kwargs)
                self._finish_figure(fig)
        return fig

    def _interactive(self, **kwargs):
        raise NotImplementedError(
            f"{type(self).__name__} has no interactive build; use to_png() or to_frame()"
        )

    # --- public renderers ---------------------------------------------------
    def _save_figure(self, path, *, dpi=300, fmt=None, **kwargs):
        plt = _require("matplotlib.pyplot", "viz")
        fig = self._figure(**kwargs)
        with self._rc_context(plt):
            if fmt == "svg":
                with theme.svg_safe_font_weights(fig):
                    fig.savefig(
                        path, dpi=dpi, bbox_inches="tight", format=fmt,
                        facecolor=fig.get_facecolor(),
                    )
            else:
                fig.savefig(
                    path, dpi=dpi, bbox_inches="tight", format=fmt,
                    facecolor=fig.get_facecolor(),
                )
        return fig

    def to_png(self, path: str | None = None, *, dpi: int = 300, **kwargs):
        """Render to matplotlib and optionally save by extension.

        The default raster resolution is 300 dpi. When ``path`` carries a vector
        extension the format is inferred from that extension.
        """
        if path is None:
            return self._figure(**kwargs)
        import os

        ext = os.path.splitext(str(path))[1].lower().lstrip(".")
        fmt = ext if ext in ("png", "pdf", "svg", "eps", "tif", "tiff") else None
        return self._save_figure(path, dpi=dpi, fmt=fmt, **kwargs)

    def to_pdf(self, path: str, *, dpi: int = 300, **kwargs):
        """Vector PDF with TrueType embedded fonts."""
        return self._save_figure(path, dpi=dpi, fmt="pdf", **kwargs)

    def to_svg(self, path: str, *, dpi: int = 300, **kwargs):
        """Vector SVG with editable text and no base64 bitmap embedding."""
        return self._save_figure(path, dpi=dpi, fmt="svg", **kwargs)

    def to_eps(self, path: str, *, dpi: int = 300, **kwargs):
        """Vector EPS with TrueType embedded fonts."""
        return self._save_figure(path, dpi=dpi, fmt="eps", **kwargs)

    def audit(self, *, journal=None, min_font=None, close=True, **kwargs):
        """Render once and return deterministic publication audit issues."""
        from .publication import audit_figure

        plt = _require("matplotlib.pyplot", "viz")
        fig = self._figure(**kwargs)
        try:
            return audit_figure(fig, journal=journal, min_font=min_font)
        finally:
            if close:
                plt.close(fig)

    def export(self, basename, **kwargs):
        """Export in multiple formats with audit and optional grayscale preview."""
        from .publication import export_figure

        return export_figure(self, basename, **kwargs)

    def to_html(self, path: str | None = None, **kwargs):
        """Render the interactive build and optionally save it."""
        with self._style_scope():
            fig = self._interactive(**kwargs)
            self._finish_plotly(fig)
            if path is not None:
                fig.write_html(path)
        return fig

    def __repr__(self) -> str:
        return f"{type(self).__name__}({self.title!r})"