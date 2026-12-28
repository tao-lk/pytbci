"""Publication checks and multi-format export for tbci.viz panels.

This module applies figure-quality rules used for manuscript submission:
final-size canvases, embedded vector fonts, a minimum readable font size,
explicit colorbar checks, missing-glyph detection, text clipping and tick-overlap
checks, plus optional grayscale previews for colour-vision review. The helpers
depend only on the standard library and NumPy at import time; matplotlib and
Pillow are imported only when a figure is audited or exported.
"""

from __future__ import annotations

import io
import logging
import os
import warnings
from contextlib import contextmanager
from dataclasses import dataclass, field

from . import theme

VECTOR_FORMATS = ("pdf", "svg", "eps")
RASTER_FORMATS = ("png", "tif", "tiff")
_LOSSLESS_FORMATS = VECTOR_FORMATS + RASTER_FORMATS
_DISALLOWED_FORMATS = ("jpg", "jpeg")

_SEVERITY = {"INFO": 0, "WARN": 1, "FAIL": 2}
_GLYPH_MARKERS = ("missing from", "Glyph", "findfont")


@dataclass
class ExportResult:
    """Paths written by :func:`export_figure` and the attached layout audit."""

    paths: list = field(default_factory=list)
    issues: list = field(default_factory=list)
    verdict: str = "PASS"
    size_inches: tuple = (0.0, 0.0)

    @property
    def passed(self):
        return self.verdict != "FAIL"


_JOURNALS = {
    "general": {
        "label": "General manuscript",
        "single_in": 3.5,
        "double_in": 7.0,
        "min_font_pt": 6.0,
        "dpi": 300,
        "vector_formats": ["pdf", "svg"],
        "font": "sans-serif",
        "panel_label": "a",
    },
    "nature": {
        "label": "Nature",
        "single_in": 3.5,
        "double_in": 7.2,
        "min_font_pt": 5.0,
        "dpi": 300,
        "vector_formats": ["pdf", "eps"],
        "font": "Helvetica/Arial",
        "panel_label": "a",
    },
    "science": {
        "label": "Science",
        "single_in": 2.2,
        "double_in": 7.2,
        "min_font_pt": 5.0,
        "dpi": 300,
        "vector_formats": ["pdf", "eps"],
        "font": "Helvetica/Arial",
        "panel_label": "A",
    },
    "ieee": {
        "label": "IEEE",
        "single_in": 3.5,
        "double_in": 7.16,
        "min_font_pt": 8.0,
        "dpi": 600,
        "vector_formats": ["pdf", "eps"],
        "font": "Times New Roman",
        "panel_label": "(a)",
    },
    "elsevier": {
        "label": "Elsevier",
        "single_in": 3.54,
        "double_in": 7.48,
        "min_font_pt": 7.0,
        "dpi": 300,
        "vector_formats": ["pdf", "eps"],
        "font": "Helvetica/Arial",
        "panel_label": "(a)",
    },
    "pnas": {
        "label": "PNAS",
        "single_in": 3.42,
        "double_in": 7.0,
        "min_font_pt": 6.0,
        "dpi": 300,
        "vector_formats": ["pdf", "eps"],
        "font": "Helvetica/Arial/Times",
        "panel_label": "(A)",
    },
    "chinese": {
        "label": "Chinese core journal",
        "single_in": 3.15,
        "double_in": 6.7,
        "min_font_pt": 8.0,
        "dpi": 600,
        "vector_formats": ["pdf"],
        "font": "SimSun/Times New Roman",
        "panel_label": "(a)",
    },
}


def available_journals():
    """Journal identifiers accepted by :func:`journal_spec` and export helpers."""
    return list(_JOURNALS)


def journal_spec(name="general"):
    """Final-size and typography requirements for a journal preset."""
    key = str(name).strip().lower()
    if key not in _JOURNALS:
        raise ValueError(
            f"unknown journal {name!r}; choose from {available_journals()}"
        )
    entry = _JOURNALS[key]
    return {
        "name": key,
        "label": entry["label"],
        "single_in": float(entry["single_in"]),
        "double_in": float(entry["double_in"]),
        "min_font_pt": float(entry["min_font_pt"]),
        "dpi": int(entry["dpi"]),
        "vector_formats": list(entry["vector_formats"]),
        "font": entry["font"],
        "panel_label": entry["panel_label"],
    }


def audit_verdict(issues):
    """Return ``PASS``, ``WARN`` or ``FAIL`` for an audit issue list."""
    if not issues:
        return "PASS"
    return max(issues, key=lambda item: _SEVERITY.get(item[0], 0))[0]


def _font_size(text):
    try:
        return float(text.get_fontsize())
    except (TypeError, ValueError):
        return 0.0


def _visible_texts(fig, text_cls):
    out = []
    for text in fig.findobj(text_cls):
        try:
            if text.get_visible() and str(text.get_text()).strip():
                out.append(text)
        except Exception:
            continue
    return out


class _GlyphLogHandler(logging.Handler):
    def __init__(self):
        super().__init__()
        self.messages = []

    def emit(self, record):
        message = record.getMessage()
        if any(marker in message for marker in _GLYPH_MARKERS):
            self.messages.append(message)


def _glyph_messages(fig):
    from matplotlib.text import Text

    handler = _GlyphLogHandler()
    logger = logging.getLogger("matplotlib")
    previous = logger.level
    logger.setLevel(logging.WARNING)
    logger.addHandler(handler)
    collected = []
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            buffer = io.BytesIO()
            fig.savefig(buffer, format="png", dpi=100)
            buffer.close()
        for item in caught:
            message = str(item.message)
            if any(marker in message for marker in _GLYPH_MARKERS):
                collected.append(message)
    finally:
        logger.removeHandler(handler)
        logger.setLevel(previous)
    collected.extend(handler.messages)
    return list(dict.fromkeys(collected))


def _ticklabels_overlap(labels, renderer, axis, tolerance):
    boxes = []
    for label in labels:
        try:
            if label.get_visible() and str(label.get_text()).strip():
                boxes.append(label.get_window_extent(renderer))
        except Exception:
            continue
    if len(boxes) < 2:
        return False
    if axis == "x":
        boxes.sort(key=lambda box: box.x0)
        return any(a.x1 - b.x0 > tolerance for a, b in zip(boxes, boxes[1:]))
    boxes.sort(key=lambda box: box.y0)
    return any(a.y1 - b.y0 > tolerance for a, b in zip(boxes, boxes[1:]))


def _missing_colorbars(fig):
    missing = []
    for ax in fig.axes:
        if getattr(ax, "_colorbar", None) is not None:
            continue
        mappables = []
        for image in ax.images:
            if image.get_visible() and image.get_array() is not None:
                mappables.append(image)
        for collection in ax.collections:
            try:
                if (
                    collection.get_visible()
                    and collection.get_array() is not None
                    and collection.get_cmap() is not None
                    and len(collection.get_array()) > 0
                ):
                    mappables.append(collection)
            except Exception:
                continue
        for mappable in mappables:
            linked = False
            for candidate in fig.axes:
                bar = getattr(candidate, "_colorbar", None)
                if bar is not None and getattr(bar, "mappable", None) is mappable:
                    linked = True
                    break
            if not linked:
                missing.append(type(ax).__name__)
                break
    return missing


def audit_figure(fig, *, journal=None, min_font=None, check_colorbar=True,
                 check_clip=True):
    """Audit a matplotlib figure for deterministic publication problems.

    Returns a list of two-element sequences holding a severity and message.
    Severity is ``INFO``, ``WARN`` or ``FAIL``. Checks cover missing glyphs,
    font sizes below the journal minimum, clipped non-tick text, overlapping
    tick labels, 3D axes, twin axes and continuous colour mappings that lack a
    linked colorbar.
    """
    from matplotlib.text import Text

    issues = []
    floor = None if min_font is None else float(min_font)
    if journal is not None:
        spec = journal_spec(journal)
        floor = spec["min_font_pt"] if floor is None else max(floor, spec["min_font_pt"])
    if floor is None:
        floor = 6.0

    glyphs = _glyph_messages(fig)
    if glyphs:
        sample = " | ".join(glyphs[:3])
        issues.append((
            "FAIL",
            f"missing glyphs detected; check CJK font availability and negative signs: {sample[:220]}",
        ))

    try:
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
    except Exception:
        renderer = fig.canvas.get_renderer()

    visible = _visible_texts(fig, Text)
    small = []
    for text in visible:
        artist = getattr(text, "artist", None)
        if text is getattr(artist, "title", None):
            continue
        size = _font_size(text)
        if 0.0 < size < floor - 1e-6:
            value = str(text.get_text()).strip().replace("\n", " ")
            if value:
                small.append(f"{value[:18]} · {size:.1f}pt")
    if small:
        issues.append((
            "FAIL",
            f"font size below the {floor:.1f}pt floor: {list(dict.fromkeys(small))[:6]}",
        ))

    if check_clip:
        width = float(fig.bbox.width)
        height = float(fig.bbox.height)
        tick_ids = set()
        for ax in fig.axes:
            for label in (
                *ax.get_xticklabels(), *ax.get_xticklabels(minor=True),
                *ax.get_yticklabels(), *ax.get_yticklabels(minor=True),
            ):
                tick_ids.add(id(label))
        clipped = []
        for text in visible:
            if id(text) in tick_ids or getattr(text, "_tbci_caption", False):
                continue
            try:
                box = text.get_window_extent(renderer)
            except Exception:
                continue
            if (
                box.x0 < -2.0 or box.y0 < -2.0
                or box.x1 > width + 2.0 or box.y1 > height + 2.0
            ):
                clipped.append(str(text.get_text()).strip().replace("\n", " ")[:24])
        if clipped:
            issues.append((
                "WARN",
                f"text may be clipped at the canvas edge: {list(dict.fromkeys(clipped))[:6]}",
            ))

    overlapping = 0
    for ax in fig.axes:
        try:
            if ax.get_subplotspec() is None:
                continue
        except Exception:
            continue
        if _ticklabels_overlap(ax.get_xticklabels(), renderer, "x", 1.0):
            overlapping += 1
        elif _ticklabels_overlap(ax.get_yticklabels(), renderer, "y", 1.0):
            overlapping += 1
    if overlapping:
        issues.append((
            "WARN",
            f"{overlapping} axes have overlapping tick labels; shorten or rotate labels",
        ))

    for ax in fig.axes:
        try:
            if str(getattr(ax, "name", "")).lower() == "3d":
                issues.append(("FAIL", "3D axes are not allowed in publication figures; use a 2D panel"))
        except Exception:
            continue
        try:
            twins = ax._twinned_axes.get_siblings(ax)
            if len(twins) > 1:
                issues.append((
                    "WARN",
                    "twin axes detected; confirm this is not a dual-y chart with incomparable scales",
                ))
                break
        except Exception:
            pass

    if check_colorbar:
        missing = _missing_colorbars(fig)
        if missing:
            issues.append((
                "FAIL",
                f"{len(missing)} continuous colour panels lack a linked colorbar",
            ))
    return issues


@contextmanager
def _render_context(palette=None, language=None):
    old_palette = theme.get_palette()
    old_language = theme.get_language()
    if palette is not None:
        theme.set_palette(palette)
    if language is not None:
        theme.set_language(language)
    try:
        yield
    finally:
        theme.set_palette(old_palette)
        theme.set_language(old_language)


def _normalise_formats(formats, journal):
    if formats is None:
        if journal is not None:
            spec = journal_spec(journal)
            formats = list(spec["vector_formats"]) + ["png"]
        else:
            formats = ["pdf", "svg", "png"]
    if isinstance(formats, str):
        formats = [formats]
    cleaned = []
    for item in formats:
        fmt = str(item).lower().lstrip(".")
        if fmt in _DISALLOWED_FORMATS:
            warnings.warn(
                f"skipping {fmt}: JPEG is lossy and unsuitable for data figures",
                RuntimeWarning,
            )
            continue
        if fmt not in _LOSSLESS_FORMATS:
            raise ValueError(
                f"unsupported figure format {item!r}; choose from {list(_LOSSLESS_FORMATS)}"
            )
        if fmt not in cleaned:
            cleaned.append(fmt)
    if not cleaned:
        raise ValueError("no lossless output format selected")
    return cleaned


def _strip_known_extension(basename):
    root, ext = os.path.splitext(str(basename))
    if ext.lower().lstrip(".") in _LOSSLESS_FORMATS + _DISALLOWED_FORMATS:
        return root
    return str(basename)


def _resolve_size(fig, journal, column, size_inches):
    explicit = size_inches is not None or column is not None
    if size_inches is not None:
        if len(size_inches) != 2:
            raise ValueError("size_inches must supply width and height")
        target = (float(size_inches[0]), float(size_inches[1]))
    elif column is not None:
        if journal is None:
            raise ValueError("column requires a journal preset")
        if column not in ("single", "double"):
            raise ValueError("column must be 'single' or 'double'")
        spec = journal_spec(journal)
        width = float(spec["single_in"] if column == "single" else spec["double_in"])
        current_w, current_h = [float(value) for value in fig.get_size_inches()]
        height = current_h * width / max(current_w, 1e-9)
        target = (width, height)
    else:
        target = tuple(float(value) for value in fig.get_size_inches())
    if explicit:
        fig.set_size_inches(*target)
    return target, explicit


def _grayscale_copy(png_path, gray_path):
    try:
        from PIL import Image
    except ImportError:
        warnings.warn("Pillow is unavailable; grayscale preview skipped", RuntimeWarning)
        return None
    Image.open(png_path).convert("L").save(gray_path)
    return gray_path


def export_figure(target, basename, *, formats=None, dpi=None, journal=None,
                  column=None, size_inches=None, grayscale_preview=False,
                  audit=True, strict=True, palette=None, language=None,
                  close=False, render_kwargs=None):
    """Export a panel or figure at final size with optional layout audit.

    ``target`` may be a :class:`~tbci.viz.base.Panel` or a matplotlib Figure.
    Vector output embeds fonts with ``fonttype=42``. When ``journal`` and
    ``column`` are supplied without ``size_inches``, the figure is resized to
    that journal column width preserving the original aspect ratio. Explicit
    final sizes disable tight bounding-box cropping so the saved dimensions stay
    exact; otherwise tight cropping keeps outside captions.
    """
    from .base import Panel

    owns_figure = isinstance(target, Panel)
    kwargs = dict(render_kwargs or {})
    spec = journal_spec(journal) if journal is not None else None
    chosen_dpi = int(dpi if dpi is not None else (spec["dpi"] if spec else 300))
    chosen_formats = _normalise_formats(formats, journal)
    with _render_context(palette=palette, language=language):
        if owns_figure:
            fig = target.to_png(None, **kwargs)
        else:
            fig = target
        try:
            size, explicit_size = _resolve_size(fig, journal, column, size_inches)
            issues = []
            if audit:
                issues = audit_figure(fig, journal=journal)
            verdict = audit_verdict(issues)
            if strict and verdict == "FAIL":
                detail = "; ".join(message for severity, message in issues if severity == "FAIL")
                raise RuntimeError(f"figure audit failed: {detail}")

            root = _strip_known_extension(basename)
            parent = os.path.dirname(os.path.abspath(root))
            if parent and not os.path.exists(parent):
                os.makedirs(parent, exist_ok=True)
            saved = []
            import matplotlib.pyplot as plt

            save_rc = {
                "pdf.fonttype": 42,
                "ps.fonttype": 42,
                "svg.fonttype": "none",
            }
            with plt.rc_context(save_rc):
                for fmt in chosen_formats:
                    path = f"{root}.{fmt}"
                    options = {}
                    if fmt in RASTER_FORMATS:
                        options["dpi"] = chosen_dpi
                    if explicit_size:
                        options["bbox_inches"] = None
                    else:
                        options["bbox_inches"] = "tight"
                        options["pad_inches"] = 0.05
                    if fmt == "svg":
                        with theme.svg_safe_font_weights(fig):
                            fig.savefig(path, format=fmt, facecolor=fig.get_facecolor(), **options)
                    else:
                        fig.savefig(path, format=fmt, facecolor=fig.get_facecolor(), **options)
                    if path not in saved:
                        saved.append(path)
                if grayscale_preview:
                    png_path = f"{root}.png"
                    if png_path not in saved:
                        fig.savefig(
                            png_path, format="png", dpi=chosen_dpi,
                            facecolor=fig.get_facecolor(),
                            bbox_inches=None if explicit_size else "tight",
                        )
                        saved.append(png_path)
                    gray_path = f"{root}_grayscale.png"
                    if _grayscale_copy(png_path, gray_path) is not None:
                        saved.append(gray_path)
            return ExportResult(
                paths=saved, issues=issues, verdict=verdict,
                size_inches=(float(size[0]), float(size[1])),
            )
        finally:
            if owns_figure or close:
                import matplotlib.pyplot as plt
                plt.close(fig)