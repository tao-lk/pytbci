"""Shared visual language for tbci.viz.

Five palettes shared by the manuscript design system:

- ``dawn``    晨海朝曦, blue-to-orange diverging, the default
- ``autumn``  秋润流金, cool sequential with deep navy anchors
- ``ggstyle`` warm-to-cool editorial palette
- ``ocean``   teal-to-coral palette
- ``colorblind`` Okabe-Ito categorical colours with monotonic blue and RdBu bands

The module has no third-party imports until a renderer asks for a colormap or
Plotly scale, so importing ``tbci.viz`` stays cheap and the root package never
pulls matplotlib through this file.
"""

from __future__ import annotations

import re
from contextlib import contextmanager
from contextvars import ContextVar

_DEFAULT = "dawn"

_PALETTES = {
    "dawn": {
        "label": "晨海朝曦",
        "colors": [
            "#05357d", "#166cae", "#3eaad0", "#9ccee7",
            "#f4f9ff", "#f6d353", "#ffaa2c", "#f78b15",
        ],
        "seq": ["#f4f9ff", "#cfe6f4", "#9ccee7", "#3eaad0", "#166cae", "#05357d"],
        "div": ["#05357d", "#166cae", "#9ccee7", "#f4f9ff", "#f6d353", "#ffaa2c", "#f78b15"],
        # Categorical order puts saturated hues first and the near-white swatch
        # last, so low topic counts stay readable on white panels.
        "cats": [
            "#166cae", "#f78b15", "#3eaad0", "#f6d353",
            "#05357d", "#ffaa2c", "#9ccee7", "#d96d05",
        ],
        "roles": {
            "primary": "#166cae",
            "primary_deep": "#05357d",
            "primary_soft": "#e7f2fb",
            "accent": "#f78b15",
            "accent_deep": "#d96d05",
            "accent_soft": "#fff1dc",
            "secondary": "#3eaad0",
            "secondary_soft": "#e3f4fa",
            "ok": "#166cae",
            "dead": "#a9b8c8",
            "duplicate": "#c72d47",
            "neutral": "#8796a8",
            "neutral_soft": "#edf2f7",
            "zero": "#8fa0b2",
            "positive": "#166cae",
            "negative": "#f78b15",
        },
    },
    "autumn": {
        "label": "秋润流金",
        "colors": [
            "#05357d", "#166cae", "#3eaad0", "#9ccee7", "#6fbdb9", "#346c9a",
        ],
        "seq": ["#f4f9ff", "#d5e9f4", "#9ccee7", "#3eaad0", "#166cae", "#05357d"],
        "div": ["#05357d", "#166cae", "#9ccee7", "#f4f9ff", "#9fd8d3", "#346c9a"],
        "cats": [
            "#166cae", "#6fbdb9", "#05357d",
            "#3eaad0", "#346c9a", "#9ccee7",
        ],
        "roles": {
            "primary": "#166cae",
            "primary_deep": "#05357d",
            "primary_soft": "#e7f2fb",
            "accent": "#05357d",
            "accent_deep": "#03265c",
            "accent_soft": "#e2ecf8",
            "secondary": "#6fbdb9",
            "secondary_soft": "#e6f5f4",
            "ok": "#166cae",
            "dead": "#a9b8c8",
            "duplicate": "#c72d47",
            "neutral": "#8796a8",
            "neutral_soft": "#edf2f7",
            "zero": "#8fa0b2",
            "positive": "#166cae",
            "negative": "#346c9a",
        },
    },
    "ggstyle": {
        "label": "秋日编辑器",
        "colors": [
            "#c72d47", "#ee8a49", "#d7ebce", "#f8efb5", "#6fbdb9", "#346c9a",
        ],
        "seq": ["#fbf8ec", "#f8efb5", "#d7ebce", "#9ad7c2", "#53999d", "#346c9a", "#1f466f"],
        "div": ["#05357d", "#346c9a", "#9ad7c2", "#f8fbf8", "#f8efb5", "#ee8a49", "#c72d47"],
        "cats": [
            "#c72d47", "#346c9a", "#ee8a49",
            "#6fbdb9", "#d7ebce", "#f8efb5",
        ],
        "roles": {
            "primary": "#346c9a",
            "primary_deep": "#05357d",
            "primary_soft": "#e8f1f8",
            "accent": "#c72d47",
            "accent_deep": "#9f1e34",
            "accent_soft": "#fbe9ec",
            "secondary": "#6fbdb9",
            "secondary_soft": "#e8f5f3",
            "ok": "#346c9a",
            "dead": "#b7b0a4",
            "duplicate": "#c72d47",
            "neutral": "#8f9290",
            "neutral_soft": "#f0f3f2",
            "zero": "#9a9d9a",
            "positive": "#346c9a",
            "negative": "#c72d47",
        },
    },
    "ocean": {
        "label": "海洋清",
        "colors": [
            "#bfdfd2", "#53999d", "#f6b3a0", "#f1837b", "#eb687b", "#f2a7b7",
        ],
        "seq": ["#f4fbfa", "#ccebe3", "#bfdfd2", "#83c3c4", "#53999d", "#2c6b70"],
        "div": ["#2c6b70", "#53999d", "#bfdfd2", "#f7fbfb", "#f6b3a0", "#f1837b", "#eb687b"],
        "cats": [
            "#53999d", "#eb687b", "#bfdfd2",
            "#f1837b", "#f6b3a0", "#f2a7b7",
        ],
        "roles": {
            "primary": "#53999d",
            "primary_deep": "#2c6b70",
            "primary_soft": "#e6f5f3",
            "accent": "#eb687b",
            "accent_deep": "#c4485d",
            "accent_soft": "#fdebef",
            "secondary": "#f1837b",
            "secondary_soft": "#fdf0ee",
            "ok": "#53999d",
            "dead": "#a9bcbb",
            "duplicate": "#eb687b",
            "neutral": "#879b9d",
            "neutral_soft": "#eef4f4",
            "zero": "#8ea3a5",
            "positive": "#53999d",
            "negative": "#eb687b",
        },
    },
    "colorblind": {
        "label": "色觉友好",
        "colors": [
            "#0072b2", "#d55e00", "#009e73", "#e69f00",
            "#56b4e9", "#cc79a7", "#f0e442", "#000000",
        ],
        "seq": ["#f7fbff", "#deebf7", "#c6dbef", "#9ecae1", "#6baed6", "#4292c6", "#2171b5"],
        "div": ["#2166ac", "#67a9cf", "#d1e5f0", "#f7f7f7", "#fddbc7", "#ef8a62", "#b2182b"],
        "cats": [
            "#0072b2", "#d55e00", "#009e73", "#e69f00",
            "#56b4e9", "#cc79a7", "#f0e442", "#000000",
        ],
        "roles": {
            "primary": "#0072b2",
            "primary_deep": "#004c78",
            "primary_soft": "#e3f1f9",
            "accent": "#d55e00",
            "accent_deep": "#9e4500",
            "accent_soft": "#fceee2",
            "secondary": "#009e73",
            "secondary_soft": "#e0f5ee",
            "ok": "#0072b2",
            "dead": "#a6a6a6",
            "duplicate": "#d55e00",
            "neutral": "#8a8a8a",
            "neutral_soft": "#f0f0f0",
            "zero": "#8c8c8c",
            "positive": "#0072b2",
            "negative": "#d55e00",
        },
    },
}

_BASE_TOKENS = {
    "canvas": "#ffffff",
    "surface": "#ffffff",
    "surface_alt": "#f7f7f5",
    "ink": "#141414",
    "ink_soft": "#2e2e2e",
    "muted": "#5c5c5c",
    "subtle": "#8a8a8a",
    "grid": "#e7e7e7",
    "grid_soft": "#f1f1f1",
    "border": "#bdbdbd",
    "shadow": "#000000",
}

_current = _DEFAULT
_cmap_cache = {}
_lang = "en"
_LANGS = ("en", "zh")

#: Sentinel distinguishing an omitted style argument from an explicit ``None``.
UNSET = object()
_STYLE = ContextVar("tbci_viz_style", default=None)


def push_style(font=UNSET, title=UNSET, subtitle=UNSET, caption=UNSET):
    """Activate per-panel text overrides for the duration of one render."""
    state = {
        "font": font,
        "title": title,
        "subtitle": subtitle,
        "caption": caption,
        "main_title_drawn": False,
    }
    return _STYLE.set(state)


def pop_style(token):
    """Restore the previous panel style after a render finishes."""
    _STYLE.reset(token)


def active_style():
    """Return the active panel style state or ``None``."""
    return _STYLE.get()


def _resolve_heading(default_title, default_subtitle, *, consume=True):
    state = _STYLE.get()
    if state is None or not consume:
        return default_title, default_subtitle
    if state["main_title_drawn"]:
        return default_title, default_subtitle
    state["main_title_drawn"] = True
    title = default_title if state["title"] is UNSET else state["title"]
    subtitle = default_subtitle if state["subtitle"] is UNSET else state["subtitle"]
    if title is None or not str(title).strip():
        # An explicit empty title removes the complete heading block so no
        # reserved title or subtitle strip remains above the plotting area.
        return None, None
    title = str(title)
    if subtitle is None or not str(subtitle).strip():
        return title, None
    return title, str(subtitle)


def available_languages():
    """Language codes accepted by :func:`set_language`."""
    return list(_LANGS)


def get_language():
    """The active visualization language, ``en`` or ``zh``."""
    return _lang


def set_language(lang):
    """Set one language for every panel, Plotly view and dashboard.

    All user-visible text is rendered in the active language at draw time, so a
    single call keeps a whole document consistently Chinese or English.
    """
    global _lang
    key = str(lang).strip().lower()
    aliases = {"english": "en", "en-us": "en", "chinese": "zh", "zh-cn": "zh", "中文": "zh"}
    key = aliases.get(key, key)
    if key not in _LANGS:
        raise ValueError(
            f"unknown language {lang!r}; choose from {available_languages()}"
        )
    _lang = key
    return key


def tr(en, zh, **fmt):
    """Pick the active-language string and fill format fields."""
    text = zh if _lang == "zh" else en
    return text.format(**fmt) if fmt else text


def available_palettes():
    """Names accepted by :func:`set_palette`, in design order."""
    return list(_PALETTES)


_PALETTE_EN = {
    "dawn": "Morning Sea",
    "autumn": "Autumn Gold",
    "ggstyle": "Autumn Editor",
    "ocean": "Ocean Clear",
    "colorblind": "Colour-blind Safe",
}


def palette_label(name=None):
    """Human-readable palette name in the active language."""
    key = _current if name is None else str(name).lower()
    if key not in _PALETTES:
        raise ValueError(
            f"unknown palette {key!r}; choose from {available_palettes()}"
        )
    if _lang == "zh":
        return _PALETTES[key]["label"]
    return _PALETTE_EN.get(key, key)


def palette(name=None):
    """The resolved design tokens for ``name`` or the active palette.

    Returns a fresh dict so callers cannot mutate the registry.
    """
    key = _current if name is None else str(name).lower()
    if key not in _PALETTES:
        raise ValueError(
            f"unknown palette {key!r}; choose from {available_palettes()}"
        )
    entry = _PALETTES[key]
    out = dict(_BASE_TOKENS)
    out.update(entry["roles"])
    out["name"] = key
    out["label"] = entry["label"]
    out["sequence"] = list(entry["colors"])
    out["categorical"] = list(entry.get("cats", entry["colors"]))
    return out


def get_palette():
    """The name of the active palette."""
    return _current


def set_palette(name):
    """Switch the active palette for every subsequent render.

    Panels read tokens at draw time, so already-built panel objects pick up the
    new palette the next time they render. Call this before saving figures.
    """
    global _current
    key = str(name).lower()
    if key not in _PALETTES:
        raise ValueError(
            f"unknown palette {key!r}; choose from {available_palettes()}"
        )
    _current = key
    return key


def tokens():
    """The active palette's resolved tokens."""
    return palette(_current)


def _hex_to_rgb01(color):
    value = str(color).lstrip("#")
    return tuple(int(value[i:i + 2], 16) / 255.0 for i in (0, 2, 4))


def _rgb01_to_hex(rgb):
    channels = [int(round(max(0.0, min(1.0, value)) * 255.0)) for value in rgb]
    return "#%02x%02x%02x" % tuple(channels)


def _srgb_to_lab(rgb):
    linear = [
        value / 12.92 if value <= 0.04045 else ((value + 0.055) / 1.055) ** 2.4
        for value in rgb
    ]
    x = (0.4124564 * linear[0] + 0.3575761 * linear[1] + 0.1804375 * linear[2]) / 0.95047
    y = (0.2126729 * linear[0] + 0.7151522 * linear[1] + 0.0721750 * linear[2]) / 1.00000
    z = (0.0193339 * linear[0] + 0.1191920 * linear[1] + 0.9503041 * linear[2]) / 1.08883
    eps = 0.008856
    kappa = 903.3

    def f(value):
        return value ** (1.0 / 3.0) if value > eps else (kappa * value + 16.0) / 116.0

    fx, fy, fz = f(x), f(y), f(z)
    return (116.0 * fy - 16.0, 500.0 * (fx - fy), 200.0 * (fy - fz))


def _lab_distance(first, second):
    return sum((a - b) ** 2 for a, b in zip(first, second)) ** 0.5


def _extended_categorical(base, n):
    import colorsys

    base = list(base)
    selected = []
    selected_lab = []
    for color in base:
        if _relative_luminance(color) > 0.82:
            continue
        lab = _srgb_to_lab(_hex_to_rgb01(color))
        if not selected_lab or min(_lab_distance(lab, other) for other in selected_lab) >= 18.0:
            selected.append(color)
            selected_lab.append(lab)
        if len(selected) >= n:
            return selected[:n]
    candidates = []
    seen = set(selected)
    for step in range(48):
        hue = step / 48.0
        for lightness in (0.42, 0.50, 0.58, 0.66):
            for saturation in (0.30, 0.40, 0.50):
                rgb = colorsys.hls_to_rgb(hue, lightness, saturation)
                hex_color = _rgb01_to_hex(rgb)
                if hex_color in seen or _relative_luminance(hex_color) > 0.78:
                    continue
                seen.add(hex_color)
                candidates.append(hex_color)
    for color in base:
        rgb = _hex_to_rgb01(color)
        hue, lightness, saturation = colorsys.rgb_to_hls(*rgb)
        for delta in (-0.10, 0.10):
            shifted = colorsys.hls_to_rgb(
                (hue + delta) % 1.0, max(0.34, min(0.66, lightness)),
                max(0.34, min(0.52, saturation * 0.8)),
            )
            hex_color = _rgb01_to_hex(shifted)
            if hex_color in seen or _relative_luminance(hex_color) > 0.76:
                continue
            seen.add(hex_color)
            candidates.append(hex_color)
    candidate_labs = [_srgb_to_lab(_hex_to_rgb01(color)) for color in candidates]
    while len(selected) < n and candidates:
        best_index = 0
        best_score = -1.0
        for index, lab in enumerate(candidate_labs):
            nearest = min(
                (_lab_distance(lab, other) for other in selected_lab),
                default=_lab_distance(lab, (50.0, 0.0, 0.0)),
            )
            if nearest > best_score:
                best_score = nearest
                best_index = index
        selected.append(candidates.pop(best_index))
        selected_lab.append(candidate_labs.pop(best_index))
    return selected[:n]


def topic_colors(n=None, name=None):
    """Categorical colors for topics, extending the palette for large K.

    Small topic counts keep the palette's declared categorical order. Once a
    figure needs more colors than the palette defines, additional colors are
    chosen by maximum perceptual distance so adjacent topics stay separable.
    """
    colors = list(palette(name)["categorical"])
    if n is None:
        return colors
    n = int(n)
    if n <= len(colors):
        return colors[:n]
    extended = _extended_categorical(colors, n)
    while len(extended) < n:
        extended.append(colors[len(extended) % len(colors)])
    return extended


def topic_color(topic, n=None, name=None):
    """One categorical color keyed by topic index."""
    colors = topic_colors(n, name) if n is not None else palette(name)["categorical"]
    return colors[int(topic) % len(colors)]


def is_default_topic_label(topic, label):
    """True when a model only exposes the auto-generated ``topic_<i>`` name.

    Titles then show just the topic number instead of repeating ``0 · topic_0``.
    """
    value = str("" if label is None else label).strip().lower()
    topic = int(topic)
    return value in ("", f"topic_{topic}", f"topic{topic}", f"topic {topic}")


def seq_colors(name=None):
    entry = _PALETTES[_current if name is None else str(name).lower()]
    return list(entry["seq"])


def div_colors(name=None):
    entry = _PALETTES[_current if name is None else str(name).lower()]
    return list(entry["div"])


def seq_cmap(name=None):
    """A registered matplotlib sequential colormap for the active palette."""
    key = _current if name is None else str(name).lower()
    cache_key = (key, "seq")
    if cache_key in _cmap_cache:
        return _cmap_cache[cache_key]
    from matplotlib.colors import LinearSegmentedColormap

    cmap = LinearSegmentedColormap.from_list(
        f"tbci_{key}_seq", seq_colors(key), N=256
    )
    _register_cmap(cmap, f"tbci_{key}_seq")
    _cmap_cache[cache_key] = cmap
    return cmap


def div_cmap(name=None):
    """A registered matplotlib diverging colormap centered on near-white."""
    key = _current if name is None else str(name).lower()
    cache_key = (key, "div")
    if cache_key in _cmap_cache:
        return _cmap_cache[cache_key]
    from matplotlib.colors import LinearSegmentedColormap

    cmap = LinearSegmentedColormap.from_list(
        f"tbci_{key}_div", div_colors(key), N=256
    )
    _register_cmap(cmap, f"tbci_{key}_div")
    _cmap_cache[cache_key] = cmap
    return cmap


def _register_cmap(cmap, name):
    try:
        import matplotlib as mpl

        if name not in mpl.colormaps:
            mpl.colormaps.register(cmap, name=name)
    except Exception:
        pass


def plotly_scale(kind="seq", name=None):
    """A Plotly colorscale list matching the active palette."""
    colors = seq_colors(name) if kind == "seq" else div_colors(name)
    last = max(len(colors) - 1, 1)
    return [[i / last, color] for i, color in enumerate(colors)]


def _relative_luminance(hex_color):
    value = str(hex_color).lstrip("#")
    channels = []
    for i in range(0, 6, 2):
        c = int(value[i:i + 2], 16) / 255.0
        channels.append(c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4)
    return 0.2126 * channels[0] + 0.7152 * channels[1] + 0.0722 * channels[2]


def readable_ink(background, *, dark=None, light="#ffffff"):
    """Pick dark or white text for a filled cell."""
    t = tokens()
    dark = dark or t["ink"]
    return light if _relative_luminance(background) < 0.46 else dark


# ---------------------------------------------------------------------------
# matplotlib styling


_CJK_FONTS = [
    "Microsoft YaHei", "PingFang SC", "Hiragino Sans GB", "Noto Sans CJK SC",
    "Noto Sans SC", "Source Han Sans SC", "WenQuanYi Micro Hei",
    "WenQuanYi Zen Hei", "SimHei", "Heiti SC", "Arial Unicode MS",
]
_INSTALLED_FONTS = None


def _installed_font_names():
    global _INSTALLED_FONTS
    if _INSTALLED_FONTS is None:
        from matplotlib import font_manager

        _INSTALLED_FONTS = {font.name for font in font_manager.fontManager.ttflist}
    return _INSTALLED_FONTS


def _custom_font_chain(font):
    if font is None:
        return []
    if isinstance(font, str):
        values = [font]
    else:
        values = [str(item) for item in font]
    return [value.strip() for value in values if value and value.strip()]


def resolve_font(font=None):
    """Resolve a user font into a fallback-safe matplotlib family list."""
    installed = _installed_font_names()
    cjk = [name for name in _CJK_FONTS if name in installed]
    custom = _custom_font_chain(font)
    merged = []
    for name in custom + cjk + ["DejaVu Sans", "Arial"]:
        if name not in merged:
            merged.append(name)
    return merged


def matplotlib_rc(font=None, *, existing=None):
    """Build the complete rcParams mapping for the active visual language."""
    t = tokens()
    installed = _installed_font_names()
    cjk = [name for name in _CJK_FONTS if name in installed]
    custom = _custom_font_chain(font)
    merged = []
    for name in custom + cjk + list(existing or []) + ["DejaVu Sans", "Arial"]:
        if name not in merged:
            merged.append(name)
    return {
        "font.family": "sans-serif",
        "font.sans-serif": merged,
        # DejaVu Mono lacks CJK glyphs; the trailing CJK faces let matplotlib
        # fall back per glyph so Chinese tokens render as text, not tofu boxes.
        "font.monospace": (["DejaVu Sans Mono", "Consolas", "Courier New"] + cjk),
        "axes.unicode_minus": False,
        "figure.facecolor": t["surface"],
        "savefig.facecolor": t["surface"],
        "savefig.edgecolor": t["surface"],
        "axes.facecolor": t["surface"],
        "axes.edgecolor": t["border"],
        "axes.linewidth": 0.8,
        "axes.labelcolor": t["ink_soft"],
        "axes.labelsize": 11.0,
        "axes.labelpad": 6,
        "axes.titlesize": 13.5,
        "axes.titleweight": 600,
        "axes.titlecolor": t["ink"],
        "xtick.color": t["muted"],
        "ytick.color": t["muted"],
        "xtick.labelsize": 10.0,
        "ytick.labelsize": 10.0,
        "xtick.major.size": 0,
        "ytick.major.size": 0,
        "xtick.major.pad": 5,
        "ytick.major.pad": 5,
        "text.color": t["ink"],
        "legend.frameon": False,
        "legend.fontsize": 10.0,
        "legend.title_fontsize": 10.0,
        "legend.handlelength": 1.1,
        "lines.solid_capstyle": "butt",
        "lines.linewidth": 1.45,
        "patch.linewidth": 0.0,
        "figure.dpi": 200,
        "savefig.dpi": 300,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        "figure.constrained_layout.h_pad": 0.08,
        "figure.constrained_layout.w_pad": 0.08,
        "figure.constrained_layout.hspace": 0.06,
        "figure.constrained_layout.wspace": 0.06,
    }


def apply_matplotlib(plt, font=None):
    """Install fonts and a quiet technical style on the pyplot rcParams."""
    existing = list(plt.rcParams.get("font.sans-serif", []))
    plt.rcParams.update(matplotlib_rc(font, existing=existing))


def apply_figure_font(fig, font=None):
    """Stamp the resolved font on every text artist already present in a figure."""
    family = resolve_font(font)
    try:
        from matplotlib.text import Text
    except Exception:
        return fig
    for text in fig.findobj(Text):
        text.set_fontfamily(family)
    for ax in fig.axes:
        for labels in (ax.get_xticklabels(), ax.get_yticklabels()):
            for label in labels:
                label.set_fontfamily(family)
        if ax.title is not None:
            ax.title.set_fontfamily(family)
    return fig


@contextmanager
def svg_safe_font_weights(fig):
    """Temporarily replace numeric font weights with SVG-safe weight names."""
    try:
        from matplotlib.text import Text
    except Exception:
        yield fig
        return
    names = {
        100: "ultralight", 200: "light", 300: "light", 400: "normal",
        500: "medium", 600: "semibold", 700: "bold", 800: "heavy", 900: "black",
    }
    saved = []
    for text in fig.findobj(Text):
        try:
            weight = text.get_fontweight()
        except Exception:
            continue
        numeric = None
        if isinstance(weight, (int, float)):
            numeric = int(round(float(weight)))
        elif isinstance(weight, str) and weight.strip().isdigit():
            numeric = int(weight.strip())
        if numeric is None:
            continue
        saved.append((text, weight))
        text.set_fontweight(names.get(numeric, "normal"))
    try:
        yield fig
    finally:
        for text, weight in saved:
            text.set_fontweight(weight)


def plotly_font_family(font=None):
    """CSS font-family chain for Plotly figures."""
    custom = _custom_font_chain(font)
    base = ["Helvetica Neue", "Helvetica", "Arial"] + _CJK_FONTS + ["sans-serif"]
    merged = []
    for name in custom + base:
        if name not in merged:
            merged.append(name)
    return ", ".join("'%s'" % name if " " in name else name for name in merged)


def style_axes(ax, *, grid="y", spines=("top", "right"), facecolor=None):
    """Apply the quiet axes frame used across panels."""
    t = tokens()
    if facecolor is not None:
        ax.set_facecolor(facecolor)
    for name in spines:
        if name in ax.spines:
            ax.spines[name].set_visible(False)
    for name in ("left", "bottom"):
        if name in ax.spines:
            ax.spines[name].set_color(t["border"])
            ax.spines[name].set_linewidth(0.7)
    ax.tick_params(colors=t["muted"], labelsize=10.0, length=0, pad=5)
    if grid:
        ax.grid(True, axis=grid, color=t["grid"], lw=0.65, alpha=1.0, zorder=0)
    else:
        ax.grid(False)
    ax.set_axisbelow(True)
    return ax


def header_reserve_in(fontsize=16.0, subtitle=True):
    """Vertical space in inches occupied by the figure header and its gap."""
    title_h = max(float(fontsize), 16.0) * 1.32 / 72.0
    if not subtitle:
        return 0.12 + title_h + 0.14
    sub_h = 11.0 * 1.35 / 72.0
    return 0.12 + title_h + 0.12 + sub_h + 0.14


def left_title(ax, title, subtitle=None, *, pad=None, fontsize=14.5):
    """Centered bold title with an optional subtitle beneath it."""
    t = tokens()
    title, subtitle = _resolve_heading(title, subtitle)
    if not title:
        ax.set_title("")
        return
    fontsize = max(float(fontsize), 14.5)
    if subtitle:
        # Offset the subtitle in points so its gap to the title is independent
        # of the axes height; the title pad leaves room for both lines.
        subtitle_in = 8.5
        sub_h = 10.4 * 1.32
        min_pad = subtitle_in + sub_h + 9.0
        resolved = max(float(pad), min_pad) if pad is not None else min_pad
        ax.set_title(
            title, loc="center", fontsize=fontsize, fontweight=700,
            color=t["ink"], pad=resolved,
        )
        ax.annotate(
            subtitle, xy=(0.5, 1.0), xycoords="axes fraction",
            xytext=(0.0, subtitle_in), textcoords="offset points",
            ha="center", va="bottom", fontsize=10.4, color=t["muted"],
            annotation_clip=False,
        )
    else:
        ax.set_title(
            title, loc="center", fontsize=fontsize, fontweight=700,
            color=t["ink"], pad=(pad if pad is not None else 10),
        )


def figure_title(fig, title, subtitle=None, *, fontsize=16.0):
    """Centered figure header with an optional subtitle beneath it."""
    t = tokens()
    title, subtitle = _resolve_heading(title, subtitle)
    if not title:
        return
    fontsize = max(float(fontsize), 16.0)
    height = float(fig.get_size_inches()[1])
    if height <= 0:
        height = 4.5
    title_h = fontsize * 1.32 / 72.0
    title_top = 1.0 - 0.12 / height
    fig.suptitle(
        title, x=0.5, y=title_top, ha="center", va="top",
        fontsize=fontsize, fontweight=700, color=t["ink"],
    )
    if subtitle:
        sub_h = 11.0 * 1.35 / 72.0
        sub_top = 1.0 - (0.12 + title_h + 0.12) / height
        fig.text(
            0.5, sub_top, subtitle, ha="center", va="top",
            fontsize=11.0, color=t["muted"],
        )
    try:
        engine = fig.get_layout_engine()
        if engine is None or not hasattr(engine, "get"):
            return
        params = engine.get()
        if "rect" not in params or not hasattr(engine, "set"):
            return
        reserve = max(header_reserve_in(fontsize, subtitle=bool(subtitle)) / height, 0.03)
        rect = params.get("rect") or (0.0, 0.0, 1.0, 1.0)
        bottom = rect[1]
        top = rect[1] + rect[3] - reserve
        if top - bottom > 0.5:
            engine.set(rect=(rect[0], bottom, rect[2], top - bottom))
    except Exception:
        # Layout engines differ across matplotlib releases; the header still draws.
        pass


def _resolve_caption(text):
    state = _STYLE.get()
    if state is not None:
        if state["caption"] is not UNSET:
            text = state["caption"]
        elif state["title"] is None or (
            state["title"] is not UNSET and not str(state["title"]).strip()
        ):
            # Without a title the complete heading and default footnote block
            # collapses; a caller-supplied caption still renders.
            return None
    if text is None or not str(text).strip():
        return None
    return str(text)


def _display_width(text):
    """Approximate rendered width in CJK character units."""
    width = 0.0
    for char in str(text):
        width += 1.0 if ord(char) > 127 else 0.55
    return width


_DISPLAY_TOKEN_RE = re.compile(
    r"\s+|[\u2e80-\u9fff\uf900-\ufaff\u3000-\u303f\uff00-\uffef]|"
    r"[^\s\u2e80-\u9fff\uf900-\ufaff\u3000-\u303f\uff00-\uffef]+"
)
_CLOSING_PUNCT = ",.;:!?)]}，。；：！？）"


def _wrap_display_text(text, max_units):
    """Wrap mixed CJK/Latin prose by estimated rendered width.

    Latin words stay intact and only break at whitespace; CJK text may break
    between characters, and closing punctuation stays with the preceding text.
    """
    raw = str(text)
    if max_units <= 0 or _display_width(raw) <= max_units:
        return raw
    pieces = []
    line = []
    units = 0.0

    def flush():
        nonlocal line, units
        piece = "".join(line).rstrip()
        if piece:
            pieces.append(piece)
        line = []
        units = 0.0

    for token in _DISPLAY_TOKEN_RE.findall(raw):
        if token.isspace():
            if line and not line[-1].isspace():
                line.append(" ")
                units += 0.55
            continue
        step = _display_width(token)
        closing = token[0] in _CLOSING_PUNCT
        if line and units + step > max_units and not closing:
            flush()
        if not line and step > max_units:
            for char in token:
                char_step = _display_width(char)
                if line and units + char_step > max_units:
                    flush()
                line.append(char)
                units += char_step
            continue
        line.append(token)
        units += step
    flush()
    return "\n".join(pieces)


def note_text(fig, text, *, y=-0.01, fontsize=9.2):
    """Quiet footnote at the bottom of a figure."""
    t = tokens()
    resolved = _resolve_caption(text)
    fig._tbci_caption_drawn = True
    if resolved is None:
        return
    fig._tbci_caption_text = resolved
    width_in = float(fig.get_size_inches()[0])
    max_units = max(18.0, width_in * 72.0 / max(float(fontsize), 1.0) * 0.92)
    wrapped = _wrap_display_text(resolved, max_units)
    artist = fig.text(0.012, y, wrapped, ha="left", va="top", fontsize=fontsize,
                      color=t["muted"])
    artist._tbci_caption = True
    return artist


def style_colorbar(cbar, label=None, *, label_size=10.0):
    t = tokens()
    if label:
        cbar.set_label(label, fontsize=label_size, color=t["muted"], labelpad=8)
    cbar.outline.set_visible(False)
    cbar.ax.tick_params(labelsize=9.2, colors=t["muted"], length=0, pad=4)
    return cbar


def auto_legend(ax, *args, **kwargs):
    """Place a legend in the quietest empty region of the axes.

    Matplotlib's ``loc="best"`` scores whole artists as rectangles, which can
    put a legend beside a curved line even when the line crosses it. This
    samples rendered data points, bars and in-axes notes, then anchors the
    legend top-left at the grid position covering the least ink.
    """
    import numpy as np

    original = dict(kwargs)
    original_loc = original.pop("loc", "best")
    kwargs.pop("loc", None)
    kwargs.pop("bbox_to_anchor", None)
    try:
        legend = ax.legend(
            *args, loc="upper left", bbox_to_anchor=(0.98, 0.98), **kwargs,
        )
        fig = ax.figure
        if fig.get_layout_engine() is not None:
            fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        axes_box = ax.get_window_extent(renderer)
        legend_box = legend.get_window_extent(renderer)
        if axes_box.width <= 1 or axes_box.height <= 1:
            return legend
        legend_w = min(legend_box.width / axes_box.width, 0.92)
        legend_h = min(legend_box.height / axes_box.height, 0.92)
        inverse = ax.transAxes.inverted()

        def to_axes(points):
            arr = np.asarray(points, dtype=np.float64).reshape(-1, 2)
            if arr.size == 0:
                return arr
            frac = inverse.transform(arr)
            keep = (
                np.all(np.isfinite(frac), axis=1)
                & (frac[:, 0] >= 0.0) & (frac[:, 0] <= 1.0)
                & (frac[:, 1] >= 0.0) & (frac[:, 1] <= 1.0)
            )
            return frac[keep]

        groups = []
        line_points = []
        reference_points = []
        for line in ax.lines:
            if not line.get_visible():
                continue
            x = np.asarray(line.get_xdata(True), dtype=np.float64)
            y = np.asarray(line.get_ydata(True), dtype=np.float64)
            if x.size == 0 or y.size == 0 or x.size != y.size:
                continue
            finite = np.isfinite(x) & np.isfinite(y)
            x, y = x[finite], y[finite]
            if x.size == 0:
                continue
            display = ax.transData.transform(np.column_stack([x, y]))
            constant = bool(np.ptp(x) == 0 or np.ptp(y) == 0)
            target = reference_points if constant else line_points
            if x.size == 1 or line.get_linestyle() in ("None", "", "none"):
                target.append(display)
                continue
            pieces = []
            for index in range(x.size - 1):
                start, stop = display[index], display[index + 1]
                span = float(np.hypot(*(stop - start)))
                count = int(min(max(span / 5.0, 2.0), 36.0))
                t = np.linspace(0.0, 1.0, count)[:, None]
                pieces.append(start * (1.0 - t) + stop * t)
            target.extend(pieces)
        if line_points:
            groups.append((to_axes(np.vstack(line_points)), 1.0))
        if reference_points:
            groups.append((to_axes(np.vstack(reference_points)), 0.12))

        from matplotlib.collections import PathCollection

        scatter_points = []
        for collection in ax.collections:
            if isinstance(collection, PathCollection) and collection.get_visible():
                offsets = collection.get_offsets()
                if offsets is not None and len(offsets):
                    scatter_points.append(ax.transData.transform(np.asarray(offsets, dtype=np.float64)))
        if scatter_points:
            groups.append((to_axes(np.vstack(scatter_points)), 1.0))

        bar_points = []
        for patch in ax.patches:
            if not patch.get_visible() or patch.get_zorder() <= 1:
                continue
            path = patch.get_path()
            if path is None:
                continue
            display_path = path.transformed(patch.get_transform())
            box = display_path.get_extents()
            if box.width <= 0 or box.height <= 0:
                continue
            xs = np.linspace(box.x0, box.x1, 16)
            ys = np.linspace(box.y0, box.y1, 16)
            grid = np.array([[px, py] for px in xs for py in ys])
            inside = display_path.contains_points(grid)
            if inside.any():
                bar_points.append(grid[inside])
        if bar_points:
            groups.append((to_axes(np.vstack(bar_points)), 1.0))

        note_points = []
        for text in ax.texts:
            if not text.get_visible() or not text.get_text().strip():
                continue
            box = text.get_window_extent(renderer)
            if box.width <= 0 or box.height <= 0:
                continue
            if box.x1 < axes_box.x0 or box.x0 > axes_box.x1:
                continue
            if box.y1 < axes_box.y0 or box.y0 > axes_box.y1:
                continue
            note_points.append(np.array([
                [box.x0, box.y0], [box.x1, box.y1], [box.x0, box.y1],
                [box.x1, box.y0], [(box.x0 + box.x1) / 2.0, (box.y0 + box.y1) / 2.0],
            ]))
        if note_points:
            groups.append((to_axes(np.vstack(note_points)), 4.0))

        all_points = [group for group, _weight in groups if group.size]
        weights = [weight for group, weight in groups if group.size]
        if not all_points:
            legend.set_bbox_to_anchor((0.98 - legend_w, 0.98), transform=ax.transAxes)
            return legend
        points = np.vstack(all_points)
        point_weights = np.concatenate([
            np.full(len(group), weight, dtype=np.float64)
            for group, weight in zip(all_points, weights)
        ])
        x_high = max(0.02, 0.98 - legend_w)
        y_low = min(0.98, 0.02 + legend_h)
        xs = np.linspace(0.02, x_high, 15)
        ys = np.linspace(y_low, 0.98, 15)
        best_score = None
        best_anchor = (0.98 - legend_w, 0.98)
        for anchor_y in ys[::-1]:
            bottom = anchor_y - legend_h
            in_y = (points[:, 1] >= bottom) & (points[:, 1] <= anchor_y)
            if not in_y.any():
                rows = np.zeros(len(xs))
            else:
                px = points[in_y, 0][None, :]
                pw = point_weights[in_y][None, :]
                inside = (px >= xs[:, None]) & (px <= (xs + legend_w)[:, None])
                rows = (inside * pw).sum(axis=1)
            for index, anchor_x in enumerate(xs):
                # Tiny preference for upper-right keeps ties conventional.
                score = float(rows[index]) + 0.01 * (x_high - anchor_x) + 0.01 * (0.98 - anchor_y)
                if best_score is None or score < best_score:
                    best_score = score
                    best_anchor = (float(anchor_x), float(anchor_y))
        legend.set_bbox_to_anchor(best_anchor, transform=ax.transAxes)
        return legend
    except Exception:
        try:
            legend.remove()
        except Exception:
            pass
        fallback = dict(kwargs)
        fallback["loc"] = original_loc if original_loc not in (None, "best") else "best"
        return ax.legend(*args, **fallback)


def _plotly_text_width(text, size, bold=False):
    """Estimate rendered pixel width without depending on a font engine."""
    total = 0.0
    for ch in str(text):
        code = ord(ch)
        if code >= 0x2E80:
            total += size * (1.0 if bold else 0.98)
        elif ch in "ilI.,:;|!'` ":
            total += size * 0.30
        elif ch in "mwMW@#%&":
            total += size * 0.88
        elif ch.isupper():
            total += size * (0.68 if bold else 0.62)
        else:
            total += size * (0.58 if bold else 0.53)
    return total


def _wrap_plotly_segment(text, max_px, size, bold):
    import re

    tokens = re.findall(r"[A-Za-z0-9_@#%&.\-+/]+|\s+|.", text)
    lines = []
    current = ""
    for token in tokens:
        if token.isspace():
            if current:
                current += " "
            continue
        candidate = current + token
        if current.strip() and _plotly_text_width(candidate, size, bold) > max_px:
            lines.append(current.strip())
            current = token
        else:
            current = candidate
    if current.strip():
        lines.append(current.strip())
    return lines or [str(text).strip()]


def plotly_text_lines(text, max_px, size, bold=False):
    """Break a Plotly title or subtitle into lines that fit the figure width."""
    raw = str(text).strip()
    if not raw or "<" in raw or ">" in raw:
        return [raw] if raw else []
    lines = []
    current = ""
    for part in [item.strip() for item in raw.split(" · ")]:
        if not part:
            continue
        chunks = _wrap_plotly_segment(part, max_px, size, bold)
        for index, chunk in enumerate(chunks):
            if index == 0 and current:
                candidate = current + " · " + chunk
                if _plotly_text_width(candidate, size, bold) <= max_px:
                    current = candidate
                    continue
                lines.append(current)
                current = chunk
            elif current:
                lines.append(current)
                current = chunk
            else:
                current = chunk
    if current:
        lines.append(current)
    return lines or [raw]


def plotly_layout(fig, *, title=None, height=None, width=None, showlegend=True,
                  margin=None, subtitle=None, caption=None, font=None):
    """Apply the academic plate style to a Plotly figure in place."""
    t = tokens()
    state = _STYLE.get()
    if state is not None:
        if title is not None and not state["main_title_drawn"]:
            state["main_title_drawn"] = True
            if state["title"] is not UNSET:
                title = state["title"]
            if state["subtitle"] is not UNSET:
                subtitle = state["subtitle"]
        if state["caption"] is not UNSET:
            caption = state["caption"]
        if font is None and state["font"] is not UNSET:
            font = state["font"]
    if title is not None and not str(title).strip():
        title = None
        subtitle = None
    if title is None:
        subtitle = None
    elif subtitle is not None and not str(subtitle).strip():
        subtitle = None
    resolved_margin = dict(margin or dict(
        l=64, r=22, t=84 if (title and subtitle) else (62 if title else 34), b=54,
    ))
    if width is not None:
        available = int(width) - int(resolved_margin.get("l", 64)) - int(resolved_margin.get("r", 22)) - 36
        wrap_px = max(240, min(available, 640))
    else:
        wrap_px = 420
    title_lines = plotly_text_lines(title, wrap_px, 19, True) if title else []
    subtitle_lines = plotly_text_lines(subtitle, wrap_px, 12, False) if subtitle else []
    title_text = ""
    if title_lines:
        title_text = (
            f"<span style='font-size:19px;font-weight:700;color:{t['ink']}'>"
            + "<br>".join(title_lines) + "</span>"
        )
    if title_lines and subtitle_lines:
        title_text += (
            f"<br><span style='font-size:12px;font-weight:400;color:{t['muted']}'>"
            + "<br>".join(subtitle_lines) + "</span>"
        )
    if title is not None:
        header = 10 + 26 * max(len(title_lines), 1) + 14
        if subtitle_lines:
            header += 5 + 17 * len(subtitle_lines)
        if showlegend:
            header += 30
        resolved_margin["t"] = max(int(resolved_margin.get("t", 0)), int(header))
    axis = dict(
        showgrid=True, gridcolor=t["grid"], gridwidth=0.8,
        zeroline=False,
        showline=True, linecolor=t["border"], linewidth=0.8,
        mirror=False, ticks="outside", ticklen=4, tickcolor=t["border"],
        tickfont=dict(size=11.5, color=t["muted"]),
        title_font=dict(size=12.5, color=t["ink_soft"]),
        automargin=True,
    )
    if title is None:
        resolved_margin["t"] = min(resolved_margin.get("t", 34), 34)
    if caption is not None and str(caption).strip():
        resolved_margin["b"] = max(resolved_margin.get("b", 54), 88)
    layout = dict(
        template="plotly_white",
        paper_bgcolor=t["surface"],
        plot_bgcolor=t["surface"],
        font=dict(
            family=plotly_font_family(font),
            size=12.5, color=t["ink"],
        ),
        colorway=topic_colors(max(len(t["sequence"]), 16)),
        title=dict(
            text=title_text, x=0.5, xanchor="center", y=0.98, yanchor="top",
            font=dict(size=19, color=t["ink"]),
        ),
        legend=dict(
            bgcolor="rgba(255,255,255,0.9)", bordercolor=t["border"], borderwidth=0,
            font=dict(size=11, color=t["ink_soft"]),
            orientation="h", yanchor="bottom", y=1.01, xanchor="right", x=1.0,
        ),
        xaxis=axis,
        yaxis=axis,
        hoverlabel=dict(
            bgcolor="#ffffff", bordercolor=t["border"],
            font=dict(color=t["ink"], size=11.5),
        ),
        showlegend=showlegend,
        margin=resolved_margin,
    )
    if height is not None:
        layout["height"] = height
    if width is not None:
        layout["width"] = width
    fig.update_layout(**layout)
    if caption is not None and str(caption).strip():
        add_plotly_caption(fig, caption)
    return fig


def add_plotly_caption(fig, text, *, y=-0.145):
    """Attach a footnote below a Plotly panel and reserve bottom margin."""
    if text is None or not str(text).strip():
        return fig
    t = tokens()
    try:
        current = fig.layout.margin.b
        bottom = max(int(current) if current is not None else 54, 88)
    except Exception:
        bottom = 88
    fig.update_layout(margin=dict(b=bottom))
    fig.add_annotation(
        x=0.0, y=y, xref="paper", yref="paper",
        text=str(text), showarrow=False, xanchor="left", yanchor="top",
        align="left", font=dict(size=10.8, color=t["muted"]),
    )
    return fig