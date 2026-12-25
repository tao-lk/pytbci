"""Shared visual language for tbci.viz.

Four palettes carried over from the manuscript design system:

- ``dawn``    晨海朝曦, blue-to-orange diverging, the default
- ``autumn``  秋润流金, cool sequential with deep navy anchors
- ``ggstyle`` warm-to-cool editorial palette
- ``ocean``   teal-to-coral palette

The module has no third-party imports until a renderer asks for a colormap or
Plotly scale, so importing ``tbci.viz`` stays cheap and the root package never
pulls matplotlib through this file.
"""

from __future__ import annotations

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


def topic_colors(n=None, name=None):
    """Categorical colors for topics, cycling through the palette's topic order.

    Each palette declares a ``cats`` order that puts saturated hues first and
    near-white swatches last, so a two- or three-topic model never maps a topic
    onto a tint that disappears on a white panel.
    """
    colors = list(palette(name)["categorical"])
    if n is None:
        return colors
    if n <= len(colors):
        return colors[:n]
    return [colors[i % len(colors)] for i in range(n)]


def topic_color(topic, n=None, name=None):
    """One categorical color keyed by topic index."""
    colors = palette(name)["categorical"]
    if n is not None and n <= len(colors):
        return colors[int(topic) % int(n)]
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


def apply_matplotlib(plt):
    """Install fonts and a quiet technical style on the pyplot rcParams."""
    from matplotlib import font_manager

    t = tokens()
    cjk = [
        "Microsoft YaHei", "PingFang SC", "Hiragino Sans GB", "Noto Sans CJK SC",
        "Noto Sans SC", "Source Han Sans SC", "WenQuanYi Micro Hei",
        "WenQuanYi Zen Hei", "SimHei", "Heiti SC", "Arial Unicode MS",
    ]
    installed = {font.name for font in font_manager.fontManager.ttflist}
    chosen = [name for name in cjk if name in installed]
    existing = list(plt.rcParams.get("font.sans-serif", []))
    merged = chosen + [name for name in existing if name not in chosen]
    for fallback in ("DejaVu Sans", "Arial"):
        if fallback not in merged:
            merged.append(fallback)
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": merged,
        # DejaVu Mono lacks CJK glyphs; the trailing CJK faces let matplotlib
        # fall back per glyph so Chinese tokens render as text, not tofu boxes.
        "font.monospace": ["DejaVu Sans Mono", "Consolas", "Courier New"] + chosen,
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
    })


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


def left_title(ax, title, subtitle=None, *, pad=None, fontsize=14.5):
    """Centered bold title with an optional subtitle beneath it.

    The function keeps its historical name so existing panels remain compatible.
    """
    t = tokens()
    fontsize = max(float(fontsize), 14.5)
    ax.set_title(
        title, loc="center", fontsize=fontsize, fontweight=700,
        color=t["ink"], pad=(pad if pad is not None else (27 if subtitle else 10)),
    )
    if subtitle:
        ax.text(
            0.5, 1.02, subtitle, transform=ax.transAxes, ha="center", va="bottom",
            fontsize=10.4, color=t["muted"], clip_on=False,
        )


def figure_title(fig, title, subtitle=None, *, fontsize=16.0):
    """Centered figure header with an optional subtitle beneath it."""
    t = tokens()
    fontsize = max(float(fontsize), 16.0)
    fig.suptitle(
        title, x=0.5, y=0.995, ha="center", va="top",
        fontsize=fontsize, fontweight=700, color=t["ink"],
    )
    if subtitle:
        fig.text(
            0.5, 0.948, subtitle, ha="center", va="top",
            fontsize=11.0, color=t["muted"],
        )
    try:
        engine = fig.get_layout_engine()
        if engine is None or not hasattr(engine, "get"):
            return
        params = engine.get()
        if "rect" not in params or not hasattr(engine, "set"):
            return
        height = float(fig.get_size_inches()[1])
        if height <= 0:
            return
        reserve = max((0.78 if subtitle else 0.52) / height, 0.03)
        rect = params.get("rect") or (0.0, 0.0, 1.0, 1.0)
        bottom = rect[1]
        top = rect[1] + rect[3] - reserve
        if top - bottom > 0.5:
            engine.set(rect=(rect[0], bottom, rect[2], top - bottom))
    except Exception:
        # Layout engines differ across matplotlib releases; the header still draws.
        pass


def note_text(fig, text, *, y=-0.01, fontsize=9.2):
    """Quiet footnote at the bottom of a figure."""
    t = tokens()
    fig.text(0.012, y, text, ha="left", va="top", fontsize=fontsize,
             color=t["muted"])


def style_colorbar(cbar, label=None, *, label_size=10.0):
    t = tokens()
    if label:
        cbar.set_label(label, fontsize=label_size, color=t["muted"], labelpad=8)
    cbar.outline.set_visible(False)
    cbar.ax.tick_params(labelsize=9.2, colors=t["muted"], length=0, pad=4)
    return cbar


def plotly_layout(fig, *, title=None, height=None, width=None, showlegend=True,
                  margin=None, subtitle=None):
    """Apply the academic plate style to a Plotly figure in place."""
    t = tokens()
    title_text = title
    if title and subtitle:
        title_text = (
            f"<span style='font-size:19px;font-weight:700;color:{t['ink']}'>{title}</span>"
            f"<br><span style='font-size:12px;font-weight:400;color:{t['muted']}'>{subtitle}</span>"
        )
    axis = dict(
        showgrid=True, gridcolor=t["grid"], gridwidth=0.8,
        zeroline=False,
        showline=True, linecolor=t["border"], linewidth=0.8,
        mirror=False, ticks="outside", ticklen=4, tickcolor=t["border"],
        tickfont=dict(size=11.5, color=t["muted"]),
        title_font=dict(size=12.5, color=t["ink_soft"]),
        automargin=True,
    )
    layout = dict(
        template="plotly_white",
        paper_bgcolor=t["surface"],
        plot_bgcolor=t["surface"],
        font=dict(
            family="'Helvetica Neue', Helvetica, Arial, 'Microsoft YaHei', 'PingFang SC', 'Noto Sans CJK SC', sans-serif",
            size=12.5, color=t["ink"],
        ),
        colorway=t["sequence"],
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
        margin=margin or dict(l=64, r=22, t=84 if (title and subtitle) else 62, b=54),
    )
    if height is not None:
        layout["height"] = height
    if width is not None:
        layout["width"] = width
    fig.update_layout(**layout)
    return fig