"""Composite diagnostics plate for a fitted topic model.

The HTML output is designed as a compact academic figure plate: a single running
head, numbered figures on a tight grid, and one language for the entire document.
Static panels are embedded at print resolution; the interactive topic browser
keeps the same visual grammar.
"""

from __future__ import annotations

import base64
import html
import io
import string

from . import adapters
from . import theme
from .base import _require
from .capability import capabilities
from .content import ContentCovariate
from .correlation import TopicCorrelation
from .effect import EffectPlot
from .groups import PrevalenceHeatmap
from .health import TopicHealth
from .inspector import DocumentInspector
from .quality import CoherenceFrontier
from .temporal import TopicsOverTime
from .terms import TermBarchart, TopicSimilarity, term_topic_browser

_PANEL_META = {
    "effect": (
        "Covariate effects",
        "Point estimates with intervals; an interval excluding zero marks a stable sign",
        "协变量效应",
        "系数点估计与区间；区间不跨零表示方向稳定",
    ),
    "frontier": (
        "Topic quality frontier",
        "Coherence, exclusivity and prevalence; the upper right is preferred",
        "主题质量前沿",
        "一致性、排他性与流行率的联合视图，右上区域更优",
    ),
    "similarity": (
        "Topic similarity",
        "Full pairwise similarity under hierarchical leaf ordering",
        "主题相似度",
        "层次聚类排序后的全量成对主题相似度",
    ),
    "correlation": (
        "Topic correlation",
        "CLR-transformed correlation, free of composition closure artefacts",
        "主题相关结构",
        "CLR变换后的主题相关矩阵，避免比例闭合造成伪负相关",
    ),
    "content": (
        "Content wording contrast",
        "Within-topic word shifts across content groups",
        "内容措辞差异",
        "同一主题在各内容分组中的用词差异",
    ),
    "groups": (
        "Prevalence by group",
        "Mean topic share within each group with group size",
        "分组主题占比",
        "各分组内主题占比均值与组规模",
    ),
    "temporal": (
        "Topic trajectories",
        "Topic share over time with uncertainty ribbons or peaks",
        "主题时间轨迹",
        "各主题占比随时间的轨迹与不确定性区间",
    ),
    "document_map": (
        "Document map",
        "Two-dimensional document embedding coloured by leading topic",
        "文档地图",
        "文档嵌入的二维投影，按主导主题着色",
    ),
    "inspector": (
        "Document inspector",
        "Topic profile, word attribution and nearest neighbours of one document",
        "文档细读",
        "单篇文档的主题构成、词项归因与近邻文档",
    ),
    "health": (
        "Topic health",
        "Detection of weak and near-duplicate topics",
        "主题健康度",
        "低质量主题与近重复主题检测",
    ),
    "terms": (
        "Leading words",
        "Representative words of each topic beside corpus frequency",
        "主题词项",
        "各主题代表性词汇与语料频率对照",
    ),
}

# Twelve-column spans keep figures dense without shrinking the small panels.
_PANEL_SPAN = {
    "effect": 12,
    "temporal": 7,
    "groups": 5,
    "frontier": 6,
    "health": 6,
    "similarity": 6,
    "correlation": 6,
    "content": 6,
    "document_map": 6,
    "inspector": 12,
}

# Adjacent spans sum to twelve whenever possible so the grid never leaves a hole.
_HTML_ORDER = (
    "effect", "frontier", "health", "similarity", "correlation",
    "temporal", "groups", "content", "document_map", "inspector",
)

_CSS = string.Template("""
:root {
  --canvas: $canvas;
  --surface: $surface;
  --surface-alt: $surface_alt;
  --ink: $ink;
  --ink-soft: $ink_soft;
  --muted: $muted;
  --subtle: $subtle;
  --border: $border;
  --grid: $grid;
  --accent: $primary;
}
* { box-sizing: border-box; }
html { scroll-behavior: smooth; }
body {
  margin: 0;
  background: #f3f3f1;
  color: var(--ink);
  font-family: "Helvetica Neue", Helvetica, Arial, "Microsoft YaHei", "PingFang SC", "Noto Sans CJK SC", sans-serif;
  line-height: 1.48;
  -webkit-font-smoothing: antialiased;
}
.plate {
  max-width: 1400px;
  margin: 0 auto;
  padding: 30px 40px 38px;
  background: var(--surface);
  min-height: 100vh;
}
.running-head {
  text-align: center;
  padding-bottom: 14px;
  border-bottom: 1.5px solid var(--ink);
}
.running-head h1 {
  margin: 0;
  font-size: 30px;
  line-height: 1.25;
  font-weight: 700;
  letter-spacing: -.01em;
  text-align: center;
}
.running-meta {
  margin-top: 10px;
  font-family: ui-monospace, "Cascadia Mono", Consolas, monospace;
  font-size: 12px;
  color: var(--muted);
  text-align: center;
}
.toc {
  position: sticky;
  top: 0;
  z-index: 8;
  background: rgba(255,255,255,.96);
  border-bottom: 1px solid var(--border);
}
.toc-inner {
  max-width: 1400px;
  margin: 0 auto;
  padding: 8px 40px;
  display: flex;
  justify-content: center;
  gap: 18px;
  overflow-x: auto;
  scrollbar-width: none;
}
.toc-inner::-webkit-scrollbar { display: none; }
.toc a {
  flex: 0 0 auto;
  padding: 2px 0;
  text-decoration: none;
  font-size: 12.5px;
  color: var(--muted);
  border-bottom: 1px solid transparent;
}
.toc a:hover { color: var(--ink); border-bottom-color: var(--ink); }
.figure-grid {
  display: grid;
  grid-template-columns: repeat(12, minmax(0, 1fr));
  gap: 22px 26px;
  margin-top: 22px;
}
.fig {
  margin: 0;
  padding-top: 13px;
  border-top: 1px solid var(--border);
  scroll-margin-top: 44px;
  min-width: 0;
}
.fig.span-12 { grid-column: span 12; }
.fig.span-7 { grid-column: span 7; }
.fig.span-6 { grid-column: span 6; }
.fig.span-5 { grid-column: span 5; }
.fig-head {
  display: flex;
  align-items: baseline;
  justify-content: center;
  gap: 8px;
  margin-bottom: 4px;
}
.fig-no {
  font-family: ui-monospace, "Cascadia Mono", Consolas, monospace;
  font-size: 12.5px;
  color: var(--muted);
  white-space: nowrap;
}
.fig h2 {
  margin: 0;
  font-size: 17px;
  line-height: 1.3;
  font-weight: 700;
  letter-spacing: -.005em;
}
.fig-note {
  margin: 4px auto 11px auto;
  max-width: 78ch;
  font-size: 12.8px;
  line-height: 1.5;
  color: var(--muted);
  text-align: center;
}
.fig img {
  display: block;
  width: 100%;
  height: auto;
  cursor: zoom-in;
}
.chart {
  margin-top: 4px;
}
.chart-note {
  margin: 2px 0 0;
  font-size: 12px;
  color: var(--muted);
}
.skipped {
  margin-top: 14px;
  font-size: 12px;
  color: var(--muted);
}
.skipped ul { margin: 4px 0 0; padding-left: 20px; }
.footer {
  display: flex;
  justify-content: space-between;
  gap: 16px;
  margin-top: 24px;
  padding-top: 10px;
  border-top: 1px solid var(--border);
  font-size: 11.5px;
  color: var(--subtle);
}
.lightbox {
  position: fixed;
  inset: 0;
  z-index: 50;
  display: none;
  align-items: center;
  justify-content: center;
  flex-direction: column;
  gap: 10px;
  padding: 24px;
  background: rgba(12, 14, 16, .92);
}
.lightbox.open { display: flex; }
.lightbox img {
  max-width: 98vw;
  max-height: 88vh;
  background: #fff;
}
.lightbox-cap { color: #e7e7e7; font-size: 11.5px; }
.lightbox-close {
  position: absolute;
  top: 14px;
  right: 18px;
  border: 1px solid rgba(255,255,255,.4);
  background: transparent;
  color: #fff;
  padding: 4px 10px;
  font-size: 11px;
  cursor: pointer;
}
@media (max-width: 900px) {
  .plate { padding: 18px 16px 26px; }
  .toc-inner { padding: 6px 16px; }
  .running-head { flex-direction: column; gap: 3px; }
  .figure-grid { grid-template-columns: 1fr; gap: 14px; }
  .fig.span-5, .fig.span-6, .fig.span-7, .fig.span-12 { grid-column: 1 / -1; }
}
@media print {
  body { background: #fff; }
  .plate { max-width: none; padding: 0; }
  .toc, .lightbox { display: none !important; }
  .fig { break-inside: avoid; }
}
""")


def _meta(name):
    en_title, en_note, zh_title, zh_note = _PANEL_META.get(name, (name, "", name, ""))
    return theme.tr(en_title, zh_title), theme.tr(en_note, zh_note)


class Dashboard:
    def __init__(self, model, texts=None, *, corpus=None, formula=None, data=None,
                 X=None, groups=None, timestamps=None, doc_embeddings=None,
                 inspect_doc=None, topic=0, mode="prob", font=None,
                 title=theme.UNSET, subtitle=theme.UNSET, caption=theme.UNSET):
        self.model = model
        self.cap = capabilities(model)
        self.font = font
        self._style_title = title
        self._style_subtitle = subtitle
        self._style_caption = caption
        self.panels = {}
        #: ``{panel_name: reason}`` for panels that could not be built, so a skip
        #: is visible rather than indistinguishable from "not applicable".
        self.skipped = {}
        self._try("similarity", lambda: TopicSimilarity(model))
        self._try("terms", lambda: TermBarchart(model, topic=topic, mode=mode, texts=texts))
        self._try("health", lambda: TopicHealth(model))
        if texts is not None:
            self._try("frontier", lambda: CoherenceFrontier(model, texts))
        if (formula is not None and data is not None) or X is not None:
            self._try("effect", lambda: EffectPlot(
                model, corpus, formula=formula, data=data, X=X,
            ))
        if groups is not None:
            self._try("groups", lambda: PrevalenceHeatmap(model, groups))
        if timestamps is not None:
            self._try("temporal", lambda: TopicsOverTime(model, timestamps))
        self._try("correlation", lambda: TopicCorrelation(model))
        if self.cap.content_covariate:
            self._try("content", lambda: ContentCovariate(model, topic=topic))
        if doc_embeddings is not None:
            from .embedding_map import DocumentMap

            self._try("document_map", lambda: DocumentMap(model, doc_embeddings))
        if inspect_doc is not None and texts is not None:
            self._try("inspector", lambda: DocumentInspector(model, texts, doc=inspect_doc))

    def _try(self, name, build):
        try:
            panel = build()
            if self.font is not None:
                style = dict(getattr(panel, "_tbci_style", {}))
                style["font"] = self.font
                panel._tbci_style = style
            self.panels[name] = panel
        except Exception as exc:
            import warnings

            self.skipped[name] = f"{type(exc).__name__}: {exc}"
            warnings.warn(f"dashboard: skipped {name!r} panel ({self.skipped[name]})")

    def to_frame(self):
        """A dict of ``{panel_name: DataFrame}``."""
        return {name: panel.to_frame() for name, panel in self.panels.items()}

    def _order(self):
        seq = ("effect", "frontier", "similarity", "correlation", "content", "groups",
               "temporal", "document_map", "inspector", "health", "terms")
        return [name for name in seq if name in self.panels]

    def _png_bytes(self, panel, *, fmt="png"):
        plt = _require("matplotlib.pyplot", "viz")
        saved_style = getattr(panel, "_tbci_style", None)
        if saved_style is not None:
            panel._tbci_style = dict(saved_style, caption=None)
        try:
            fig = panel._figure()
        finally:
            if saved_style is not None:
                panel._tbci_style = saved_style
        try:
            buf = io.BytesIO()
            with panel._rc_context(plt):
                fig.savefig(
                    buf, format=fmt, dpi=200, bbox_inches="tight",
                    facecolor=fig.get_facecolor(),
                )
            return buf.getvalue()
        finally:
            plt.close(fig)

    def _pick(self, override, stored, default):
        value = stored if override is theme.UNSET else override
        return default if value is theme.UNSET else value

    def to_png(self, path: str | None = None, *, dpi: int = 220,
               title=theme.UNSET, subtitle=theme.UNSET, caption=theme.UNSET,
               font=theme.UNSET):
        """Compose static panels as real subfigures at vector fidelity."""
        plt = _require("matplotlib.pyplot", "viz")
        resolved_font = self.font if font is theme.UNSET else font
        panels = [self.panels[name] for name in self._order()]
        if not panels:
            panels = [self.panels[name] for name in sorted(self.panels)]
        heights = [panel._figsize()[1] for panel in panels]
        width = max(panel._figsize()[0] for panel in panels)
        resolved_title = self._pick(
            title, self._style_title,
            theme.tr("{model} topic model diagnostic plate",
                     "{model}主题模型诊断图版", model=self.cap.name),
        )
        resolved_subtitle = self._pick(
            subtitle, self._style_subtitle,
            theme.tr("{n} figure panels", "{n}个图面板", n=len(panels)),
        )
        resolved_caption = self._pick(
            caption, self._style_caption,
            theme.tr("Generated by tbci.viz; all panels share the to_frame data contract",
                     "由tbci.viz生成；全部图面板与to_frame数据一致"),
        )
        plt = _require("matplotlib.pyplot", "viz")
        existing = list(plt.rcParams.get("font.sans-serif", []))
        with plt.rc_context(theme.matplotlib_rc(resolved_font, existing=existing)):
            theme.apply_matplotlib(plt, font=resolved_font)
            t = theme.tokens()
            fig = plt.figure(
                figsize=(width, sum(heights) + 0.7), constrained_layout=True,
                facecolor=t["canvas"],
            )
            if resolved_title is not None and str(resolved_title).strip():
                show_subtitle = resolved_subtitle is not None and str(resolved_subtitle).strip()
                theme.figure_title(
                    fig, str(resolved_title),
                    str(resolved_subtitle) if show_subtitle else None,
                    fontsize=11.5,
                )
            subfigs = fig.subfigures(len(panels), 1, height_ratios=heights)
            if len(panels) == 1:
                subfigs = [subfigs]
            for subfig, panel in zip(subfigs, panels):
                subfig.set_facecolor(t["surface"])
                panel._draw(subfig)
            if resolved_caption is not None and str(resolved_caption).strip():
                theme.note_text(fig, str(resolved_caption))
            theme.apply_figure_font(fig, resolved_font)
            if path is not None:
                fig.savefig(
                    path, dpi=dpi, bbox_inches="tight", facecolor=fig.get_facecolor(),
                )
        return fig

    def _counts(self):
        k = n_docs = vocab = None
        try:
            theta = adapters.doc_topic(self.model)
            n_docs = len(theta)
            k = len(theta[0]) if n_docs else 0
        except Exception:
            pass
        try:
            vocabulary = getattr(self.model, "vocabulary", None)
            vocab = len(vocabulary) if vocabulary is not None else None
        except Exception:
            vocab = None
        return k, n_docs, vocab

    def _kpis(self):
        """Backward-compatible summary tuples; the academic plate prints a line."""
        k, n_docs, vocab = self._counts()
        return [
            (theme.tr("Topics K", "主题数K"), "-" if k is None else f"{int(k):,}",
             theme.tr("topic granularity", "模型的主题粒度")),
            (theme.tr("Documents N", "文档数N"), "-" if n_docs is None else f"{int(n_docs):,}",
             theme.tr("fitted documents", "参与拟合的文档")),
            (theme.tr("Vocabulary V", "词表规模V"), "-" if vocab is None else f"{int(vocab):,}",
             theme.tr("model vocabulary", "模型可见的词项")),
            (theme.tr("Panels", "可视化面板"), f"{len(self.panels):,}",
             theme.tr("figure panels", "图面板总数")),
        ]

    def _running_meta(self):
        k, n_docs, vocab = self._counts()
        parts = [self.cap.name]
        if k is not None:
            parts.append(f"K={int(k)}")
        if n_docs is not None:
            parts.append(f"N={int(n_docs):,}")
        if vocab is not None:
            parts.append(f"V={int(vocab):,}")
        parts.append(theme.tr("palette {name}", "配色{name}", name=theme.palette_label()))
        return " · ".join(parts)

    def to_html(self, path: str | None = None, *, title=theme.UNSET,
                mode="prob", n=10, subtitle=theme.UNSET,
                caption=theme.UNSET, font=theme.UNSET):
        """Write a self-contained HTML figure plate in the active language."""
        t = theme.tokens()
        resolved_font = self.font if font is theme.UNSET else font
        default_title = theme.tr(
            "{model} topic model diagnostic plate",
            "{model}主题模型诊断图版", model=self.cap.name,
        )
        resolved_title = self._pick(title, self._style_title, default_title)
        title_text = "" if resolved_title is None else str(resolved_title)
        if not title_text:
            resolved_subtitle = None
        else:
            resolved_subtitle = self._pick(
                subtitle, self._style_subtitle, self._running_meta(),
            )
        caption_override = caption if caption is not theme.UNSET else self._style_caption
        chart = term_topic_browser(
            self.model, n=n, mode=mode, show_header=False, font=resolved_font,
        )
        chart_html = chart.to_html(
            full_html=False, include_plotlyjs="inline",
            config={"responsive": True, "displaylogo": False},
        )
        order = self._order()
        card_order = [name for name in _HTML_ORDER
                      if name in self.panels and name != "terms"]
        card_order += [name for name in order
                       if name in self.panels and name != "terms"
                       and name not in card_order]
        overview_no = "图0" if theme.get_language() == "zh" else "Fig. 0"
        overview_title = theme.tr("Interactive topic browser", "交互式主题浏览")
        overview_note = theme.tr(
            "Hover to read similarity and word weights; switch topic while the matrix stays ordered",
            "悬停查看相似度与词项权重；切换主题时矩阵保持聚类顺序",
        )
        nav_items = [
            f'<a href="#overview">{html.escape(overview_title)}</a>'
        ]
        figures = []
        number = 0
        saved_panel_styles = {}
        if resolved_font is not None:
            for panel in self.panels.values():
                saved_panel_styles[panel] = dict(getattr(panel, "_tbci_style", {}))
                style = dict(saved_panel_styles[panel])
                style["font"] = resolved_font
                panel._tbci_style = style
        try:
            for name in card_order:
                panel = self.panels[name]
                heading, note = _meta(name)
                number += 1
                label = f"图{number}" if theme.get_language() == "zh" else f"Fig. {number}"
                nav_items.append(
                    f'<a href="#panel-{name}">{html.escape(heading)}</a>'
                )
                b64 = base64.b64encode(self._png_bytes(panel)).decode("ascii")
                span = _PANEL_SPAN.get(name, 6)
                figures.append(
                    f'<figure class="fig span-{span}" id="panel-{name}">'
                    f'<div class="fig-head"><span class="fig-no">{label}</span>'
                    f'<h2>{html.escape(heading)}</h2></div>'
                    f'<p class="fig-note">{html.escape(note)}</p>'
                    f'<img src="data:image/png;base64,{b64}" '
                    f'alt="{html.escape(heading)}" loading="lazy"></figure>'
                )
        finally:
            for panel, style in saved_panel_styles.items():
                panel._tbci_style = style
        skipped_html = ""
        if self.skipped:
            items = "".join(
                f"<li>{html.escape(name)} · {html.escape(reason)}</li>"
                for name, reason in self.skipped.items()
            )
            skipped_html = (
                f'<details class="skipped"><summary>{theme.tr("Omitted panels", "未纳入的面板")}</summary>'
                f"<ul>{items}</ul></details>"
            )
        css = _CSS.safe_substitute(
            {key: value for key, value in t.items() if isinstance(value, str)}
        )
        if resolved_font is not None:
            family = theme.plotly_font_family(resolved_font)
            css += (
                "\nbody, .plate, .running-head h1, .fig-head h2, .fig-note,"
                " .toc-inner a, .footer { font-family: %s; }" % family
            )
        lang_code = "zh-CN" if theme.get_language() == "zh" else "en"
        close_label = theme.tr("Close", "关闭")
        footer_left = theme.tr(
            "Generated by tbci.viz; all panels share the to_frame data contract",
            "由tbci.viz生成；全部图面板与to_frame数据一致",
        )
        footer_right = theme.tr(
            "Palette: {name}", "配色：{name}", name=theme.palette_label()
        )
        if caption_override is theme.UNSET:
            footer_html = "" if not title_text else (
                f"<footer class='footer'><span>{html.escape(footer_left)}</span>"
                f"<span>{html.escape(footer_right)}</span></footer>"
            )
        elif caption_override is None or not str(caption_override).strip():
            footer_html = ""
        else:
            footer_html = (
                f"<footer class='footer'><span>{html.escape(str(caption_override))}</span>"
                f"<span>{html.escape(footer_right)}</span></footer>"
            )
        header_parts = []
        if title_text:
            header_parts.append(f"<h1>{html.escape(title_text)}</h1>")
        if title_text and resolved_subtitle is not None and str(resolved_subtitle).strip():
            header_parts.append(
                f"<div class='running-meta'>{html.escape(str(resolved_subtitle))}</div>"
            )
        header_html = (
            f"<header class='running-head'>{''.join(header_parts)}</header>"
            if header_parts else ""
        )
        top_figures = (
            f'<figure class="fig span-12" id="overview">'
            f'<div class="fig-head"><span class="fig-no">{overview_no}</span>'
            f'<h2>{html.escape(overview_title)}</h2></div>'
            f'<p class="fig-note">{html.escape(overview_note)}</p>'
            f'<div class="chart">{chart_html}</div></figure>'
        )
        html_doc = (
            f"<!doctype html><html lang='{lang_code}'><head><meta charset='utf-8'>"
            "<meta name='viewport' content='width=device-width, initial-scale=1'>"
            f"<title>{html.escape(title_text)}</title><style>{css}</style></head><body>"
            "<div class='plate'>"
            f"{header_html}"
            f"<nav class='toc'><div class='toc-inner'>{''.join(nav_items)}</div></nav>"
            "<main>"
            f'<section class="figure-grid">{top_figures}{"".join(figures)}</section>'
            f"{skipped_html}"
            "</main>"
            f"{footer_html}"
            "</div>"
            "<div class='lightbox' id='lightbox' role='dialog' aria-modal='true'"
            f" aria-label='{html.escape(overview_title)}'>"
            f"<button type='button' class='lightbox-close' id='lightbox-close'>{html.escape(close_label)}</button>"
            "<img id='lightbox-img' alt=''>"
            "<div class='lightbox-cap' id='lightbox-cap'></div></div>"
            "<script>(function(){var box=document.getElementById('lightbox');"
            "var im=document.getElementById('lightbox-img');"
            "var cap=document.getElementById('lightbox-cap');"
            "var close=document.getElementById('lightbox-close');"
            "document.querySelectorAll('.fig img').forEach(function(el){"
            "el.addEventListener('click',function(){var fig=el.closest('.fig');"
            "var h=fig?fig.querySelector('h2'):null;"
            "im.src=el.currentSrc||el.src;im.alt=el.alt||'';"
            "cap.textContent=h?h.textContent:'';box.classList.add('open');"
            "document.body.style.overflow='hidden';});});"
            "function shut(){box.classList.remove('open');"
            "im.removeAttribute('src');"
            "document.body.style.overflow='';}"
            "close.addEventListener('click',shut);"
            "box.addEventListener('click',function(e){if(e.target===box)shut();});"
            "document.addEventListener('keydown',function(e){"
            "if(e.key==='Escape'&&box.classList.contains('open'))shut();});"
            "})();</script>"
            "</body></html>"
        )
        if path is not None:
            with open(path, "w", encoding="utf-8") as handle:
                handle.write(html_doc)
        return html_doc

    def __repr__(self):
        return f"Dashboard({self.cap.name}, panels={list(self.panels)})"


def dashboard(model, texts=None, **kwargs) -> Dashboard:
    """Assemble the applicable panels for a model into one figure plate."""
    return Dashboard(model, texts, **kwargs)