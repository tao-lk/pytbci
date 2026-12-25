"""Composite diagnostics dashboard for a fitted topic model.

It introspects the capability descriptor and assembles the applicable panels:
topic similarity and leading words always, health and correlation when the model
supports them, and the context panels whose inputs are supplied. ``.to_png()``
stacks the static panels as a vector figure; ``.to_html()`` writes one
self-contained report with an interactive term browser and styled static cards.
"""

from __future__ import annotations

import base64
import html
import io
import string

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
    "effect": ("协变量效应", "每个主题的比例如何随协变量变化，同时标出区间与估计可靠性"),
    "frontier": ("主题质量前沿", "一致性、排他性与主题占比的联合视图，右上区域更优"),
    "similarity": ("主题相似度", "层次聚类排序后的全量成对主题相似度矩阵"),
    "correlation": ("主题相关结构", "CLR变换后的主题相关矩阵，避免比例闭合造成的伪负相关"),
    "content": ("内容协变量措辞", "同一主题在各内容分组中的用词差异"),
    "groups": ("分组主题占比", "各分组内主题占比的均值与组规模"),
    "temporal": ("主题随时间变化", "各主题占比随时间的轨迹与不确定性区间"),
    "document_map": ("文档地图", "文档嵌入的二维投影，按主导主题着色"),
    "inspector": ("文档细读", "单篇文档的主题构成、词项归因与近邻文档"),
    "health": ("主题健康度", "低质量主题与近重复主题的检测"),
    "terms": ("主题词项", "各主题代表性词汇与语料频率对照"),
}

_WIDE_PANELS = {"effect", "temporal", "document_map", "inspector", "content", "groups"}

_HTML_ORDER = (
    "effect", "frontier", "similarity", "correlation", "health",
    "groups", "temporal", "content", "document_map", "inspector",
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
  --primary: $primary;
  --primary-deep: $primary_deep;
  --primary-soft: $primary_soft;
  --accent: $accent;
  --accent-soft: $accent_soft;
  --shadow: $shadow;
}
* { box-sizing: border-box; }
html { scroll-behavior: smooth; }
body {
  margin: 0;
  background: var(--canvas);
  color: var(--ink);
  font-family: "Segoe UI", "Microsoft YaHei", "PingFang SC", "Noto Sans CJK SC", Arial, sans-serif;
  line-height: 1.55;
  -webkit-font-smoothing: antialiased;
}
a { color: inherit; }
.hero {
  padding: 44px 0 62px;
  color: #ffffff;
  background:
    radial-gradient(900px 380px at 88% -18%, rgba(255,255,255,.16), transparent 62%),
    radial-gradient(620px 300px at 6% 120%, rgba(255,255,255,.07), transparent 70%),
    linear-gradient(132deg, var(--primary-deep) 0%, var(--primary) 100%);
}
.hero-inner {
  max-width: 1240px;
  margin: 0 auto;
  padding: 0 28px;
  display: grid;
  grid-template-columns: minmax(0, 1.55fr) minmax(270px, .8fr);
  gap: 36px;
  align-items: center;
}
.kicker {
  font-size: 11px;
  letter-spacing: .18em;
  text-transform: uppercase;
  opacity: .76;
  margin-bottom: 12px;
}
.hero h1 {
  margin: 0;
  font-size: 34px;
  line-height: 1.22;
  font-weight: 650;
  letter-spacing: -.025em;
}
.hero-lead {
  margin: 14px 0 0;
  max-width: 720px;
  color: rgba(255,255,255,.8);
  font-size: 13.5px;
}
.hero-meta {
  display: flex;
  flex-wrap: wrap;
  gap: 9px;
  margin-top: 22px;
}
.pill {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  padding: 5px 11px;
  border-radius: 999px;
  font-size: 12px;
  color: rgba(255,255,255,.92);
  background: rgba(255,255,255,.12);
  border: 1px solid rgba(255,255,255,.18);
  backdrop-filter: blur(6px);
}
.palette-panel {
  padding: 18px 19px;
  border-radius: 18px;
  background: rgba(255,255,255,.1);
  border: 1px solid rgba(255,255,255,.18);
  backdrop-filter: blur(10px);
}
.palette-title {
  font-size: 11px;
  letter-spacing: .12em;
  text-transform: uppercase;
  opacity: .7;
  margin-bottom: 10px;
}
.palette-row {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 10px;
  padding: 7px 8px;
  margin: 2px -8px;
  border-radius: 10px;
  font-size: 12px;
  color: rgba(255,255,255,.72);
}
.palette-row.active {
  color: #ffffff;
  background: rgba(255,255,255,.14);
}
.palette-dots { display: inline-flex; gap: 4px; }
.palette-dot {
  width: 11px;
  height: 11px;
  border-radius: 50%;
  border: 1px solid rgba(255,255,255,.38);
}
.toc {
  position: sticky;
  top: 0;
  z-index: 8;
  background: rgba(255,255,255,.9);
  border-bottom: 1px solid var(--border);
  backdrop-filter: blur(14px);
}
.toc-inner {
  max-width: 1240px;
  margin: 0 auto;
  padding: 10px 28px;
  display: flex;
  gap: 6px;
  overflow-x: auto;
}
.toc a {
  flex: 0 0 auto;
  padding: 6px 11px;
  border-radius: 999px;
  text-decoration: none;
  font-size: 12.2px;
  color: var(--muted);
  transition: background .15s ease, color .15s ease;
}
.toc a:hover { background: var(--primary-soft); color: var(--primary); }
.page {
  max-width: 1240px;
  margin: 26px auto 44px;
  padding: 0 28px;
  position: relative;
  z-index: 2;
}
.kpi-grid {
  display: grid;
  grid-template-columns: repeat(4, minmax(0, 1fr));
  gap: 16px;
}
.kpi {
  position: relative;
  overflow: hidden;
  padding: 17px 19px 16px;
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 16px;
  box-shadow: 0 12px 34px rgba(15, 36, 56, .07);
}
.kpi::before {
  content: "";
  position: absolute;
  left: 0;
  top: 0;
  right: 0;
  height: 3px;
  background: linear-gradient(90deg, var(--primary), var(--accent));
}
.kpi-label {
  font-size: 11.5px;
  color: var(--muted);
  letter-spacing: .04em;
}
.kpi-value {
  margin-top: 4px;
  font-size: 27px;
  line-height: 1.15;
  font-weight: 680;
  letter-spacing: -.035em;
  color: var(--ink);
  font-variant-numeric: tabular-nums;
}
.kpi-note {
  margin-top: 4px;
  font-size: 11px;
  color: var(--subtle);
}
.section-head {
  display: flex;
  align-items: flex-end;
  justify-content: space-between;
  gap: 16px;
  margin: 34px 0 14px;
}
.section-head h2 {
  margin: 0;
  font-size: 20px;
  font-weight: 650;
  letter-spacing: -.02em;
}
.section-head p {
  margin: 5px 0 0;
  font-size: 12.6px;
  color: var(--muted);
}
.grid {
  display: grid;
  grid-template-columns: repeat(2, minmax(0, 1fr));
  gap: 20px;
  align-items: stretch;
  grid-auto-flow: dense;
}
.card {
  display: flex;
  flex-direction: column;
  height: 100%;
  scroll-margin-top: 66px;
  overflow: hidden;
  padding: 20px 20px 18px;
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 16px;
  box-shadow: 0 8px 26px rgba(15, 36, 56, .055);
  transition: box-shadow .18s ease, transform .18s ease;
}
.card:hover {
  box-shadow: 0 14px 36px rgba(15, 36, 56, .09);
}
.card.wide { grid-column: 1 / -1; }
.card-head {
  display: flex;
  align-items: flex-start;
  gap: 12px;
  margin-bottom: 15px;
}
.card-index {
  flex: 0 0 auto;
  min-width: 29px;
  padding: 4px 7px;
  text-align: center;
  font-family: ui-monospace, "Cascadia Mono", Consolas, monospace;
  font-size: 10.5px;
  font-weight: 700;
  letter-spacing: .04em;
  color: var(--primary);
  background: var(--primary-soft);
  border-radius: 8px;
}
.card h3 {
  margin: 0;
  font-size: 16px;
  font-weight: 650;
  letter-spacing: -.01em;
}
.card-desc {
  margin: 3px 0 0;
  font-size: 12.4px;
  color: var(--muted);
}
.figure {
  flex: 1;
  display: flex;
  align-items: center;
  justify-content: center;
  margin: 0;
  padding: 7px;
  border-radius: 12px;
  background: linear-gradient(180deg, var(--surface), var(--surface-alt));
  border: 1px solid var(--border);
}
.figure img {
  display: block;
  width: 100%;
  height: auto;
  border-radius: 9px;
  cursor: zoom-in;
  transition: transform .18s ease;
}
.figure img:hover { transform: scale(1.008); }
.lightbox {
  position: fixed;
  inset: 0;
  z-index: 100;
  display: none;
  align-items: center;
  justify-content: center;
  padding: 28px;
  background: rgba(7, 18, 32, .78);
  backdrop-filter: blur(8px);
}
.lightbox.open { display: flex; }
.lightbox img {
  max-width: 94vw;
  max-height: 86vh;
  border-radius: 12px;
  background: #ffffff;
  box-shadow: 0 24px 70px rgba(0, 0, 0, .35);
}
.lightbox-close {
  position: absolute;
  top: 20px;
  right: 24px;
  padding: 8px 14px;
  border-radius: 999px;
  border: 1px solid rgba(255, 255, 255, .28);
  background: rgba(255, 255, 255, .12);
  color: #ffffff;
  font: inherit;
  font-size: 12.5px;
  cursor: pointer;
}
.lightbox-close:hover { background: rgba(255, 255, 255, .22); }
.lightbox-cap {
  position: absolute;
  left: 50%;
  bottom: 18px;
  transform: translateX(-50%);
  max-width: 80vw;
  color: rgba(255, 255, 255, .86);
  font-size: 12px;
  letter-spacing: .01em;
}
.chart {
  margin: 0;
  padding: 4px 6px 2px;
  border: 1px solid var(--border);
  border-radius: 12px;
  background: var(--surface-alt);
  overflow-x: auto;
}
.chart .js-plotly-plot { width: 100% !important; }
.chart .plot-container { width: 100% !important; }
.chart-note {
  margin: 10px 2px 0;
  font-size: 11.8px;
  color: var(--muted);
}
.skipped {
  margin-top: 24px;
  padding: 14px 18px;
  border: 1px dashed var(--border);
  border-radius: 14px;
  background: var(--surface-alt);
  color: var(--muted);
  font-size: 12.5px;
}
.skipped summary { cursor: pointer; font-weight: 600; color: var(--ink-soft); }
.skipped ul { margin: 10px 0 0; padding-left: 18px; }
.skipped li { margin: 4px 0; }
.footer {
  max-width: 1240px;
  margin: 0 auto 36px;
  padding: 18px 28px 0;
  border-top: 1px solid var(--border);
  color: var(--subtle);
  font-size: 11.5px;
  display: flex;
  justify-content: space-between;
  gap: 12px;
  flex-wrap: wrap;
}
@media (max-width: 920px) {
  .hero-inner { grid-template-columns: 1fr; gap: 22px; }
  .kpi-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
  .grid { grid-template-columns: 1fr; }
  .hero h1 { font-size: 27px; }
  .page { padding: 0 16px; margin-top: 20px; }
  .toc-inner, .footer { padding-left: 16px; padding-right: 16px; }
}
@media print {
  body { background: #ffffff; }
  .toc { display: none; }
  .lightbox { display: none !important; }
  .card { break-inside: avoid; box-shadow: none; }
}
""")


class Dashboard:
    def __init__(self, model, texts=None, *, corpus=None, formula=None, data=None,
                 X=None, groups=None, timestamps=None, doc_embeddings=None,
                 inspect_doc=None, topic=0, mode="prob"):
        self.model = model
        self.cap = capabilities(model)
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
            self.panels[name] = build()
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
        fig = panel._figure()
        try:
            buf = io.BytesIO()
            fig.savefig(
                buf, format=fmt, dpi=150, bbox_inches="tight",
                facecolor=fig.get_facecolor(),
            )
            return buf.getvalue()
        finally:
            plt.close(fig)

    def to_png(self, path: str | None = None, *, dpi: int = 150):
        """Compose static panels as real subfigures at vector fidelity."""
        plt = _require("matplotlib.pyplot", "viz")
        theme.apply_matplotlib(plt)
        t = theme.tokens()
        panels = [self.panels[name] for name in self._order()]
        if not panels:
            panels = [self.panels[name] for name in sorted(self.panels)]
        heights = [panel._figsize()[1] for panel in panels]
        width = max(panel._figsize()[0] for panel in panels)
        fig = plt.figure(
            figsize=(width, sum(heights) + 0.8), constrained_layout=True,
            facecolor=t["canvas"],
        )
        theme.figure_title(
            fig, f"{self.cap.name}主题模型诊断总览",
            f"{len(panels)}个面板 · 配色{t['label']}",
            fontsize=12.0,
        )
        subfigs = fig.subfigures(len(panels), 1, height_ratios=heights)
        if len(panels) == 1:
            subfigs = [subfigs]
        for subfig, panel in zip(subfigs, panels):
            subfig.set_facecolor(t["surface"])
            panel._draw(subfig)
        if path is not None:
            fig.savefig(
                path, dpi=dpi, bbox_inches="tight", facecolor=fig.get_facecolor(),
            )
        return fig

    def _kpis(self):
        k = n_docs = vocab = None
        try:
            theta = self.model.doc_topic
            n_docs = len(theta)
            k = len(theta[0]) if n_docs else 0
        except Exception:
            pass
        try:
            vocabulary = getattr(self.model, "vocabulary", None)
            vocab = len(vocabulary) if vocabulary is not None else None
        except Exception:
            vocab = None
        return [
            ("主题数K", "暂无" if k is None else f"{int(k):,}", "模型的主题粒度"),
            ("文档数N", "暂无" if n_docs is None else f"{int(n_docs):,}", "参与拟合的文档"),
            ("词表规模V", "暂无" if vocab is None else f"{int(vocab):,}", "模型可见的词项"),
            ("可视化面板", f"{len(self.panels):,}", "静态视图与交互视图合计"),
        ]

    def _palette_rows(self):
        t = theme.tokens()
        rows = []
        for name in theme.available_palettes():
            info = theme.palette(name)
            dots = "".join(
                f'<span class="palette-dot" style="background:{color}"></span>'
                for color in info["sequence"]
            )
            active = " active" if name == t["name"] else ""
            rows.append(
                f'<div class="palette-row{active}">'
                f'<span>{html.escape(info["label"])}</span>'
                f'<span class="palette-dots">{dots}</span></div>'
            )
        return "".join(rows)

    def to_html(self, path: str | None = None, *, title=None, mode="prob", n=10):
        """Write a self-contained HTML report with interactive and static cards."""
        t = theme.tokens()
        chart = term_topic_browser(self.model, n=n, mode=mode)
        chart_html = chart.to_html(
            full_html=False, include_plotlyjs="inline",
            config={"responsive": True, "displaylogo": False},
        )
        title_text = title or f"{self.cap.name}主题模型诊断报告"
        order = self._order()
        # A curated card order keeps half-width cards paired on each row and
        # lets wide panels follow a full row instead of leaving a grid hole.
        card_order = [name for name in _HTML_ORDER
                      if name in self.panels and name != "terms"]
        card_order += [name for name in order
                       if name in self.panels and name != "terms"
                       and name not in card_order]
        nav_items = ['<a href="#overview">词项总览</a>']
        cards = []
        card_number = 0
        for name in card_order:
            panel = self.panels[name]
            heading, description = _PANEL_META.get(name, (name, ""))
            card_number += 1
            nav_items.append(f'<a href="#panel-{name}">{html.escape(heading)}</a>')
            b64 = base64.b64encode(self._png_bytes(panel)).decode("ascii")
            wide = " wide" if name in _WIDE_PANELS else ""
            cards.append(
                f'<article class="card{wide}" id="panel-{name}">'
                f'<div class="card-head">'
                f'<span class="card-index">{card_number:02d}</span>'
                f'<div><h3>{html.escape(heading)}</h3>'
                f'<p class="card-desc">{html.escape(description)}</p></div></div>'
                f'<figure class="figure">'
                f'<img src="data:image/png;base64,{b64}" '
                f'alt="{html.escape(heading)}" loading="lazy"></figure></article>'
            )
        kpis = []
        for label, value, note in self._kpis():
            kpis.append(
                f'<div class="kpi"><div class="kpi-label">{html.escape(label)}</div>'
                f'<div class="kpi-value">{html.escape(value)}</div>'
                f'<div class="kpi-note">{html.escape(note)}</div></div>'
            )
        skipped_html = ""
        if self.skipped:
            items = "".join(
                f"<li>{html.escape(name)} · {html.escape(reason)}</li>"
                for name, reason in self.skipped.items()
            )
            skipped_html = (
                '<details class="skipped"><summary>未纳入的面板</summary>'
                f"<ul>{items}</ul></details>"
            )
        css = _CSS.substitute(
            {**{key: value for key, value in t.items() if isinstance(value, str)},
             "surface_alt": t["surface_alt"], "ink_soft": t["ink_soft"],
             "primary_deep": t["primary_deep"], "primary_soft": t["primary_soft"],
             "accent_soft": t["accent_soft"]},
        )
        meta_pills = (
            f'<span class="pill">模型 · {html.escape(self.cap.name)}</span>'
            f'<span class="pill">配色 · {html.escape(t["label"])}</span>'
            f'<span class="pill">{len(self.panels)}个面板</span>'
        )
        html_doc = (
            "<!doctype html><html lang='zh-CN'><head><meta charset='utf-8'>"
            "<meta name='viewport' content='width=device-width, initial-scale=1'>"
            f"<title>{html.escape(title_text)}</title><style>{css}</style></head><body>"
            "<header class='hero'><div class='hero-inner'><div>"
            "<div class='kicker'>TBCI · 主题模型诊断</div>"
            f"<h1>{html.escape(title_text)}</h1>"
            "<p class='hero-lead'>从词项、主题结构到协变量效应与时间演化的统一诊断视图，"
            "所有图表共享同一套数据口径与配色语义。</p>"
            f"<div class='hero-meta'>{meta_pills}</div></div>"
            "<aside class='palette-panel'><div class='palette-title'>设计系统配色</div>"
            f"{self._palette_rows()}</aside></div></header>"
            f"<nav class='toc'><div class='toc-inner'>{''.join(nav_items)}</div></nav>"
            "<main class='page'>"
            f"<section class='kpi-grid'>{''.join(kpis)}</section>"
            "<div class='section-head'><div><h2>交互式词项总览</h2>"
            "<p>主题相似度矩阵与词项条形图联动，右上角可切换主题</p></div></div>"
            f"<article class='card wide' id='overview'><div class='chart'>{chart_html}</div>"
            "<p class='chart-note'>悬停查看相似度与词项权重，切换主题后矩阵保持聚类顺序。</p></article>"
            f"{skipped_html}"
            "<div class='section-head'><div><h2>诊断图集</h2>"
            "<p>每张卡片对应一个统计视图，图像与to_frame数据一致</p></div></div>"
            f"<section class='grid'>{''.join(cards)}</section>"
            "</main>"
            "<footer class='footer'><span>由tbci.viz生成 · 全部数值与to_frame数据一致</span>"
            f"<span>当前配色：{html.escape(t['label'])}</span></footer>"
            "<div class='lightbox' id='lightbox' role='dialog' aria-modal='true'"
            " aria-label='图表预览'>"
            "<button type='button' class='lightbox-close' id='lightbox-close'>关闭</button>"
            "<img id='lightbox-img' alt=''>"
            "<div class='lightbox-cap' id='lightbox-cap'></div></div>"
            "<script>(function(){var box=document.getElementById('lightbox');"
            "var im=document.getElementById('lightbox-img');"
            "var cap=document.getElementById('lightbox-cap');"
            "var close=document.getElementById('lightbox-close');"
            "document.querySelectorAll('.figure img').forEach(function(el){"
            "el.addEventListener('click',function(){var card=el.closest('.card');"
            "var h=card?card.querySelector('h3'):null;"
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
    """Assemble the applicable panels for a model into one report."""
    return Dashboard(model, texts, **kwargs)