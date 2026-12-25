"""Check custom fonts, titles, subtitles, captions, hidden headers, and multi-color contrast."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.text import Text
import tbci
import tbci.viz as viz
from tbci.viz import theme
from tbci.viz.captions import caption_for

from _demo_data import ROOT, add_data_args, add_viz_args, prepare_from_args
from _demo_io import print_failures, summarize
from _demo_viz import configure_viz

STYLE_TEXT = {
    "zh": {
        "title": "自定义标题",
        "subtitle": "自定义副标题",
        "caption": "自定义图注",
        "map_title": "文档坐标地图",
        "map_subtitle": "文档嵌入 · PCA · 两轴解释68%方差 · 每点为一篇文档",
        "map_caption": "地图图注",
        "dashboard_title": "自定义图版",
        "dashboard_subtitle": "自定义图版副标题",
        "dashboard_caption": "自定义图版图注",
    },
    "en": {
        "title": "Custom title",
        "subtitle": "Custom subtitle",
        "caption": "Custom caption",
        "map_title": "Document coordinate map",
        "map_subtitle": "document embeddings · PCA · 68% of variance in 2 axes · each point is one document",
        "map_caption": "Map caption",
        "dashboard_title": "Custom diagnostic plate",
        "dashboard_subtitle": "Custom plate subtitle",
        "dashboard_caption": "Custom plate caption",
    },
}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    add_data_args(parser)
    add_viz_args(parser)
    parser.add_argument("--style-dir", default=str(ROOT / "examples" / "output" / "style"))
    parser.add_argument("--font", default="SimSun")
    args = parser.parse_args(argv)

    _, data = prepare_from_args(args)
    configure_viz(args.lang, args.palette)
    out_dir = Path(args.style_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    prefix = args.lang + "_"
    labels = STYLE_TEXT[args.lang]
    started = time.time()
    checks = []

    def record(name, fn):
        try:
            detail = fn()
            entry = {"name": name, "status": "pass"}
            if detail:
                entry.update(detail)
            checks.append(entry)
        except Exception as exc:
            checks.append({
                "name": name, "status": "fail",
                "error": "%s: %s" % (type(exc).__name__, exc),
            })

    model = tbci.LDA(3, seed=13).fit(data.docs, iters=50 if args.quick else 120)

    def custom_style():
        panel = viz.TermBarchart(
            model, topic=0, n=5,
            title=labels["title"], subtitle=labels["subtitle"], caption=labels["caption"],
            font=args.font,
        )
        fig = panel.to_png(None)
        fig.canvas.draw()
        texts = {t.get_text(): t for t in fig.findobj(Text) if t.get_text()}
        for key in ("title", "subtitle", "caption"):
            expected = labels[key]
            if expected not in texts:
                raise AssertionError("missing styled text: %s" % expected)
            if args.font not in texts[expected].get_fontfamily():
                raise AssertionError("font override missing on %s" % expected)
        target = out_dir / (prefix + "style_custom.png")
        panel.to_png(str(target))
        plt.close(fig)
        return {"artifacts": [str(target)]}

    def hidden_style():
        default_panel = viz.TermBarchart(model, topic=0, n=5)
        hidden_panel = viz.TermBarchart(model, topic=0, n=5, title=None, subtitle=None)
        fig_default = default_panel.to_png(None)
        fig_hidden = hidden_panel.to_png(None)
        fig_default.canvas.draw()
        fig_hidden.canvas.draw()
        if fig_hidden.axes[0].get_position().height <= fig_default.axes[0].get_position().height + 0.04:
            raise AssertionError("hidden title did not reclaim header space")
        default_caption = caption_for(default_panel)
        hidden_texts = [t.get_text() for t in fig_hidden.texts]
        if default_caption in hidden_texts:
            raise AssertionError("default caption remained after hiding title")
        target = out_dir / (prefix + "style_hidden.png")
        hidden_panel.to_png(str(target))
        plt.close(fig_default)
        plt.close(fig_hidden)
        return {"artifacts": [str(target)]}

    def caption_none():
        plain = viz.TermBarchart(model, topic=0, n=5, caption=None)
        default_panel = viz.TermBarchart(model, topic=0, n=5)
        fig = plain.to_png(None)
        texts = [t.get_text() for t in fig.texts]
        if caption_for(default_panel) in texts:
            raise AssertionError("caption=None still drew the default caption")
        plt.close(fig)
        return {}

    def plotly_style():
        panel = viz.DocumentMap(
            model, method="pca", title=labels["map_title"],
            subtitle=labels["map_subtitle"], caption=labels["map_caption"],
            font=args.font,
        )
        target = out_dir / (prefix + "style_document_map.html")
        fig = panel.to_html()
        title_text = fig.layout.title.text or ""
        if labels["map_title"] not in title_text:
            raise AssertionError("plotly custom title missing")
        if labels["map_subtitle"].split(" · ")[0] not in title_text:
            raise AssertionError("plotly custom subtitle missing")
        if not any(labels["map_caption"] in (a.text or "") for a in fig.layout.annotations):
            raise AssertionError("plotly custom caption missing")
        if args.font not in fig.layout.font.family:
            raise AssertionError("plotly font override missing")
        if fig.layout.width is not None:
            raise AssertionError("plotly document map kept a fixed width")
        panel.to_html(str(target))
        html = target.read_text(encoding="utf-8")
        if "responsive" not in html or "width:980px" in html:
            raise AssertionError("plotly document map HTML is not responsive")
        hidden = viz.DocumentMap(
            model, method="pca", title=None, subtitle=None, caption=None,
        ).to_html()
        if (hidden.layout.title.text or "").strip():
            raise AssertionError("hidden plotly title remained")
        if hidden.layout.margin.t > 34:
            raise AssertionError("hidden plotly header kept extra margin")
        return {"artifacts": [str(target)], "title_margin": fig.layout.margin.t}

    def dashboard_style():
        target = out_dir / (prefix + "style_dashboard.html")
        dash = viz.dashboard(
            model, data.docs, groups=data.groups, timestamps=data.timestamps,
            font=args.font, title=labels["dashboard_title"],
            subtitle=labels["dashboard_subtitle"],
            caption=labels["dashboard_caption"],
        )
        dash.to_html(str(target))
        plt.close("all")
        text = target.read_text(encoding="utf-8")
        for key in ("dashboard_title", "dashboard_subtitle", "dashboard_caption"):
            if labels[key] not in text:
                raise AssertionError("dashboard custom style missing: %s" % labels[key])
        if text.count(labels["dashboard_caption"]) != 1:
            raise AssertionError("dashboard caption duplicated")
        if args.lang == "en" and "自定义图版" in text:
            raise AssertionError("english dashboard contains chinese style labels")
        return {"artifacts": [str(target)]}

    def multicolor():
        colors = theme.topic_colors(16)
        if len(set(colors)) != 16:
            raise AssertionError("16-topic palette has duplicate colors")
        labs = [theme._srgb_to_lab(theme._hex_to_rgb01(color)) for color in colors]
        distances = [
            theme._lab_distance(labs[i], labs[j])
            for i in range(len(labs)) for j in range(i + 1, len(labs))
        ]
        if min(distances) < 10.0:
            raise AssertionError("16-topic palette minimum separation %.2f" % min(distances))
        wide = tbci.LDA(16, seed=13).fit(data.docs, iters=30 if args.quick else 60)
        target = out_dir / (prefix + "style_multicolor_topic_bubble.png")
        panel = viz.topic_bubble(wide, topn=6)
        fig = panel.to_png(str(target))
        plt.close(fig)
        return {
            "artifacts": [str(target)],
            "colors": colors,
            "min_lab_distance": round(float(min(distances)), 2),
        }

    record("custom_style", custom_style)
    record("hidden_style", hidden_style)
    record("caption_none", caption_none)
    record("plotly_style", plotly_style)
    record("dashboard_style", dashboard_style)
    record("multicolor_16_topics", multicolor)

    summary = summarize(checks)
    print("style options: %d/%d in %.3fs -> %s" % (
        summary["passed"], summary["total"], time.time() - started, out_dir,
    ))
    for check in checks:
        print("  %s %s" % (check["status"], check["name"]))
    print_failures("style", checks)
    return 1 if summary["failed"] else 0


if __name__ == "__main__":
    raise SystemExit(main())