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
            title="自定义标题", subtitle="自定义副标题", caption="自定义图注",
            font=args.font,
        )
        fig = panel.to_png(None)
        fig.canvas.draw()
        texts = {t.get_text(): t for t in fig.findobj(Text) if t.get_text()}
        for key in ("自定义标题", "自定义副标题", "自定义图注"):
            if key not in texts:
                raise AssertionError("missing styled text: %s" % key)
            if args.font not in texts[key].get_fontfamily():
                raise AssertionError("font override missing on %s" % key)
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
            model, method="pca", title="地图标题", subtitle="地图副标题",
            caption="地图图注", font=args.font,
        )
        fig = panel.to_html()
        if "地图标题" not in (fig.layout.title.text or ""):
            raise AssertionError("plotly custom title missing")
        if "地图副标题" not in (fig.layout.title.text or ""):
            raise AssertionError("plotly custom subtitle missing")
        if not any("地图图注" in (a.text or "") for a in fig.layout.annotations):
            raise AssertionError("plotly custom caption missing")
        if args.font not in fig.layout.font.family:
            raise AssertionError("plotly font override missing")
        target = out_dir / (prefix + "style_document_map.html")
        fig.write_html(str(target))

        hidden = viz.DocumentMap(
            model, method="pca", title=None, subtitle=None, caption=None,
        ).to_html()
        if (hidden.layout.title.text or "").strip():
            raise AssertionError("hidden plotly title remained")
        if hidden.layout.margin.t > 34:
            raise AssertionError("hidden plotly header kept extra margin")
        return {"artifacts": [str(target)]}

    def dashboard_style():
        target = out_dir / (prefix + "style_dashboard.html")
        dash = viz.dashboard(
            model, data.docs, groups=data.groups, timestamps=data.timestamps,
            font=args.font, title="自定义图版", subtitle="自定义图版副标题",
            caption="自定义图版图注",
        )
        dash.to_html(str(target))
        plt.close("all")
        text = target.read_text(encoding="utf-8")
        for key in ("自定义图版", "自定义图版副标题", "自定义图版图注", args.font):
            if key not in text:
                raise AssertionError("dashboard custom style missing: %s" % key)
        if text.count("自定义图版图注") != 1:
            raise AssertionError("dashboard caption duplicated")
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