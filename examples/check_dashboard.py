"""Render the LDA Dashboard HTML and verify its language and layout contract."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import matplotlib.pyplot as plt
import tbci.viz as viz

from _demo_data import add_data_args, add_viz_args, fit_topic_models, prepare_from_args
from _demo_io import print_failures, summarize
from _demo_viz import configure_viz


BANNED_ZH = (
    "TBCI", "诊断报告", "设计系统配色", "kpi-grid", "hero", "palette-panel",
    "class='card", "Leading words", "Topic 0", "P(w | topic)",
)
BANNED_EN = (
    "TBCI", "诊断报告", "主题模型", "图1", "晨海朝曦", "设计系统配色",
    "kpi-grid", "hero", "palette-panel", "class='card",
)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    add_data_args(parser)
    add_viz_args(parser)
    parser.add_argument("--font", default=None, help="custom matplotlib and HTML font family")
    parser.add_argument("--title", default=None, help="custom dashboard title")
    parser.add_argument("--subtitle", default=None, help="custom dashboard subtitle")
    parser.add_argument("--caption", default=None, help="custom dashboard caption")
    parser.add_argument("--hide-header", action="store_true",
                        help="hide title, subtitle, caption, and reserved whitespace")
    args = parser.parse_args(argv)

    _, topic_data = prepare_from_args(args)
    started = time.time()
    fitted, model_checks = fit_topic_models(topic_data, args.lang, args.quick, ["LDA"])
    model_summary = summarize(model_checks)
    if model_summary["failed"]:
        print_failures("topic", model_checks)
        return 1
    configure_viz(args.lang, args.palette)
    out_dir = Path(args.viz_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    target = out_dir / ("%s_lda_dashboard.html" % args.lang)
    style = {"font": args.font}
    if args.title is not None:
        style["title"] = args.title
    if args.subtitle is not None:
        style["subtitle"] = args.subtitle
    if args.caption is not None:
        style["caption"] = args.caption
    if args.hide_header:
        style.update({"title": None, "subtitle": None, "caption": None})
    dash = viz.dashboard(
        fitted["LDA"],
        topic_data.docs,
        groups=topic_data.groups,
        timestamps=topic_data.timestamps,
        **style,
    )
    dash.to_html(str(target))
    plt.close("all")
    text = target.read_text(encoding="utf-8")
    checks = []
    lang_code = "zh-CN" if args.lang == "zh" else "en"
    checks.append({"name": "html_lang", "status": "pass" if "<html lang='%s'>" % lang_code in text else "fail"})
    checks.append({"name": "lightbox", "status": "pass" if "id='lightbox'" in text else "fail"})
    banned_words = BANNED_ZH if args.lang == "zh" else BANNED_EN
    banned_hit = [word for word in banned_words if word in text]
    checks.append({
        "name": "no_report_marketing",
        "status": "pass" if not banned_hit else "fail",
        "error": ", ".join(banned_hit) if banned_hit else "",
    })
    if args.hide_header:
        checks.append({
            "name": "hidden_header",
            "status": "pass" if "<header class='running-head'" not in text else "fail",
        })
        checks.append({
            "name": "hidden_footer",
            "status": "pass" if "class='footer'" not in text else "fail",
        })
    if args.font:
        checks.append({
            "name": "custom_font",
            "status": "pass" if args.font in text else "fail",
        })
    summary = summarize(checks)
    print("dashboard: %d/%d in %.3fs -> %s" % (
        summary["passed"], summary["total"], time.time() - started, target,
    ))
    print_failures("dashboard", checks)
    return 1 if summary["failed"] else 0


if __name__ == "__main__":
    raise SystemExit(main())