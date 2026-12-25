"""Render native topic-model panels, K selection, cross validation, and dashboard HTML."""

from __future__ import annotations

import argparse
import time

from _demo_data import (
    ROOT,
    VISUAL_MODEL_NAMES,
    add_data_args,
    add_viz_args,
    fit_topic_models,
    prepare_from_args,
)
from _demo_io import print_failures, summarize, write_json
from _demo_viz import configure_viz, run_visualizations


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    add_data_args(parser)
    add_viz_args(parser)
    parser.add_argument("--json-out", default=None)
    args = parser.parse_args(argv)

    rows, topic_data = prepare_from_args(args)
    del rows
    started = time.time()
    fitted, model_checks = fit_topic_models(
        topic_data, args.lang, args.quick, VISUAL_MODEL_NAMES,
    )
    model_summary = summarize(model_checks)
    if model_summary["failed"]:
        print_failures("topic", model_checks)
        return 1
    configure_viz(args.lang, args.palette)
    checks = run_visualizations(
        topic_data, fitted, args.lang, args.viz_dir, quick=args.quick,
    )
    summary = summarize(checks)
    print("topic visualizations: %d/%d in %.3fs -> %s" % (
        summary["passed"], summary["total"], time.time() - started, args.viz_dir,
    ))
    for check in checks:
        print("  %s %s" % (check["status"], check["name"]))
    print_failures("viz", checks)
    if args.json_out:
        write_json(args.json_out, {
            "language": args.lang,
            "checks": checks,
            "summary": summary,
        })
    return 1 if summary["failed"] else 0


if __name__ == "__main__":
    raise SystemExit(main())