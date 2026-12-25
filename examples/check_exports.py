"""Export all fitted models and panel data tables and check every artifact exists."""

from __future__ import annotations

import argparse
import time

from _demo_data import ROOT, add_data_args, fit_topic_models, prepare_from_args
from _demo_io import print_failures, summarize, write_json
from _demo_viz import run_export_tests


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    add_data_args(parser)
    parser.add_argument("--export-dir", default=str(ROOT / "examples" / "output" / "exports"))
    parser.add_argument("--json-out", default=None)
    args = parser.parse_args(argv)

    _, topic_data = prepare_from_args(args)
    started = time.time()
    fitted, model_checks = fit_topic_models(topic_data, args.lang, args.quick)
    model_summary = summarize(model_checks)
    if model_summary["failed"]:
        print_failures("topic", model_checks)
        return 1
    checks = run_export_tests(topic_data, fitted, args.lang, args.export_dir)
    summary = summarize(checks)
    print("exports: %d/%d in %.3fs -> %s" % (
        summary["passed"], summary["total"], time.time() - started, args.export_dir,
    ))
    for check in checks:
        print("  %s %s" % (check["status"], check["name"]))
    print_failures("export", checks)
    if args.json_out:
        write_json(args.json_out, {
            "language": args.lang,
            "checks": checks,
            "summary": summary,
        })
    return 1 if summary["failed"] else 0


if __name__ == "__main__":
    raise SystemExit(main())