"""Fit the native topic models and check their matrices and causal-extract contract."""

from __future__ import annotations

import argparse
import time

from _demo_data import (
    ALL_MODEL_NAMES,
    add_data_args,
    fit_topic_models,
    prepare_from_args,
)
from _demo_io import print_failures, summarize, write_json


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    add_data_args(parser)
    parser.add_argument("--models", default=None,
                        help="comma-separated subset of native topic models")
    parser.add_argument("--json-out", default=None)
    args = parser.parse_args(argv)

    names = None
    if args.models:
        names = [item.strip() for item in args.models.split(",") if item.strip()]
        unknown = [name for name in names if name not in ALL_MODEL_NAMES]
        if unknown:
            raise SystemExit("unknown topic models: %s" % ", ".join(unknown))
    _, topic_data = prepare_from_args(args)
    started = time.time()
    _, checks = fit_topic_models(topic_data, args.lang, args.quick, names)
    summary = summarize(checks)
    print("topic models: %d/%d in %.3fs" % (
        summary["passed"], summary["total"], time.time() - started,
    ))
    for check in checks:
        print("  %s %s" % (check["status"], check["name"]))
    print_failures("topic", checks)
    if args.json_out:
        write_json(args.json_out, {
            "language": args.lang,
            "topic_rows": topic_data.n,
            "checks": checks,
            "summary": summary,
        })
    return 1 if summary["failed"] else 0


if __name__ == "__main__":
    raise SystemExit(main())