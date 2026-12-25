"""Check the five-role causal layer on fitted native topic models."""

from __future__ import annotations

import argparse
import time

from _demo_causal import run_causal_layer
from _demo_data import CAUSAL_LAYER_MODELS, add_data_args, fit_topic_models, prepare_from_args
from _demo_io import print_failures, summarize, write_json


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    add_data_args(parser)
    parser.add_argument("--json-out", default=None)
    args = parser.parse_args(argv)

    _, topic_data = prepare_from_args(args)
    started = time.time()
    fitted, model_checks = fit_topic_models(
        topic_data, args.lang, args.quick, CAUSAL_LAYER_MODELS,
    )
    model_summary = summarize(model_checks)
    if model_summary["failed"]:
        print_failures("topic", model_checks)
        return 1
    checks = run_causal_layer(topic_data, fitted, args.lang)
    summary = summarize(checks)
    print("causal layer: %d/%d in %.3fs" % (
        summary["passed"], summary["total"], time.time() - started,
    ))
    for check in checks:
        print("  %s %s" % (check["status"], check["name"]))
    print_failures("causal", checks)
    if args.json_out:
        write_json(args.json_out, {
            "language": args.lang,
            "fitted_models": list(fitted),
            "checks": checks,
            "summary": summary,
        })
    return 1 if summary["failed"] else 0


if __name__ == "__main__":
    raise SystemExit(main())