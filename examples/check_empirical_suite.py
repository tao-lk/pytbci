"""Check every native empirical causal estimator and the external estimator adapter."""

from __future__ import annotations

import argparse
import time

from _demo_causal import run_empirical_suite
from _demo_data import add_data_args, load_template
from _demo_io import print_failures, summarize, write_json


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    add_data_args(parser)
    parser.add_argument("--json-out", default=None)
    args = parser.parse_args(argv)

    rows = load_template(args.lang, args.data_dir)
    started = time.time()
    checks = run_empirical_suite(rows, args.lang)
    summary = summarize(checks)
    print("empirical estimators: %d/%d in %.3fs" % (
        summary["passed"], summary["total"], time.time() - started,
    ))
    for check in checks:
        print("  %s %s" % (check["status"], check["name"]))
    print_failures("empirical", checks)
    if args.json_out:
        write_json(args.json_out, {
            "language": args.lang,
            "rows": len(rows),
            "checks": checks,
            "summary": summary,
        })
    return 1 if summary["failed"] else 0


if __name__ == "__main__":
    raise SystemExit(main())