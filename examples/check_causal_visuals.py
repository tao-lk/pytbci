"""Render one academic figure for every empirical causal result family."""

from __future__ import annotations

import argparse
import time

from _demo_data import add_data_args, add_viz_args, load_template
from _demo_io import print_failures, summarize, write_json
from _demo_viz import configure_viz, run_causal_visualizations


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    add_data_args(parser)
    add_viz_args(parser)
    parser.add_argument("--json-out", default=None)
    args = parser.parse_args(argv)

    rows = load_template(args.lang, args.data_dir)
    configure_viz(args.lang, args.palette)
    started = time.time()
    checks = run_causal_visualizations(rows, args.lang, args.viz_dir)
    summary = summarize(checks)
    print("causal visualizations: %d/%d in %.3fs -> %s" % (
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