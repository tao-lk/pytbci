"""Check an external sklearn-style topic model through the causal extraction adapter."""

from __future__ import annotations

import argparse
import json

from _demo_causal import run_external_topic_demo
from _demo_data import add_data_args, prepare_from_args


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    add_data_args(parser)
    args = parser.parse_args(argv)

    _, topic_data = prepare_from_args(args)
    result = run_external_topic_demo(topic_data)
    status = result.get("status", "fail")
    print("external topic model: %s" % status)
    print(json.dumps(result, ensure_ascii=False, indent=2, default=str))
    return 0 if status == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())