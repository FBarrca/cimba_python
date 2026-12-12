"""Compare warm execution, replay and capture costs in alternating build order."""

import argparse
import json

from benchmark.comparison import compare


SUITES = {
    "main": [],
    "controls": ["--controls"],
    "capture-first": ["--capture-order", "first", "--repeats", "11"],
    "after-queue": ["--capture-order", "after-queue", "--repeats", "11"],
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-python", help="Python with the previous build installed")
    parser.add_argument("--samples", type=int, default=4, help="processes per suite and build")
    parser.add_argument("--suites", choices=tuple(SUITES), nargs="+", default=tuple(SUITES))
    args = parser.parse_args()
    if args.samples < 1:
        parser.error("--samples must be positive")
    for suite in args.suites:
        for row in compare("benchmark.workloads", SUITES[suite], args.samples, args.baseline_python):
            print(json.dumps({"suite": suite, **row}), flush=True)


if __name__ == "__main__":
    main()
