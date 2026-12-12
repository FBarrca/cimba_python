"""Compare cold runs in fresh interpreters, using the same models for both builds."""

import argparse
import json

from benchmark.comparison import compare

CASES = ("inventory", "park", "stages", "sensors", "fulfillment")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-python", help="Python with the previous build installed")
    parser.add_argument("--samples", type=int, default=3, help="cold processes per case and build")
    parser.add_argument("--cases", choices=CASES, nargs="+", default=CASES)
    parser.add_argument("--large", action="store_true",
                        help="also measure 512 sensors and 48 shipping zones")
    args = parser.parse_args()
    if args.samples < 1:
        parser.error("--samples must be positive")
    cases = [(case, None) for case in args.cases]
    if args.large:
        cases.extend((case, size) for case, size in (("sensors", 512), ("fulfillment", 48))
                     if case in args.cases)
    for case, size in cases:
        options = [case] if size is None else [case, "--size", str(size)]
        report, = compare("benchmark.compilation", options, args.samples, args.baseline_python)
        print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
