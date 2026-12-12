"""Pair fresh benchmark processes and verify their results before reporting times."""

import json
from pathlib import Path
from statistics import median
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]


def _summary(rows):
    """Keep per-build metadata and counts exact. Summarize only measurements."""
    result = {}
    for key in rows[0]:
        if key in {"case", "size", "sha256", "samples_ms"}:
            continue
        values = [row[key] for row in rows]
        if key.endswith("_ms") or key == "peak_mib":
            result[key] = median(values)
        elif len(set(values)) == 1:
            result[key] = values[0]
        else:
            raise RuntimeError(f"Inconsistent {key} for {rows[0]['case']}: {values}")
    return result


def compare(module, arguments, samples, baseline):
    """Run the entire suite in a fresh process for each build and repetition."""
    builds = [("current", sys.executable)]
    if baseline:
        builds.insert(0, ("baseline", baseline))
    runs = {label: [] for label, _ in builds}
    cases = None
    for _ in range(samples):
        for label, python in builds:
            command = [python, "-m", module, *arguments]
            output = subprocess.check_output(command, cwd=ROOT, text=True)
            rows = [json.loads(line) for line in output.splitlines()]
            names = [(row["case"], row.get("size")) for row in rows]
            if cases is None:
                cases = names
            if not names or names != cases:
                raise RuntimeError(f"Inconsistent cases in {module}: {names} vs {cases}")
            runs[label].append(rows)
        builds.reverse()

    for index, (case, size) in enumerate(cases):
        by_build = {label: [batch[index] for batch in batches]
                    for label, batches in runs.items()}
        rows = [row for group in by_build.values() for row in group]
        if len({row["sha256"] for row in rows}) != 1:
            raise RuntimeError(f"Different outputs for {case} (size {size})")
        if len({row.get("extensions") for row in rows}) != 1:
            raise RuntimeError(f"Different extension counts for {case}")
        report = {"case": case, "samples": samples, "sha256": rows[0]["sha256"]}
        if "size" in rows[0]:
            report["size"] = size
        for label, group in by_build.items():
            report[label] = _summary(group)
        yield report
