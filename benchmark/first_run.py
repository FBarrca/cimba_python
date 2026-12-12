"""Measure time from importing cimba to the first result in a fresh process."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter_ns


def peak_memory():
    """Linux high-water mark for this process image, independent of the launcher."""
    status = Path("/proc/self/status")
    if status.is_file():
        for line in status.read_text().splitlines():
            if line.startswith("VmHWM:"):
                return {"peak_mib": int(line.split()[1]) / 1024}
    return {}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=1_000_000)
    jobs = parser.parse_args().jobs
    if jobs < 1:
        parser.error("--jobs must be positive")

    start = perf_counter_ns()
    import cimba as cb
    imported = perf_counter_ns()
    from benchmark.mm1 import MM1Bench

    model = MM1Bench()
    model.jobs = jobs
    experiment = cb.Experiment(model, seed=42)
    result = experiment.run(workers=1, on_failure="raise")
    finished = perf_counter_ns()

    samples = result[model].mean_system_time.values
    report = {
        "jobs": jobs,
        "sha256": sha256(samples.tobytes() + result.seeds.tobytes()).hexdigest(),
        "import_ms": (imported - start) / 1e6,
        "total_ms": (finished - start) / 1e6,
        **peak_memory(),
    }
    print(json.dumps(report))


if __name__ == "__main__":
    main()
