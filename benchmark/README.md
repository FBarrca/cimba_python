# Benchmarks

Run from the repository root with the engine submodule checked out and
`uv sync --locked` complete. Use a release build, close other CPU-intensive
programs and record the CPU, OS, Python and dependency versions.

## Cold compilation and first result

Start with the fulfillment model. It routes 2,048 parcels through priority
queues, a shared picking pool, packing and two competing carriers per zone.
It includes rework, scheduled traffic changes, timed departures, dynamic
parcels, virtual pricing and transit rules, and failed delivery attempts.
Every run checks demand against deliveries in each zone, total deliveries
and the sum of parcel serial numbers. See [the model](fulfillment.py).

```bash
uv run --locked python -m benchmark.compilation fulfillment
uv run --locked python -m benchmark.compilation fulfillment --size 48
uv run --locked python -m benchmark.compare_compilation --samples 3 --large
```

| Case | Default scale | What it exercises |
| --- | --- | --- |
| `inventory` | Inventory tutorial | Historical demand, joint bootstrap and lead time inputs |
| `park` | Park tutorial | Visitors, queues, resources and events |
| `stages` | 24 stations | 25 classes and 145 methods, including overrides and checked arrays |
| `sensors` | 128 processes | Generated methods with distinct periods and channel indices |
| `fulfillment` | 16 zones | 34 compiled classes and 328 method entries |

`--size` changes the station count, sensor count or zone count.
`--large` adds 512 sensors and 48 zones. The latter creates 96 lane classes
and 968 method entries including the warehouse and parcel classes. Entry
counts include inherited methods. Multiple entries can share machine code.

For a paired comparison, install the previous build in another environment.
Both interpreters run the benchmark files from this checkout. Use the same
dependency versions to isolate code changes, or the two releases' respective
locks to compare complete environments. Compare on the same architecture.
Floating-point rounding alone can change a result hash across architectures.

```bash
uv run --locked python -m benchmark.compare_compilation \
    --baseline-python /path/to/previous/.venv/bin/python --samples 3 --large
```

Each sample starts a new process. The driver alternates which build runs
first, checks the output hashes across repetitions and builds, then reports
medians as JSON lines. Select a subset with `--cases park fulfillment`.
The one-case command reports one cold measurement and the median of five
warm runs using the same experiment. All compilation cases use seed 42, one
replication and one worker.

- `model_ms` includes model configuration and any tutorial imports or data reads.
- `setup_ms` measures experiment construction.
- `compile_ms` is the run's reported class compilation and tree preparation time.
- `first_native_ms` measures the native portion of the first run.
- `first_result_ms` runs from the start of experiment construction to the first
  result. It includes setup, compilation and execution. Interpreter startup,
  imports, model configuration and result verification are outside this timer.
- `peak_mib` is the Linux process high-water mark before warm runs. It includes
  imports, model configuration and the first result.
- `warm_ms` measures a repeated call to `run()`. Hashing is outside the timer.

## Execution and replay

Run all four suites in alternating build order to reproduce the execution
tables in [the overhaul report](../OVERHAUL.md). Each suite runs in a fresh
process. The driver reports the median of four process medians and checks
the case order, output hashes and logical extension counts. Native call
counts can differ between builds when the runtime groups retries.

```bash
uv run --locked python -m benchmark.compare_workloads \
    --baseline-python /path/to/previous/.venv/bin/python --samples 4
```

Select a subset with `--suites main controls` or
`--suites capture-first after-queue`. To see the individual timings,
run the component suites directly.

```bash
uv run --locked python -m benchmark.workloads
uv run --locked python -m benchmark.workloads --controls
uv run --locked python -m benchmark.workloads --capture-order first --repeats 11
uv run --locked python -m benchmark.workloads --capture-order after-queue --repeats 11
```

The main suite covers a million-job queue, a 100-node network, structural
sweeps of 8,192 trials, replay of 100,000 draws, input extensions with and
without chunking, a 256-resource pool and fresh inventory experiments. Each
case primes the operation once and measures seven calls by default.

Controls measure construction, fresh structural runs with common and
independent seeds, shared generated rows and resource contention. The two
capture orders expose the effect of prior allocations on timings.
Compare `sha256`, extension counts and native call counts before interpreting
medians. Keep each suite in a separate process.

## Queue reference runs

```bash
uv run --locked python -m benchmark.first_run --jobs 1000000
uv run --locked python benchmark/mm1.py --jobs 1000000 --reps 10
uv run --locked python benchmark/mm1_multi.py --jobs 1000000 --trials 100
```

The first command measures the time from importing Cimba through the first
result, including configuration and compilation. The spreadsheet
`AMD_Ryzen_7_9700X_WSL.ods` contains additional machine-specific measurements.
