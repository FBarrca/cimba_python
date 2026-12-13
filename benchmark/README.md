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

## Inputs, scenarios and replay

Use the same Python, NumPy, Numba, llvmlite **and optional packages** in both
environments. Numba can load additional modules during the first compilation
when SciPy is installed. For a core comparison, install both wheels in
fresh environments with only their runtime dependencies.

```bash
python -m benchmark.inputs --samples 5
python -m benchmark.inputs --samples 5 --baseline-python /path/to/0.11/bin/python
python -m benchmark.inputs --case joint --workers 2 --memory 1048576
python -m benchmark.distributions --samples 5 --baseline-python /path/to/0.11/bin/python
```

Each case uses seed 844 and four workers by default. The paired driver runs
the three cases supported by 0.11 in both interpreters. It verifies the
result and seed hashes across builds, samples and equivalent pairs.

| Cases | Workload |
| --- | --- |
| `short-iid`, `short-stationary` | 1,024 eight-day series drawn from 128 observations |
| `sequence`, `indexed` | 64 replications of 16,384 integer draws, in stream order or reverse case order |
| `single`, `batch` | 128 replications of a 4,096-position generator, called per seed or in batches |
| `joint`, `record` | Two related columns of the same size, with replay by regeneration or retention |

The generator cases sweep two scale factors using common seeds. `fresh_ms`
includes a new experiment, row generation and execution with a compiled
class. `warm_ms` repeats the run on the same experiment. `replay_ms` measures
replay of one row. Each process takes the median of five repetitions after
the first result. Each case then binds a trace and fails if that compiles
another class.

`cached_bytes` counts generated rows in the experiment's cache. `peak_mib`
is the process high-water mark including compilation, provider temporaries,
results and repeated executions. `--memory` sets `input_memory` in bytes.
With a 1 MiB budget the joint case fits 16 replications per chunk, since
both scale factors share each 64 KiB row. It takes eight chunks.

`benchmark.distributions` runs all 27 native samplers through one compiled
model. Each case draws 100,000 values by default. It checks the replayed
sum against the trial, compares the full arrays between repetitions and
hashes the bytes across versions. `native_ms` measures the trial including
the accumulation loop, while `replay_ms` measures `InputRecord.rows`.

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

## Sample statistics

Measure complete outputs and a second grid with about 5% failed replications.
The NumPy-only run times `mean`, sample `std`, the 95th percentile, `summary`
and a paired `compare`. Request `--intervals` with `pycimba[stats]` to include
the cost of a new report and its Student's t interval. Imports, validation
and generation of the input grid are outside the timed operations.

```bash
python -m benchmark.sample_statistics --single
python -m benchmark.sample_statistics --intervals --samples 5
python -m benchmark.sample_statistics --samples 5 --baseline-python /path/to/0.11/bin/python
python -m benchmark.sample_statistics --points 256 --replications 4096 \
    --samples 5 --baseline-python /path/to/0.11/bin/python
python -m benchmark.sample_statistics --optimizer --samples 5 \
    --baseline-python /path/to/0.11/bin/python
```

The comparison requires SciPy in both installations because 0.11 always
computed intervals. It checks counts and means across builds with a digest
and validates estimates and intervals against NumPy and SciPy. Every row
has at least two finite observations. Unit tests cover zero and one valid
observation separately.

### Results for sample statistics

These are median times in milliseconds for five pairs of fresh processes
and 11 calls per operation. Both builds used SciPy 1.17.1 with the Python
and compiler versions below. Neither installation included statsmodels.
Each paired comparison reads just two rows.

| Grid and missing values | 0.11 summary + CI | 0.12 summary + CI | 0.12 summary | 0.12 quantile | 0.11 paired + CI | 0.12 paired + CI |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2,048 × 256, complete | 15.183 | 0.371 | 0.369 | 0.719 | 0.032 | 0.014 |
| 2,048 × 256, 5% failed | 15.435 | 1.968 | 1.493 | 0.888 | 0.031 | 0.015 |
| 256 × 4,096, complete | 4.656 | 0.751 | 0.729 | 2.911 | 0.037 | 0.017 |
| 256 × 4,096, 5% failed | 4.911 | 2.951 | 2.856 | 3.209 | 0.036 | 0.023 |

`--optimizer` also evaluates 120 distinct inventory policies from the
[optimization tutorial](../tutorial/policy_optimization.py), each with 32
replications on four workers. Every timed call creates a new study so no
evaluations are cached. The compiled classes are warm. All 3,840 objective
values matched across builds and every estimate and interval agreed with
NumPy and SciPy. The full batch took 56.39 ms on 0.11 and 56.36 ms on 0.12.

## 0.12 development measurements

These are local medians from five alternating pairs of fresh processes.
Both Linux x86_64 wheels used GCC 13.3, the same engine revision, Python
3.11.13, NumPy 2.4.6, Numba 0.68.1 and llvmlite 0.50.0 with no optional
packages. The machine was a Ryzen 7 9700X running WSL. Times include
scheduling noise. Each of the seven output hashes matched 0.11.0.

| First result in ms | 0.11.0 | 0.12 development |
| --- | ---: | ---: |
| Inventory | 292.6 | 293.1 |
| Park | 412.8 | 403.4 |
| 24 stages | 778.1 | 766.3 |
| 128 sensors | 211.9 | 216.8 |
| 512 sensors | 502.1 | 501.2 |
| Fulfillment, 16 zones | 1,168.3 | 1,156.4 |
| Fulfillment, 48 zones | 2,470.9 | 2,435.1 |

For 48 zones, compilation itself took 2,444.5 and 2,408.9 ms respectively,
with process peaks of 176.0 and 175.2 MiB. The 512-sensor case compiled
in 496.1 and 495.0 ms. The largest relative increase in time to first
result was 2.3% on the smaller 128-sensor case.

| Input case | 0.11.0 fresh ms | 0.12 fresh ms | 0.12 warm ms | 0.12 replay ms | 0.12 cached |
| --- | ---: | ---: | ---: | ---: | ---: |
| `short-iid` | 18.974 | 14.905 | 1.019 | 0.060 | 64 KiB |
| `short-stationary` | 418.915 | 18.300 | 1.050 | 0.075 | 64 KiB |
| `sequence` | 1.328 | 1.307 | 0.982 | 0.054 | 0 |
| `indexed` | — | 1.811 | 1.517 | 0.055 | 0 |
| `single` | — | 5.712 | 2.020 | 0.063 | 4 MiB |
| `batch` | — | 5.497 | 2.045 | 0.067 | 4 MiB |
| `joint` | — | 6.948 | 2.141 | 0.118 | 8 MiB |
| `record` | — | 7.620 | 2.376 | 0.008 | 8 MiB |

Short windows now generate eight observations per replication instead of
1,024. That cuts each short case's cache from 8 MiB to 64 KiB. For the
joint scenario, recording raises the high-water mark from 172.8 to
184.8 MiB and makes replay independent of the provider. All eight cases
changed sources with zero additional class compilations.

All 27 sampler hashes and all 20 cases in the four execution suites
matched their baseline outputs. The shared-row sweep took 2.03 ms compared
with 2.54 ms, and fresh inventory runs took 4.69 ms compared with 5.93 ms.
The contended resource pool went from 2.27 to 2.19 ms. The largest relative
increase was constructing the network, from 0.574 to 0.591 ms.

## Queue reference runs

```bash
uv run --locked python -m benchmark.first_run --jobs 1000000
uv run --locked python benchmark/mm1.py --jobs 1000000 --reps 10
uv run --locked python benchmark/mm1_multi.py --jobs 1000000 --trials 100
```

The first command measures the time from importing PyCimba through the first
result, including configuration and compilation. Across seven alternating
pairs, median total time was 362.2 ms on 0.11.0 and 336.1 ms on 0.12.
Importing PyCimba alone took 132.6 and 42.5 ms respectively. The experiment
runner now loads on first access, so the total includes that deferred work.
The spreadsheet
`AMD_Ryzen_7_9700X_WSL.ods` contains additional machine-specific measurements.
