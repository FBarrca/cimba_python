# PyCimba execution and compilation overhaul

The public model, experiment, optimization and result APIs remain in place.
The implementation separates work that belongs to a class, a configured tree,
a run and a trial. The native engine remains pinned at
[31febe5](https://github.com/FBarrca/cimba/commit/31febe5308e30ac9f62bd467bab1df1947fcc9f1)
with ABI 5. The comparison point is PyCimba
[52a9dfb](https://github.com/FBarrca/cimba_python/commit/52a9dfb17f4a8b934c1116f5bcc809287ce7400b).

## Large models

The [fulfillment example](benchmark/fulfillment.py) sends 2,048 parcels through
picking, packing, carrier selection and delivery. Each zone has two competing
carriers with different pricing and transit rules. Rework, priority queues,
shared resources, traffic changes and missed deliveries all affect the result.
The benchmark checks each zone's balance and the total count and serial sum
of delivered parcels. The tests also compare one and four workers.

Cold preparation includes compilation and building the selected trees' native
tables. First result starts at experiment construction and includes preparation
and simulation. Each number is the median of three fresh Python processes per
build. The driver alternates build order and compares result hashes.

| Case | Classes | Cold preparation, before → after | First result, before → after | Peak MiB, before → after |
| --- | ---: | ---: | ---: | ---: |
| Historical inventory | 5 | 0.534 → 0.386 s | 0.537 → 0.389 s | 170 → 163 |
| Park | 5 | 0.785 → 0.507 s | 0.789 → 0.510 s | 180 → 166 |
| 24 processing stages | 25 | 3.667 → 0.954 s | 3.673 → 0.960 s | 263 → 169 |
| 128 sensors | 1 | 4.379 → 0.294 s | 4.382 → 0.296 s | 245 → 164 |
| 16 shipping zones | 34 | 8.599 → 1.352 s | 8.612 → 1.364 s | 361 → 175 |
| 512 sensors | 1 | 17.534 → 0.648 s | 17.545 → 0.654 s | 492 → 183 |
| 48 shipping zones | 98 | 24.466 → 2.831 s | 24.500 → 2.857 s | 725 → 190 |

Measurements use Linux x86_64 under WSL on a Ryzen 7 9700X. Both revisions
used CPython 3.11.13, NumPy 2.4.6, Numba 0.68.1 and llvmlite 0.50.0. The
timed processes had the same six physical cores available. Peak memory is
the Linux process high-water mark including imports. Model configuration,
imports and verification are outside the first-result timer.

As a second comparison, each revision used its own lockfile. The original
revision used Numba 0.65.1 and llvmlite 0.47.0. With those dependencies
on the original side only, median preparation fell from 21.71 to 2.53
seconds for 48 zones and from 15.55 to 0.60 seconds for 512 sensors.
All seven cases produced identical results across the two comparisons.

These workloads have different opportunities for reuse. The
48-zone model has 968 method entries, including inherited methods. The sensor
model has a family of generated processes. A model with hundreds of unrelated
implementations still pays the cost of typing and lowering each one.

## Execution

The table shows wall time in milliseconds on the same machine, with Numba
0.68.1 on both revisions. Each pair uses the median of four process medians
with seven timed calls after priming. Fresh cases construct a new experiment
per call. The inventory data and model are already configured.

| Operation | Before | After |
| --- | ---: | ---: |
| Construct a 100-node network with 128 settings | 30.23 | 0.56 |
| Run that network with four replications | 48.56 | 0.54 |
| 8,192 structural trials, common seeds | 37.85 | 3.45 |
| 8,192 structural trials, independent seeds | 42.24 | 3.39 |
| Fresh structural run, common seeds | 39.35 | 4.26 |
| Fresh structural run, independent seeds | 43.23 | 21.26 |
| Shared generated rows | 13.89 | 2.48 |
| Replay 100,000 distribution values | 62.57 | 0.44 |
| 128 trials with 384 row extensions | 51.55 | 2.85 |
| Same extensions with a 4 KiB input budget | 73.06 | 13.33 |
| Choose among 256 available resources | 35.96 | 2.05 |
| Contended resource pool | 2.94 | 2.26 |
| Fresh inventory experiment, 20 replications | 14.64 | 5.93 |
| Million-job queue | 126.54 | 102.85 |

The extension cases still made 384 logical extensions. Native calls fell
from 385 to 4 and from 388 to 16 respectively.

**Captured queues depend on allocation order.** The controls below use
11 timed calls per process. Captures measured first were faster. The
first two cases after three uncaptured million-job runs took 2–4% longer
end to end. The final 50,000-job repeat was faster in both orders.

| Capture order | Before | After |
| --- | ---: | ---: |
| 50,000 jobs, captures first | 7.18 | 6.15 |
| 200,000 jobs, captures first | 26.60 | 24.21 |
| 50,000-job repeat, captures first | 5.93 | 5.62 |
| 50,000 jobs, after uncaptured runs | 5.95 | 6.17 |
| 200,000 jobs, after uncaptured runs | 23.43 | 23.92 |
| 50,000-job repeat, after uncaptured runs | 5.87 | 5.57 |

See [the benchmark guide](benchmark/README.md) for reproduction commands,
timing boundaries and the checks applied before comparing runs.

## How the implementation works

1. **Ownership and compatibility.** The [batch owner](src/cimba/engine/runtime.py)
   releases native captures on success, failed extensions and partial copies.
   [Public signatures](tests/public_api.txt), optional imports and installed
   package contents have regression coverage.
2. **Native work.** Distribution replay fills a NumPy array in one call
   through the existing sampler. Stores record histories only for requested
   captures. Captured buffers transfer to the host after callbacks finish.
   Immediate resource acquisition skips cleanup when no wait was registered.
3. **Planning.** [Design expansion](src/cimba/experiments/design.py) shares
   fixed values and stores varying values by column. The optimizer binds
   candidates to the saved assembly without temporarily editing a model.
   Each tree retains the class tables and a reusable image of its fixed data.
4. **Collection.** [One collector](src/cimba/experiments/collect.py) writes
   selected, repeated, chunked and structural trials into their destination
   cells. A retained input record can replay the selected source without
   holding the experiment's generated-row cache alive.
5. **Execution.** [One executor](src/cimba/experiments/execution.py) prepares
   the selected groups, binds rows, runs trials and accounts for retries.
   Only exhausted trials are reset. Contiguous retries share a native call.
   Joint bootstrap columns share sampled indices. Input rows stay pinned while
   native workers use their addresses.
6. **Compilation.** [Class compilation](src/cimba/compiler/classes.py) lowers
   each distinct method through Numba and emits its native entries together
   with the class's code. A prepared tree owns the code it calls, including
   spawned models. Cache clearing leaves live experiments usable.
   Tagged entity handles and exact input slot types prevent ordinary model
   fields or NumPy records from being mistaken for native pointers.
   [Inherited methods](src/cimba/compiler/inheritance.py) can share code when
   all receiver accesses agree. The [factory analysis](src/cimba/compiler/closures.py)
   lifts scalar captures only for known scalar calls and checked indexing.
   Ambiguous receiver uses, class-specific array diagnostics and
   literal-sensitive code keep separate specializations.

The [pipeline](docs/architecture/pipeline.rst), [package map](docs/architecture/packages.rst)
and [native lifecycle](docs/architecture/native.rst) describe the boundaries in
more detail.

## Compatibility and costs

- The runtime requires `numba>=0.68` and `typing_extensions>=4.6`. The
  [Numba](https://pypi.org/project/numba/0.68.1/#files) and
  [llvmlite](https://pypi.org/project/llvmlite/0.50.0/#files) wheels in the
  lock require macOS 12 on Apple Silicon or glibc 2.27 on Linux. CI checks the
  four release targets with Python 3.10 through 3.14.
- Entity settings and capture choices are fixed at each tree's first
  preparation. Create another experiment to change them afterward.
- A full run caches eight bytes of derived seeds per replication in common
  mode or per trial in independent mode. Explicit seed arrays take precedence.
  A focused first call only derives the requested coordinates.
- `input_memory` counts distinct initial generated rows. This corrects
  overcounting in sweeps and can change the number of chunks. Extensions,
  temporary generator matrices, result arrays and native trial blocks use
  additional memory. Invalid row shapes fail before native execution.
- `results.meta.compile.wall_time` includes tree preparation. Measure
  experiment construction and the full call externally when comparing
  different designs.

## Verification

All four CPython 3.10 stable-ABI wheels built locally. The package metadata
and all 68 Python and typing files matched across wheels. Binary dependency
resolution passed for every combination of the four targets and CPython
3.10–3.14 with both Numba 0.68.0 and 0.68.1.

| Wheel target | Checks on this revision |
| --- | --- |
| Linux x86_64 | 532 tests passed per interpreter on CPython 3.10–3.15 with Numba 0.68.1, and on 3.10 with Numba 0.68.0. |
| Linux ARM64 | 532 tests passed on CPython 3.10 under QEMU. |
| Windows AMD64 | 528 tests passed on CPython 3.13 on Windows. Three platform-specific tests and the compiler probe skipped. The probe passed separately with the Windows cross-compiler. |
| macOS ARM64 | Cross-compiled for macOS 12. Verified the deployment target, all 112 required exports and the ABI layout. Runtime tests need a Mac. |

Both Linux libraries also passed the standalone native ownership test
against glibc 2.27. The core-only environment with Numba 0.68.0, NumPy
1.22.0 and typing_extensions 4.6.0 produced the same 48-zone result as
the development environment on Linux x86_64.

All 679 arrays checked in the 48-zone case matched the original revision
byte for byte on both Linux architectures when compared separately.
Windows AMD64 also matched Linux x86_64. Comparing ARM64 with x86_64
showed rounding differences in five mean delivery times, up to 2.85 ×
10⁻¹⁴ minutes, on both revisions. Counts and fees matched exactly.

Run the full suite and the public typing example from the repository root.

```bash
uv sync --locked
CIMBA_SLOW_TESTS=1 CIMBA_BENCHMARK=1 uv run --locked python -m pytest -q
uv run --locked pyright
uv run --locked --with-requirements docs/requirements.txt python -m sphinx -E -W -b html docs build/docs
```

[CI](.github/workflows/ci.yml) checks memory ownership in a standalone native
test under LeakSanitizer and runs Python integration tests under
AddressSanitizer. The [layout probe](tests/test_abi.py) compares nine C
structures with the Python dtypes. A [debug information check](tests/native/check_signatures.py)
verifies all 112 native function declarations against the compiled library.
Compilation tests check reuse, dispatch, failure diagnostics and lifetime
without setting machine-dependent timing thresholds.
