.. _installation:

Installation
============

Development release
-------------------

PyCimba requires **Python 3.10 or newer** and **Numba 0.68 or newer**.
Starting with 0.12, install ``pycimba`` and keep using ``import cimba as cb``.
If you have the old ``cimba`` distribution installed, follow the
:doc:`migration guide <migration>` first. The `0.12.0.dev1 prerelease
<https://github.com/FBarrca/cimba_python/releases/tag/0.12.0.dev1>`_
is distributed through GitHub only. Download the wheel for your platform
and run ``python -m pip install path/to/downloaded.whl``, or install
`from a source checkout`_.

From PyPI
---------

For versions published to PyPI, install the package with pip or uv.

.. code-block:: bash

   pip install pycimba
   # or
   uv add pycimba

Pre-built wheels are published for:

.. list-table::
   :header-rows: 1

   * - Platform
     - Architecture
     - Notes
   * - Linux (manylinux)
     - x86_64
     - Numba 0.68 wheels require glibc 2.27 or newer
   * - Linux (manylinux)
     - aarch64
     - Numba 0.68 wheels require glibc 2.27 or newer
   * - Windows
     - AMD64
     - built with clang-cl
   * - macOS
     - arm64 (Apple Silicon)
     - macOS 12 or newer

Each wheel embeds the native Cimba engine and the PyCimba runtime as one
C library that doesn't link against Python, so one wheel serves every supported
CPython version on that platform.

The core install depends only on Numba (which brings llvmlite and NumPy) and
typing_extensions. That covers modeling, experiments, sample statistics, native
sampling, empirical resampling and external generators. An external model
may have its own dependencies. Optional PyCimba features come as extras.

.. list-table::
   :header-rows: 1

   * - Extra
     - Adds
     - Enables
   * - ``stats``
     - SciPy
     - Student's t intervals for sample means and paired differences
   * - ``optimize``
     - SciPy
     - ``cimba.Optimization``, ``cimba.optimize`` and intervals
   * - ``sklearn``
     - scikit-learn, skforecast, skl2onnx, onnxmltools and ONNX Runtime
     - Run a fitted estimator or a saved ONNX graph in native workers
   * - ``analysis`` (deprecated)
     - SciPy, statsmodels
     - Legacy fitting and diagnostics through 0.12, removed in 0.13
   * - ``plot``
     - matplotlib
     - the plotting examples
   * - ``all``
     - all of the above
     -

.. code-block:: bash

   pip install "pycimba[stats]"
   pip install "pycimba[sklearn]"

``Samples`` uses NumPy for all statistics except confidence intervals. It
imports SciPy when an interval is requested.

Use ``pycimba[sklearn]`` to bind a fitted estimator with
:func:`cimba.inputs.sklearn` as in the
:doc:`rolling forecast tutorial <tutorial/rolling_forecast>`. It includes
ONNX Runtime 1.23.2 or newer for CPU inference. If you already have
a saved graph, see :doc:`guides/custom_sources` for how to load it.

On Apple Silicon the ONNX Runtime wheels require macOS 13 or later
for Python 3.10–3.13 and macOS 14 or later for Python 3.14. A source
checkout using ``uv.lock`` selects ONNX Runtime 1.32 on Python 3.11
and newer, which requires macOS 14 or later.

For :ref:`LightGBM models <lightgbm-inputs>`, install the training library
alongside the extra. The extra includes the converter.

.. code-block:: bash

   pip install "pycimba[sklearn]" lightgbm

Verify the installation:

.. code-block:: bash

   python -c "import cimba; print(cimba.__version__, cimba.engine_version())"

From a source checkout
----------------------

You need a C compiler and the `NASM <https://www.nasm.us/>`_ assembler (the
engine's coroutine context switch is written in assembly), plus
`uv <https://docs.astral.sh/uv/>`_.

.. code-block:: bash

   git clone https://github.com/FBarrca/cimba_python
   cd cimba_python
   git submodule update --init --recursive     # the Cimba C engine
   uv sync --locked                            # builds the native library
   uv run python -c "import cimba; print(cimba.engine_version())"
   uv run pytest
   uv run --extra sklearn python -m tutorial.rolling_forecast

Platform notes:

* **Linux:** install ``gcc`` (or ``clang``) and ``nasm`` from your package
  manager, for example ``apt install build-essential nasm``.
* **macOS (Apple Silicon):** install the Xcode Command Line Tools
  (``xcode-select --install``) and ``brew install nasm``.
* **Windows:** use ``clang-cl`` with NASM on the ``PATH``.

The checkout is an editable install: after editing C sources, the library is
rebuilt on the next ``import cimba``.

Building this documentation
---------------------------

.. code-block:: bash

   uv pip install -r docs/requirements.txt
   uv run sphinx-build -W -b html docs build/docs/html

Every model in ``tutorial/`` is exercised by the test suite
(``tests/tutorial``), so the tutorial code shown in these pages is checked on
every change.
