"""A compiled class method uses the same typed input handle for every source."""

from typing import Any, cast

import numpy as np
from numba import njit

import cimba.compiler  # noqa: F401 - register the native handle before calling njit directly
from cimba.engine.abi import DISTRIBUTIONS, INPUT_DISTRIBUTION, INPUT_ROWS, INPUT_SLOT, InputStatus
from cimba.engine.runtime import seed_input
from cimba.modeling import Input


class _Consumer:
    source: Input[float]

    def consume(self):
        return self.source.next() + self.source.next()


def test_compiled_input_handle_is_source_agnostic():
    record = np.zeros(1, dtype=np.dtype([("source", INPUT_SLOT)], align=True))
    row = np.asarray([2.0, 3.0], dtype=np.float64)
    record["source"]["kind"] = INPUT_ROWS
    record["source"]["data"] = row.ctypes.data
    record["source"]["length"] = 2
    compiled = cast(Any, njit(_Consumer.consume))
    assert compiled(record[0]) == 5.0
    # A standalone read has no trial to abandon. Report exhaustion to its caller.
    assert np.isnan(compiled(record[0]))
    assert record["source"]["status"][0] == InputStatus.FAILED

    record["source"] = np.zeros(1, dtype=INPUT_SLOT)[0]
    record["source"]["kind"] = INPUT_DISTRIBUTION
    record["source"]["distribution"] = DISTRIBUTIONS["exponential"]
    record["source"]["parameters"][0, 0] = 2.0
    assert record.dtype.fields is not None
    address = record.ctypes.data + record.dtype.fields["source"][1]
    seed_input(address, 42)
    assert compiled(record[0]) > 0
    assert len(compiled.signatures) == 1
