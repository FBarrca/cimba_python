"""Compile the Python layout assumptions against the actual C header."""

import ctypes
import os
from pathlib import Path
import shlex
import shutil
import subprocess

import pytest

from cimba.engine import abi, highs
from cimba.modeling import SolveStatus


STRUCTS = (
    "feature_type", "array_slot", "argument",
    "prediction", "prediction_log", "prediction_state",
    "input_slot", "input_retry", "trial_failure", "trial_header",
    "entity_descriptor", "capture_series",
    "process_descriptor", "hook_descriptor", "input_descriptor",
    "observation_descriptor", "trial_descriptor",
)


def _assertions():
    for name in STRUCTS:
        dtype = getattr(abi, name.upper())
        yield f"sizeof(cpy_{name}) == {dtype.itemsize}"
        yield f"_Alignof(cpy_{name}) == {dtype.alignment}"
        # Include aliases for both members of anonymous C unions.
        for field in dtype.fields:
            member, offset = dtype.fields[field][:2]
            yield f"offsetof(cpy_{name}, {field}) == {offset}"
            yield f"sizeof(((cpy_{name} *)0)->{field}) == {member.itemsize}"

    yield f"CPY_ABI_VERSION == {abi.ABI_VERSION}"
    for name in ("INPUT_DISTRIBUTION", "INPUT_ROWS", "INPUT_EMPTY", "INPUT_ONNX",
                 "INPUT_REPLAY"):
        yield f"CPY_{name} == {getattr(abi, name)}"
    for prefix, enum in (("INPUT", abi.InputStatus), ("ELEMENT", abi.InputElement),
                         ("ESTIMATOR", abi.EstimatorKind), ("TRIAL", abi.TrialStatus),
                         ("ENTITY", abi.EntityKind)):
        for member in enum:
            yield f"CPY_{prefix}_{member.name} == {member.value}"
    for name, value in abi.POLICIES.items():
        yield f"CPY_POLICY_{name.upper()} == {value}"
    for method, value in abi.DISTRIBUTIONS.items():
        suffix = "F" if method == "f_dist" else method.upper()
        yield f"CPY_DIST_{suffix} == {value}"


def _solver_assertions():
    state = abi.SOLVER_STATE
    yield f"offsetof(cpy_solver_state, values) == {state.itemsize}"
    for name in state.fields:
        yield f"offsetof(cpy_solver_state, {name}) == {state.fields[name][1]}"
    for name, mirror in (("program", highs._Program), ("member", highs._Member)):
        yield f"sizeof(cpy_solver_{name}) == {ctypes.sizeof(mirror)}"
        for field, *_ in mirror._fields_:
            offset = getattr(mirror, field).offset
            yield f"offsetof(cpy_solver_{name}, {field}) == {offset}"
    yield f"sizeof(cpy_highs_api) == {len(highs.FUNCTIONS)} * sizeof(void *)"
    yield f"CPY_SOLVER_DIMENSIONS == {abi.SOLVER_DIMENSIONS}"
    for status in SolveStatus:
        yield f"CPY_SOLVE_{status.name} == {status.value}"


def test_native_structs_and_constants(tmp_path):
    native = Path(__file__).resolve().parents[1] / "src" / "cimba" / "native"
    compiler = shlex.split(os.environ.get("CC", "clang-cl" if os.name == "nt" else "cc"))
    if not shutil.which(compiler[0]):
        pytest.skip("layout verification needs a C compiler")
    probe = tmp_path / "layout.c"
    checks = [f'_Static_assert({expr}, "{expr}");' for expr in
              (*_assertions(), *_solver_assertions())]
    probe.write_text('#include "solver.h"\n' + "\n".join(checks) + "\n")
    if Path(compiler[-1]).stem in {"cl", "clang-cl"}:
        flags = ["/nologo", "/std:c11", "/c", f"/I{native}"]
    else:
        flags = ["-std=c11", "-c", f"-I{native}"]
    subprocess.run([*compiler, *flags, probe.name], cwd=tmp_path, check=True)
