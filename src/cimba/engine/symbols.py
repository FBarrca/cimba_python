"""Translate the native signature table for compiled methods and explicit LLVM calls."""

from __future__ import annotations

import ctypes
from collections.abc import Callable
from typing import Any
from functools import lru_cache

from llvmlite import binding, ir
from numba import types

from .library import load
from .signatures import SIGNATURES, f64, i64, intptr, ptr, size, string, u32, u64

_NUMBA = {
    None: types.void, ptr: types.intp, string: types.intp,
    i64: types.int64, u64: types.uint64, u32: types.uint32, f64: types.float64,
    intptr: types.intp, size: types.uintp,
}
_LLVM = {
    None: ir.VoidType(), ptr: ir.IntType(8).as_pointer(), string: ir.IntType(8).as_pointer(),
    i64: ir.IntType(64), u64: ir.IntType(64), u32: ir.IntType(32), f64: ir.DoubleType(),
    intptr: ir.IntType(ctypes.sizeof(intptr) * 8), size: ir.IntType(ctypes.sizeof(size) * 8),
}


@lru_cache(maxsize=None)
def register(name: str) -> None:
    symbol = getattr(load(), name)
    binding.add_symbol(name, ctypes.cast(symbol, ctypes.c_void_p).value)


@lru_cache(maxsize=None)
def native_signature(name: str):
    """The Numba calling convention for the named C symbol."""
    result, *arguments = (_NUMBA[t] for t in SIGNATURES[name])
    return result(*arguments)


@lru_cache(maxsize=None)
def external(name: str) -> Callable[..., Any]:
    """A callable inside njit code, with types supplied by the C signature."""
    register(name)
    return types.ExternalFunction(name, native_signature(name))


@lru_cache(maxsize=None)
def llvm_signature(name: str) -> ir.FunctionType:
    result, *arguments = (_LLVM[t] for t in SIGNATURES[name])
    register(name)
    return ir.FunctionType(result, arguments)
