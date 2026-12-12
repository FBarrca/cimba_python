"""Resource requests, capacities and tuple or list acquisition."""

from __future__ import annotations

from typing import Any

from llvmlite import ir
from numba import types

from cimba.engine.symbols import external
from cimba.modeling import Resource, acquire_any
from .calls import handle_call
from .handles import handle_field, record_method
from .numba_compat import cgutils, intrinsic, native_function, overload
from .views import CollectionViewType, ProcessHandleType

_native_resource_acquire = external("cpy_resource_acquire")
_native_resource_preempt = external("cpy_resource_preempt")
_native_resource_acquire_ranked = external("cpy_resource_acquire_ranked")
_native_resource_preempt_ranked = external("cpy_resource_preempt_ranked")
_native_resource_held = external("cpy_resourcepool_held")
_native_resource_release = external("cpy_resource_release")
_native_resource_set_capacity = external("cpy_resource_set_capacity")


def _resource_handle(record) -> bool:
    return handle_field(record) == "resource_handle"


def _request_ranked(priority, method) -> bool:
    """Whether a request has an explicit priority; ``None`` tracks the process."""
    if priority is None or isinstance(priority, (types.NoneType, types.Omitted)):
        return False
    if isinstance(priority, types.Integer):
        return True
    name = method if "." in method else f"Resource.{method}"
    raise TypeError(f"{name}() takes an int or None priority, got {priority}")


@record_method("acquire", _resource_handle)
def resource_acquire(record, amount=1, priority=None):
    if not _resource_handle(record):
        return None
    if _request_ranked(priority, "acquire"):
        def ranked(record, amount=1, priority: Any = None):
            return _native_resource_acquire_ranked(
                record.resource_handle, int(amount), int(priority))
        return ranked

    def implementation(record, amount=1, priority=None):
        return _native_resource_acquire(record.resource_handle, int(amount))
    return implementation


@intrinsic
def native_acquire_any(typing_context, resources, ranked, rank):
    """Call cpy_resource_acquire_any with the addresses of the members' handles.

    A tuple's are put in a stack array. A ``list[cb.Ref[cb.Resource]]`` view
    already is such an array, its pointer table, so it is passed as it is:
    no copy, and the length is the list's at run time.
    """
    is_list = (isinstance(resources, CollectionViewType) and
               _resource_handle(resources.element))
    if not (is_list or isinstance(resources, types.BaseTuple)) or not isinstance(
            ranked, types.Integer) or not isinstance(rank, types.Integer):
        return None

    def codegen(context, builder, signature, arguments):
        members, flag, value = arguments
        intp = context.get_value_type(types.intp)
        i64 = ir.IntType(64)
        if is_list:
            view = cgutils.create_struct_proxy(resources)(context, builder, value=members)
            array = builder.inttoptr(view.data, intp.as_pointer())
            length = view.length
        else:
            tuple_type: Any = resources
            array = cgutils.alloca_once(builder, intp, size=len(tuple_type))
            for position, element in enumerate(tuple_type):
                record = builder.extract_value(members, position)
                base = builder.bitcast(record, ir.IntType(8).as_pointer())
                address = builder.gep(base, [ir.Constant(
                    ir.IntType(32), element.offset("resource_handle"))])
                builder.store(builder.ptrtoint(address, intp), builder.gep(
                    array, [ir.Constant(ir.IntType(32), position)]))
            length = ir.Constant(i64, len(tuple_type))
        function = native_function(builder, "cpy_resource_acquire_any")
        return builder.call(function, [
            builder.bitcast(array, ir.IntType(8).as_pointer()), length,
            context.cast(builder, flag, ranked, types.uint64),
            context.cast(builder, value, rank, types.int64)])

    return types.int64(resources, ranked, rank), codegen


@overload(acquire_any)
def model_acquire_any(resources, priority=None):
    members = getattr(resources, "types", ()) if isinstance(resources, types.BaseTuple) else ()
    tuple_form = bool(members) and all(_resource_handle(member) for member in members)
    list_form = (isinstance(resources, CollectionViewType) and
                 _resource_handle(resources.element))
    if not (tuple_form or list_form):
        raise TypeError("acquire_any() takes a nonempty tuple of Resources, such as "
                        "(self.clerks, self.seniors), or a list[cb.Ref[cb.Resource]] "
                        f"field, such as self.pool.resources, got {resources}")
    if _request_ranked(priority, "cb.acquire_any"):
        def ranked(resources, priority: Any = None):
            return native_acquire_any(resources, 1, int(priority))
        return ranked

    def implementation(resources, priority=None):
        return native_acquire_any(resources, 0, 0)
    return implementation


@record_method("preempt", _resource_handle)
def resource_preempt(record, amount=1, priority=None):
    if not _resource_handle(record):
        return None
    if _request_ranked(priority, "preempt"):
        def ranked(record, amount=1, priority: Any = None):
            return _native_resource_preempt_ranked(
                record.resource_handle, int(amount), int(priority))
        return ranked

    def implementation(record, amount=1, priority=None):
        return _native_resource_preempt(record.resource_handle, int(amount))
    return implementation


@record_method("held", _resource_handle)
def resource_held(record, process):
    if _resource_handle(record) and isinstance(process, ProcessHandleType):
        def implementation(record, process):
            return _native_resource_held(record.resource_handle, process.pointer)
        return implementation


@record_method("release", _resource_handle)
def resource_release(record, amount=1):
    def implementation(record, amount=1):
        _native_resource_release(record.resource_handle, int(amount))
    return implementation


handle_call("resource_handle", Resource.mean_in_use, "cpy_resourcepool_mean_in_use")
handle_call("resource_handle", Resource.available, "cpy_resourcepool_available")
handle_call("resource_handle", Resource.capacity, "cpy_resourcepool_capacity")
handle_call("resource_handle", Resource.mean_capacity, "cpy_resourcepool_mean_capacity")
handle_call("resource_handle", Resource.utilization, "cpy_resourcepool_utilization")


_CAPACITY_MODES = {"finish": 0, "preempt": 1}


def _capacity_mode(mode) -> int:
    """The literal ``mode`` of set_capacity as the native preempt flag."""
    if isinstance(mode, str):
        value = mode  # the default, left out of the call
    elif isinstance(mode, types.Omitted):
        value = mode.value
    elif isinstance(mode, types.StringLiteral):
        value = mode.literal_value
    else:
        raise TypeError("Resource.set_capacity() takes mode as a string "
                        "literal, 'finish' or 'preempt'")
    if value not in _CAPACITY_MODES:
        raise TypeError(f"Resource.set_capacity() mode must be 'finish' or "
                        f"'preempt', got {value!r}")
    return _CAPACITY_MODES[value]


@record_method("set_capacity", _resource_handle, prefer_literal=True)
def resource_set_capacity(record, capacity, mode="finish"):
    if not _resource_handle(record):
        return None
    if not isinstance(capacity, types.Integer):
        raise TypeError(f"Resource.set_capacity() takes an int capacity, "
                        f"got {capacity}")
    preempt = _capacity_mode(mode)

    def implementation(record, capacity, mode="finish"):
        _native_resource_set_capacity(record.resource_handle, int(capacity),
                                      preempt)
    return implementation
