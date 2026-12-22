"""Numba internals used for lowering and class-level code generation."""

from collections import defaultdict
from functools import partial
from typing import Any, Callable, Concatenate, ParamSpec, cast
from weakref import WeakKeyDictionary

from llvmlite import ir
import numba.extending as extending
import numba.core.typing.templates as templates

from numba.core import cgutils, compiler, ir as numba_ir
from numba.core.codegen import JITCodeLibrary
from numba.core.compiler_lock import global_compiler_lock
from numba.core.datamodel import models
from numba.core.errors import ConstantInferenceError, NumbaTypeError
from numba.core.imputils import (
    RefType, iternext_impl, lower_builtin, lower_cast, lower_constant,
    lower_getattr_generic, lower_setattr, lower_setattr_generic,
)
from numba.core.ir_utils import build_definitions
from numba.core.registry import cpu_target
from numba.core.typing.templates import (
    AbstractTemplate, AttributeTemplate,
    make_overload_method_template, signature,
)

from cimba.engine.symbols import llvm_signature

_Args = ParamSpec("_Args")


def intrinsic(function: Callable[Concatenate[Any, _Args], Any]) -> Callable[_Args, Any]:
    """Numba supplies the typing context. Model code passes the remaining args."""
    return cast(Callable[_Args, Any], extending.intrinsic(function))


# Overloads are only called from nopython code. Numba's type stubs omit the
# internal wrapper flags accepted by its overload decorators.
_OPTIONS = {"no_cfunc_wrapper": True}
overload = partial(cast(Callable[..., Any], extending.overload), jit_options=_OPTIONS)
overload_method = partial(cast(Callable[..., Any], extending.overload_method), jit_options=_OPTIONS)


class ClassLibrary(JITCodeLibrary):
    """Lower methods individually and optimize and emit one native module.

    The caller holds Numba's compiler lock from the first lowering through
    finalization. Each method still uses the nopython pipeline and calling
    convention. Only its entry point in PyCimba needs to be callable from C.
    """

    def __init__(self, context, name: str):
        super().__init__(context.codegen(), name)
        self._methods: dict[str, tuple[str, Any]] = {}

    def _optimize_functions(self, ll_module):
        # Numba normally builds an early pass manager for every LLVM function
        # in every input module, including repeated external declarations.
        # Leave optimization to the linked module's standard passes, which
        # include inlining, NRT reference pruning and the full LLVM optimizer.
        ll_module.data_layout = self._codegen._data_layout

    def lower(self, context, method, sig, *, body=None):
        # Flags are declared as Option objects and written as booleans.
        flags: Any = compiler.Flags()
        cpu_target.options.parse_as_flags(flags, {"nopython": True})
        flags.no_cpython_wrapper = True
        flags.no_cfunc_wrapper = True
        flags.no_compile = True  # Leave machine code emission to finalize().
        compile_code = compiler.compile_extra if body is None else compiler.compile_ir
        result = compile_code(
            cpu_target.typing_context, context, method if body is None else body,
            sig.args, sig.return_type,
            flags, {}, library=self)
        self._methods[result.fndesc.llvm_func_name] = (
            context.get_env_name(result.fndesc), result.environment)
        return result.fndesc

    def finalize(self):
        # All entry points have now been linked. Only they call these
        # implementations, so LLVM can drop a body once it has been inlined.
        for symbol in self._methods:
            self.get_function(symbol).linkage = "internal"
        super().finalize()
        # The usual Python dispatcher installs the environment and owns its
        # Python constants. Native entries have no dispatcher, so do both here.
        codegen: Any = self.codegen
        for name, environment in self._methods.values():
            codegen.set_env(name, environment)


frontend = compiler.run_frontend


def parameterize(body, loads, count):
    """Turn verified FreeVar loads into reads of hidden scalar arguments."""
    names = list(body.arg_names)
    entry = body.blocks[min(body.blocks)]
    arguments = []
    for index in range(count):
        name = f"$cimba.cell.{index}"
        value = numba_ir.Arg(name, len(names), body.loc)
        variable = entry.scope.define(name, body.loc)
        arguments.append(numba_ir.Assign(value, variable, body.loc))
        names.append(name)
    for load in loads:
        load.value = arguments[load.value.index].target
    entry.body[:0] = arguments
    result = body.derive(body.blocks, arg_count=len(names), arg_names=names)
    result._definitions = build_definitions(result.blocks)
    return result


def receiver_attributes(method) -> dict[str, bool] | None:
    """Prove that a method only uses its receiver through named attributes.

    Inspect untyped IR before dead branches disappear. Any other use, even
    assigning the receiver to a local, requires compilation for its concrete
    class. A true value means all reads are direct calls, so the bound method
    itself can never reach a user overload that inspects its receiver type.
    """
    uses = defaultdict(list)
    receiver = None
    for block in frontend(method).blocks.values():
        for stmt in block.body:
            if (isinstance(stmt, numba_ir.Assign) and
                    isinstance(stmt.value, numba_ir.Arg) and stmt.value.index == 0):
                receiver = stmt.target.name
                continue
            for var in stmt.list_vars():
                uses[var.name].append(stmt)
    if receiver is None:
        return None

    attributes = {}
    for stmt in uses[receiver]:
        if (isinstance(stmt, numba_ir.SetAttr) and stmt.target.name == receiver
                and stmt.value.name != receiver):
            attributes[stmt.attr] = False
        elif (isinstance(stmt, numba_ir.Assign) and isinstance(stmt.value, numba_ir.Expr)
              and stmt.value.op == "getattr" and stmt.value.value.name == receiver):
            name = stmt.value.attr
            target = stmt.target.name
            consumers = [use for use in uses[target] if use is not stmt]
            direct = (len(consumers) == 1 and isinstance(consumers[0], numba_ir.Assign)
                      and isinstance(consumers[0].value, numba_ir.Expr)
                      and consumers[0].value.op == "call"
                      and consumers[0].value.func.name == target)
            attributes[name] = attributes.get(name, True) and direct
        else:
            return None
    return attributes


def _error_handler(context, module, status):
    """Share Numba's C callback exception path across all entries in a class."""
    signature = ir.FunctionType(ir.VoidType(), [value.type for value in status])
    handler = cgutils.get_or_insert_function(module, signature, "cimba.exception")
    if handler.is_declaration:
        handler.linkage = "internal"
        handler.attributes.add("cold")
        handler.attributes.add("noinline")
        builder = ir.IRBuilder(handler.append_basic_block("entry"))
        api = context.get_python_api(builder)
        gil = api.gil_ensure()
        context.call_conv.raise_error(builder, api, type(status)(*handler.args))
        message = api.string_from_string(context.insert_const_string(module, repr(context)))
        api.err_write_unraisable(message)
        api.decref(message)
        api.gil_release(gil)
        builder.ret_void()
    return handler


def call_method(context, builder, descriptor, arguments):
    """Call lowered nopython code, preserving its C wrapper's error behavior."""
    convention = context.call_conv
    returns, params = descriptor.restype, descriptor.argtypes
    function_type = convention.get_function_type(returns, params)
    callee = cgutils.get_or_insert_function(
        builder.module, function_type, descriptor.llvm_func_name)
    status, value = convention.call_function(builder, callee, returns, params, arguments)
    with builder.if_then(status.is_error, likely=False):
        builder.call(_error_handler(context, builder.module, status), list(status))
    return value


def native_function(builder, name: str):
    """Declare a registered function in the current LLVM module."""
    return cgutils.get_or_insert_function(builder.module, llvm_signature(name), name)


# Numba exports these decorators dynamically, so its static declarations omit them.
infer_getattr = getattr(extending, "infer_getattr")
infer_global = getattr(templates, "infer_global")
lower_getattr = getattr(extending, "lower_getattr")
register_model = getattr(extending, "register_model")
typeof_impl = getattr(extending, "typeof_impl")

# A Numba library retains the libraries it links, including cached njit
# helpers. Keep each address owner for that exact lifetime, even if a helper
# is compiled outside ensure() or survives a class cache clear.
_dependencies: WeakKeyDictionary = WeakKeyDictionary()


def dynamic_address(context, builder, owner, array):
    """Emit a process-local pointer and disable disk caching of this code."""
    owners = _dependencies.setdefault(context.active_code_library, {})
    owners[id(owner)] = owner
    return context.add_dynamic_addr(builder, array.ctypes.data, info="PyCimba class table")


__all__ = [
    "intrinsic", "overload", "overload_method",
    "ClassLibrary", "call_method", "receiver_attributes",
    "ConstantInferenceError", "frontend", "numba_ir", "parameterize",
    "dynamic_address", "native_function",
    "AbstractTemplate", "AttributeTemplate", "NumbaTypeError", "RefType", "cgutils", "cpu_target",
    "iternext_impl", "lower_getattr_generic", "lower_setattr", "lower_setattr_generic",
    "global_compiler_lock",
    "infer_getattr", "infer_global", "lower_builtin", "lower_cast", "lower_constant",
    "lower_getattr", "register_model", "typeof_impl",
    "make_overload_method_template", "models", "signature",
]
