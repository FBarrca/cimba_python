"""Every integer that compiled model code can read is a signed ``int64``.

Numba unifies ``int64`` with ``uint64`` to ``float64``, so an unsigned count
turns ``min(wanted, stock.level())`` into a float. The engine's C functions do
return unsigned integers; the compiled wrappers convert them.
"""

import enum
import inspect
import operator
from typing import Any, TypeVar, get_args, get_type_hints

import cimba as cb
import pytest
from numba import from_dtype, typeof, types
from numba.core.errors import NumbaError
from numba.core.registry import cpu_target
from cimba.compiler import ModelCompileError, views
from cimba.layout import RecordLayout
from cimba.schema import ClassSchema

INT64_MAX = 2**63 - 1


# --------------------------------------------------------------- behavior
class Shop(cb.Model):
    size: cb.Input[int]
    stock: cb.Container = cb.Container(5)
    left: cb.Output[int] = 0
    short: cb.Output[int] = 0

    @cb.process
    def sell(self):
        wanted = self.size.next()
        shipped = min(wanted, self.stock.level())
        self.stock.get(shipped)
        self.left = self.stock.level()
        self.short = shipped - wanted


@pytest.mark.parametrize("wanted, left, short", [(3, 2, 0), (9, 0, -4)])
def test_min_of_an_input_and_a_level_is_an_amount(wanted, left, short):
    shop = Shop()
    shop.size = cb.inputs.trace([wanted])
    result = cb.Experiment(shop).run(workers=1)[shop]
    assert result.left.values.tolist() == [[left]]
    assert result.short.values.tolist() == [[short]]


class Difference(cb.Model):
    stock: cb.Container = cb.Container(5)
    orders: cb.Store[int] = cb.Store()
    clerks: cb.Resource = cb.Resource(capacity=2)
    seen: cb.Dataset = cb.Dataset()
    larger: cb.Param[int] = 7
    level: cb.Output[int] = 0
    others: cb.Output[int] = 0
    halves: cb.Array[int] = cb.Array(1)

    @cb.on_end
    def check(self):
        gap = self.stock.level() - self.larger
        self.level = gap
        # Integer arithmetic: a float could not index or be stored here
        self.halves[0] = gap // 2
        self.others = ((self.orders.length() - self.larger) * 10000
                       + (self.clerks.available() - self.larger) * 100
                       + (self.seen.sample_count() - self.larger))
        self.level += 100 * self.halves[0]


def test_a_count_minus_a_larger_integer_is_a_negative_integer():
    result = cb.Experiment(model := Difference()).run(workers=1)[model]
    assert result.level.values.tolist() == [[-2 - 100]]
    assert result.others.values.tolist() == [[-70000 - 500 - 7]]


@pytest.mark.parametrize("amount", [2.0, 2.5])
@pytest.mark.parametrize("verb", ["get", "put"])
def test_float_amounts_are_still_rejected(amount, verb):
    class Whole(cb.Model):
        amount: cb.Param[float] = 0.0
        stock: cb.Container = cb.Container(5)

        if verb == "get":
            @cb.process
            def run(self):
                self.stock.get(self.amount)  # pyright: ignore[reportArgumentType]
        else:
            @cb.process
            def run(self):
                self.stock.put(self.amount)  # pyright: ignore[reportArgumentType]

    model = Whole()
    model.amount = amount
    with pytest.raises(ModelCompileError, match="takes an int amount, got float64"):
        cb.Experiment(model).run(workers=1)


class Unlimited(cb.Model):
    pool: cb.Resource = cb.Resource(capacity=2**64 - 1)
    capacity_is_max: cb.Output[bool] = False
    available_is_max: cb.Output[bool] = False
    held: cb.Output[int] = 0
    draw_is_max: cb.Output[bool] = False

    @cb.process
    def run(self):
        self.pool.acquire(3)
        self.capacity_is_max = self.pool.capacity() == INT64_MAX
        self.available_is_max = self.pool.available() == INT64_MAX
        self.held = self.pool.held(cb.this_process())
        # The engine saturates this draw at UINT64_MAX
        self.draw_is_max = cb.random.geometric(1e-300) == INT64_MAX


def test_values_beyond_int64_saturate_instead_of_turning_negative():
    result = cb.Experiment(model := Unlimited()).run(workers=1)[model]
    assert result.capacity_is_max.values.tolist() == [[1]]
    assert result.available_is_max.values.tolist() == [[1]]
    assert result.held.values.tolist() == [[3]]
    assert result.draw_is_max.values.tolist() == [[1]]


class Item(cb.Model):
    pass


class Tickets(cb.Model):
    items: list[Item]
    line: cb.PriorityStore[Item] = cb.PriorityStore()
    position: cb.Output[int] = 0
    cancelled: cb.Output[int] = 0
    length: cb.Output[int] = 0

    @cb.process
    def run(self):
        last = -1
        for item in self.items:
            last = max(last, self.line.enqueue(item))
        self.position = self.line.position(last)
        self.cancelled = self.line.cancel(last) + 10 * self.line.cancel(last)
        self.length = self.line.length() - 5


def test_tickets_round_trip():
    model = Tickets()
    model.items = [Item(), Item(), Item()]
    result = cb.Experiment(model).run(workers=1)[model]
    assert result.position.values.tolist() == [[3]]      # counted from 1
    assert result.cancelled.values.tolist() == [[1]]
    assert result.length.values.tolist() == [[-3]]


# ------------------------------------------------------------------ audit
# The compiled return type of the whole public surface, found by inspection
# and inferred by Numba. A method added to a class in RECEIVERS, or a function
# added to ``cimba`` or ``cimba.random``, is checked without being listed here;
# a new public class fails test_every_public_type_is_audited until it is.
class Kind(enum.IntEnum):
    ONE = 1


class Everything(cb.Model):
    """One receiver for every form of every public type."""

    container: cb.Container
    fractional: cb.FractionalContainer
    store_int: cb.Store[int]
    store_float: cb.Store[float]
    store_model: cb.Store[Item]
    priority_int: cb.PriorityStore[int]
    priority_float: cb.PriorityStore[float]
    priority_model: cb.PriorityStore[Item]
    resource: cb.Resource
    condition: cb.Condition
    dataset: cb.Dataset
    input_int: cb.Input[int]
    input_float: cb.Input[float]
    series_int: cb.Series[int] = cb.Series(step=1.0)
    indexed_int: cb.IndexedInput[int] = cb.IndexedInput(size=1)
    array_int: cb.Array[int] = cb.Array(1)
    array_float: cb.Array[float] = cb.Array(1)
    pools: list[cb.Ref[cb.Resource]]
    number: int = 0
    kind: Kind = Kind.ONE

    @cb.predicate
    def ready(self) -> bool:
        return True

    @cb.event
    def ring(self) -> None:
        pass

    @cb.function
    def count(self) -> int:
        return 1


# Receivers are fields of Everything or handle types, with the element type T.
RECEIVERS: dict[type, dict[Any, Any]] = {
    cb.Container: {"container": None},
    cb.FractionalContainer: {"fractional": None},
    cb.Store: {"store_int": int, "store_float": float, "store_model": Item},
    cb.PriorityStore: {"priority_int": int, "priority_float": float, "priority_model": Item},
    cb.Resource: {"resource": None},
    cb.Condition: {"condition": None},
    cb.Dataset: {"dataset": None},
    cb.Input: {"input_int": int, "input_float": float},
    cb.Series: {"series_int": int},
    cb.IndexedInput: {"indexed_int": int},
    cb.Array: {"array_int": int, "array_float": float},
    cb.Process: {views.PROCESS_HANDLE: None},
    cb.Scheduled: {views.SCHEDULED_HANDLE: None},
}
HOST_CLASSES = {cb.Model, cb.Decision}
# A solver field needs optional libraries: test_solver.py checks its types.
AUDITED_ELSEWHERE = {cb.Solver, cb.SolveStatus}
HOST_METHODS = {"capture", "observe"}
HOST_FUNCTIONS = {"sweep", "sweeps", "options", "decision", "process", "on_start",
                  "on_end", "predicate", "event", "function"}
# Special methods, by the operation that compiled code spells them with
OPERATIONS = {"__getitem__": operator.getitem, "__setitem__": operator.setitem,
              "__len__": len}
HOST_SPECIAL = {"__init__", "__setattr__", "__repr__", "__eq__", "__hash__",
                "__deepcopy__", "__iter__"}


def public_names(cls):
    """Methods, properties and annotated attributes, with inherited ones."""
    names = {}
    for base in reversed(cls.__mro__):
        if base.__module__ != "cimba.modeling":
            continue
        names.update({name: getattr(cls, name, None) for name in base.__annotations__}
                     if "__annotations__" in vars(base) else {})
        names.update({name: value for name, value in vars(base).items()
                      if inspect.isfunction(value) or isinstance(value, property)})
    return {name: value for name, value in names.items()
            if name not in HOST_METHODS | HOST_SPECIAL
            and (not name.startswith("_") or name.startswith("__"))}


METHODS = [(cls, name) for cls in RECEIVERS for name in public_names(cls)]
FUNCTIONS = [(module.__name__, name)
             for module in (cb, cb.random) for name in module.__all__
             if name not in HOST_FUNCTIONS and inspect.isfunction(getattr(module, name))
             and getattr(module, name).__module__ in ("cimba.modeling", "cimba.random")]


class Typing:
    """Numba's own type inference for calls on the fields of Everything."""

    def __init__(self):
        self.context: Any = cpu_target.typing_context
        views.register_reachable_views(ClassSchema.of(Everything))
        views.register_reachable_views(ClassSchema.of(Item))
        self.context.refresh()
        self.model = self.record(Everything)

    @staticmethod
    def record(cls):
        return from_dtype(RecordLayout.of(ClassSchema.of(cls)).dtype)

    def field(self, name):
        return self.context.resolve_getattr(self.model, name)

    def argument(self, name, annotation, element):
        """An argument type for a parameter; None if it has no simple one."""
        by_name = {
            "predicate": lambda: self.field("ready"),
            "event": lambda: self.field("ring"),
            "resources": lambda: self.field("pools"),
            "message": lambda: types.literal("text"),
            "model": lambda: self.record(Item),
            "model_class": lambda: typeof(Item),
            "means": lambda: types.UniTuple(types.float64, 2),
            "probabilities": lambda: types.UniTuple(types.float64, 2),
            "destination": lambda: self.field(f"array_{element.__name__}"),
        }
        if name in by_name:
            return by_name[name]()
        if isinstance(annotation, TypeVar):
            annotation = element
        if annotation is Item:
            return self.record(Item)
        if annotation is cb.Process:
            return views.PROCESS_HANDLE
        for kind in (annotation, *get_args(annotation)):
            if kind in views.SCALAR_TYPES:
                return views.SCALAR_TYPES[kind]
        return None

    def calls(self, function, element, *, method=True):
        """Return types with the required arguments, then with the optional ones."""
        hints = get_type_hints(function)
        parameters = list(inspect.signature(function).parameters.values())
        if method:
            parameters = parameters[1:]
        required, everything = [], []
        for parameter in parameters:
            if parameter.kind is parameter.VAR_KEYWORD:
                continue
            kind = self.argument(parameter.name, hints.get(parameter.name), element)
            optional = (parameter.default is not parameter.empty
                        or parameter.kind is parameter.VAR_POSITIONAL)
            if not optional:
                required.append(kind)
            if kind is not None and parameter.kind is not parameter.KEYWORD_ONLY:
                everything.append(kind)
        return [tuple(required), tuple(everything)]

    def infer(self, function, arguments):
        """The return type, or None if these arguments don't compile."""
        try:
            signature = self.context.resolve_function_type(function, arguments, {})
        except (TypeError, NumbaError):
            return None
        return None if signature is None else signature.return_type

    def method(self, cls, name):
        """``[(declared type, inferred type), ...]`` for every form that compiles."""
        found = []
        value = public_names(cls)[name]
        for receiver, element in RECEIVERS[cls].items():
            receiver = self.field(receiver) if isinstance(receiver, str) else receiver
            if not inspect.isfunction(value):       # an attribute or property
                declared = (get_type_hints(value.fget)["return"]
                            if isinstance(value, property) else get_type_hints(cls)[name])
                found.append((declared, self.context.resolve_getattr(receiver, name)))
                continue
            declared = get_type_hints(value).get("return")
            if isinstance(declared, TypeVar):
                declared = element
            if name.startswith("__"):
                function, bound = OPERATIONS[name], (receiver,)
            else:
                function, bound = self.context.resolve_getattr(receiver, name), ()
            if function is None:
                continue
            for arguments in self.calls(value, element):
                inferred = self.infer(function, (*bound, *arguments))
                if inferred is not None:
                    found.append((declared, inferred))
        return found


@pytest.fixture(scope="module")
def typing():
    return Typing()


def check(where, found):
    assert found, f"{where}: no form of the call compiles; teach Typing its arguments"
    for declared, inferred in found:
        if declared is int:
            assert inferred == types.int64, f"{where} is {inferred}, not int64"
        # A bool backed by an integer must not be unsigned either
        assert not isinstance(inferred, types.Integer) or inferred == types.int64, (
            f"{where} is {inferred}, not int64")


def test_every_public_type_is_audited():
    public = {value for name in cb.__all__ if inspect.isclass(value := getattr(cb, name))
              and value.__module__ == "cimba.modeling"}
    assert public == set(RECEIVERS) | HOST_CLASSES | AUDITED_ELSEWHERE


@pytest.mark.parametrize("cls, name", METHODS,
                         ids=[f"{cls.__name__}.{name}" for cls, name in METHODS])
def test_methods_return_int64(typing, cls, name):
    check(f"{cls.__name__}.{name}", typing.method(cls, name))


@pytest.mark.parametrize("module, name", FUNCTIONS,
                         ids=[f"{module}.{name}" for module, name in FUNCTIONS])
def test_functions_return_int64(typing, module, name):
    function = getattr(cb if module == "cimba" else cb.random, name)
    numba_type = typing.context.resolve_value_type(function)
    declared = get_type_hints(function).get("return")
    found = [(declared, inferred)
             for arguments in typing.calls(function, None, method=False)
             if (inferred := typing.infer(numba_type, arguments)) is not None]
    check(f"{module}.{name}", found)


def test_fields_and_loops_are_int64(typing):
    assert typing.field("number") == types.int64
    assert typing.field("kind").dtype == types.int64
    assert typing.infer(typing.field("count"), ()) == types.int64
    assert typing.infer(len, (typing.field("pools"),)) == types.int64
    assert typing.field("array_int").iterator_type.yield_type == types.int64
