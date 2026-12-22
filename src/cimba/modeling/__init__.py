"""Host-side modeling language: declarations and configuration only."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from enum import Enum, IntEnum
from functools import wraps
from itertools import count
from math import copysign, inf, isclose, isfinite, isnan
from numbers import Integral, Real
from collections.abc import Callable, Iterator, Mapping
from typing import (
    TYPE_CHECKING, Any, Generic, Literal, TypeVar, cast, get_args, get_origin,
)

from typing_extensions import Concatenate, ParamSpec, TypeAliasType

from .declarations import assignment

T = TypeVar("T")
P = ParamSpec("P")
M = TypeVar("M", bound="Model | Entity")

# A FractionalContainer counts quanta in a uint64; its largest value means unlimited.
FRACTIONAL_UNLIMITED = 2**64 - 1


def fractional_quanta(amount: float, decimals: int) -> int:
    """``amount`` in quanta of ``10**-decimals``, rounded half away from zero
    as the native level rounds every amount."""
    scaled = float(amount) * 10 ** decimals
    whole = int(scaled)
    return whole + (scaled - whole >= 0.5)

_axis_ids = count()


class NotInCompiledCode(RuntimeError):
    pass


# Transparent aliases (Param[float] is float for checkers). TypeAliasType keeps
# the Param/Output/Ref identity that schema resolution compares with ``is``.
Param = TypeAliasType("Param", T, type_params=(T,))
Output = TypeAliasType("Output", T, type_params=(T,))
Ref = TypeAliasType("Ref", M, type_params=(M,))


class Input(Generic[T]):
    """Draw from a sequence or predict from the current simulation state."""

    def next(self, *features: float | Array[Any]) -> T:
        """Return the next value from the sequence and advance its cursor."""
        raise NotInCompiledCode("Input.next() is available in compiled model code")

    def fill(self, destination: Array[T], *features: float | Array[Any]) -> None:
        """Draw successive values from the sequence into a trial array."""
        raise NotInCompiledCode("Input.fill() is available in compiled model code")

    def remaining(self) -> int:
        """Return the number of values left, or -1 for a distribution or predictor."""
        raise NotInCompiledCode("Input.remaining() is available in compiled model code")

    def predict(self, *features: float | Array[Any]) -> T:
        """Return one prediction for a row of features in training order."""
        raise NotInCompiledCode("Input.predict() is available in compiled model code")

    def predict_into(self, destination: Array[T], *features: float | Array[Any]) -> None:
        """Write one vector prediction to a trial array using features in training order."""
        raise NotInCompiledCode("Input.predict_into() is available in compiled model code")

    def predict_proba(self: Input[float], destination: Array[float],
                      *features: float | Array[Any]) -> None:
        """Write one probability per class from an Input[float] into an Array[float]."""
        raise NotInCompiledCode("Input.predict_proba() is available in compiled model code")


class Series(Generic[T]):
    """Time buckets with an optional delay until each value is observable."""

    def __init__(self, *, step: float, origin: float = 0.0,
                 available_after: float | None = None):
        if not isfinite(step) or step <= 0:
            raise ValueError("Series.step must be positive and finite")
        if not isfinite(origin):
            raise ValueError("Series.origin must be finite")
        self.step = float(step)
        self.origin = float(origin)
        if available_after is not None and (
            isinstance(available_after, bool) or not isinstance(available_after, Real)
            or not isfinite(available_after) or available_after < 0
        ):
            raise ValueError("Series.available_after must be finite and nonnegative")
        self.available_after = None if available_after is None else float(available_after)

    def now(self) -> T:
        """Read the bucket containing the current simulation time."""
        raise NotInCompiledCode("Series.now() is available in compiled model code")

    def at(self, time: float) -> T:
        """Read the bucket containing the given time."""
        raise NotInCompiledCode("Series.at() is available in compiled model code")


class IndexedInput(Generic[T]):
    """Values belonging to stable, dense, zero-based indices."""

    def __init__(self, *, size: int):
        if (isinstance(size, bool) or not isinstance(size, Integral)
                or not 1 <= size < (1 << 63)):
            raise ValueError("IndexedInput.size must be a positive signed 64-bit integer")
        self.size = int(size)

    def __getitem__(self, index: int) -> T:
        """Read the value assigned to this case, independent of service order."""
        raise NotInCompiledCode("IndexedInput[index] is available in compiled model code")


@dataclass(frozen=True, eq=False)
class Sweep(Generic[T]):
    values: tuple[T, ...]
    axis: int

    def map(self, function):
        return Sweep(tuple(function(x) for x in self.values), self.axis)


def sweep(*values: T) -> Sweep[T]:
    """An independent design axis: ``sweep(a, b, c)`` or ``sweep([a, b, c])``."""
    if len(values) == 1 and isinstance(values[0], (list, tuple)):
        values = tuple(values[0])
    if not values:
        raise ValueError("sweep needs at least one value")
    return Sweep(tuple(values), next(_axis_ids))


def options(value: T | Sweep[T]) -> tuple[T, ...]:
    """Return a sweep's options, or a one-item tuple for an ordinary value."""
    return value.values if isinstance(value, Sweep) else (value,)


def sweeps(*columns):
    if not columns or any(not column for column in columns):
        raise ValueError("sweeps needs nonempty columns")
    lengths = {len(column) for column in columns}
    if len(lengths) != 1:
        raise ValueError("linked sweeps must have equal lengths")
    axis = next(_axis_ids)
    return tuple(Sweep(tuple(column), axis) for column in columns)


@dataclass(frozen=True, eq=False)
class Decision:
    """A parameter domain; identity links fields to the same search dimension."""

    low: float
    high: float
    step: float | None = None
    log: bool = False
    parent: Decision | None = None
    transform: Any = None

    def __post_init__(self):
        if not all(isinstance(x, Real) and isfinite(x) for x in (self.low, self.high)):
            raise ValueError("decision bounds must be finite numbers")
        if self.low >= self.high:
            raise ValueError("decision needs low < high")
        if self.step is not None:
            if not isinstance(self.step, Real) or not isfinite(self.step) or self.step <= 0:
                raise ValueError("decision step must be finite and positive")
            intervals = (self.high - self.low) / self.step
            if not isfinite(intervals) or not isclose(intervals, round(intervals), rel_tol=0, abs_tol=1e-9):
                raise ValueError("decision step must divide the range")
            if self.log:
                raise ValueError("decision step and log are mutually exclusive")
        if self.log and self.low <= 0:
            raise ValueError("log decision needs low > 0")

    @property
    def root(self) -> Decision:
        return self if self.parent is None else self.parent.root

    def value(self, base):
        return base if self.parent is None else self.transform(self.parent.value(base))

    def map(self, function) -> Decision:
        if not callable(function):
            raise TypeError("decision.map expects a callable")
        return Decision(self.low, self.high, self.step, self.log, self, function)

    def describe(self) -> str:
        domain = f"[{self.low}, {self.high}]"
        if self.step is not None:
            domain += f", step={self.step}"
        if self.log:
            domain += ", log"
        return ("mapped " if self.parent is not None else "") + domain


def decision(low, high, *, step=None, log=False) -> Decision:
    """Choose a Param's value in inclusive bounds during an Optimization."""
    return Decision(low, high, step, log)


class SolveStatus(IntEnum):
    """What the solver found, in ``plan.status``."""

    OPTIMAL = 0      #: The best solution, within ``mip_gap`` for integer problems.
    FEASIBLE = 1     #: Stopped at ``node_limit`` with a usable solution.
    INFEASIBLE = 2   #: No solution satisfies every constraint.
    UNBOUNDED = 3    #: The objective can improve forever.
    NO_SOLUTION = 4  #: Stopped at ``node_limit`` before finding a solution.


class Plan:
    """What a solver method returns in compiled model code.

    Read each variable by its Pyomo name and integer indices
    (``plan.make[p, t]``). A plan is valid until the method is called again.
    Without a solution, reading a variable or the objective fails the trial.
    """

    status: SolveStatus     #: What the solver found.
    objective: float        #: Value of the objective.

    if TYPE_CHECKING:
        def __getattr__(self, name: str) -> Any: ...


@dataclass(frozen=True)
class SolverMember:
    """A parameter or variable of a problem, as compiled code addresses it."""

    name: str
    dimensions: int
    writable: bool


class SolverProblem:
    """An optimization problem that decorates the method filling it in.

    The method receives the problem after ``self``. Calling it in compiled
    code runs its body, solves the problem and returns a :class:`Plan`.
    """

    members: tuple[SolverMember, ...]
    #: Members that compiled code cannot address, with the reason.
    unavailable: Mapping[str, str]

    def __deepcopy__(self, memo):
        return self

    def __call__(self, method: Callable[Concatenate[Any, Any, P], None]
                 ) -> Callable[Concatenate[Any, P], Plan]:
        # Decorating a base class's method again reuses its body.
        body = getattr(method, "cimba_body", method)

        @wraps(body)
        def call(*args, **kwargs) -> Plan:
            raise NotInCompiledCode(f"{body.__name__}() is available in compiled model code")

        role: Any = call
        role.cimba_role = "solver"
        role.cimba_body = body
        role.cimba_solver = self
        return role


def implementation(method):
    """The Python function to compile for a decorated method."""
    return getattr(method, "cimba_body", method)


class Array(Generic[T]):
    """A fixed-length table of ``int``, ``float`` or ``bool`` values.

    Declare the field as ``cb.Array[int]`` (or ``float``, ``bool``). The
    length is configuration, not code: ``Array(4)`` is four zeros (or
    ``False``), ``Array([1, 2, 3])``
    holds those initial values. Assign one as a class default or on the host,
    or sweep it with ``cb.sweep(Array(2), Array(4))``; a spawned model takes
    its length as an int spawn argument (``cb.spawn(Case, joins=n)``) or uses
    the class default. Every trial, and every spawned model, starts from the
    configured contents.

    In compiled model code an array field supports ``a[i]``, ``a[i] = v``,
    ``a[i] += 1``, ``len(a)`` and ``for x in a``. Indices run from 0 to
    ``len(a) - 1``; any other index, including a negative one, fails the
    trial. Arrays are per-trial state, not results.
    """

    __slots__ = ("length", "values")

    def __init__(self, contents: int | list | tuple = 0):
        if isinstance(contents, bool) or not isinstance(contents, (Integral, list, tuple)):
            raise TypeError("Array() takes a nonnegative int length or a list of initial values")
        if isinstance(contents, Integral):
            if int(contents) < 0:
                raise ValueError("Array length must be nonnegative")
            object.__setattr__(self, "length", int(contents))
            object.__setattr__(self, "values", None)
        else:
            object.__setattr__(self, "length", len(contents))
            object.__setattr__(self, "values", tuple(contents))

    def __setattr__(self, name, value):
        raise AttributeError("Array configurations are immutable; assign a new cb.Array")

    def __len__(self) -> int:
        return self.length

    def __repr__(self) -> str:
        return f"Array({list(self.values) if self.values is not None else self.length})"

    def __eq__(self, other) -> bool:
        return (isinstance(other, Array) and
                (self.length, self.values) == (other.length, other.values))

    def __hash__(self) -> int:
        return hash((self.length, self.values))

    def __deepcopy__(self, memo):
        return self

    def __getitem__(self, index: int) -> T:
        raise NotInCompiledCode("Array elements are available in compiled model code")

    def __setitem__(self, index: int, value: T) -> None:
        raise NotInCompiledCode("Array elements are available in compiled model code")

    def __iter__(self) -> Iterator[T]:
        raise NotInCompiledCode("Array elements are available in compiled model code")


class Entity:
    def __init__(self):
        self.captured = False

    def capture(self) -> None:
        self.captured = True


class Container(Entity):
    """A counted level of whole units. ``initial`` units are present when each trial starts.

    Amounts are ``int``; use :class:`FractionalContainer` for fractional amounts.
    """

    def __init__(self, initial: int = 0):
        if isinstance(initial, bool) or int(initial) != initial or initial < 0:
            raise ValueError("Container.initial must be a nonnegative integer")
        super().__init__()
        self.initial = int(initial)

    def put(self, amount: int) -> None:
        raise NotInCompiledCode("Container.put() requires compiled model code")

    def get(self, amount: int) -> None:
        raise NotInCompiledCode("Container.get() requires compiled model code")

    def mean_level(self) -> float:
        raise NotInCompiledCode("Container.mean_level() requires compiled model code")

    def max_level(self) -> float:
        raise NotInCompiledCode("Container.max_level() requires compiled model code")

    def level(self) -> int:
        raise NotInCompiledCode("Container.level() requires compiled model code")


class FractionalContainer(Entity):
    """A level with fractional amounts, such as kilograms of flour in a silo.

    The level is kept in fixed point with ``decimals`` decimal places. Amounts
    are rounded half away from zero to that many places once, and every put
    and get after that is exact, so the level never drifts from what was put
    in minus what was taken out. ``initial`` is present when each trial
    starts, and ``put`` waits while the level is at ``capacity``. ``round``
    rounds an amount computed outside the level the same way, so it compares
    exactly with the level.
    """

    def __init__(self, initial: float = 0.0, *, capacity: float = inf, decimals: int = 6):
        if isinstance(decimals, bool) or not isinstance(decimals, Integral) or \
                not 0 <= decimals <= 12:
            raise ValueError("FractionalContainer.decimals must be an int from 0 to 12")
        if isinstance(initial, bool) or not isinstance(initial, Real) or \
                not isfinite(initial) or initial < 0:
            raise ValueError("FractionalContainer.initial must be a finite nonnegative number")
        if isinstance(capacity, bool) or not isinstance(capacity, Real) or \
                isnan(capacity) or capacity <= 0:
            raise ValueError("FractionalContainer.capacity must be a positive number or inf")
        limit = inf if capacity == inf else fractional_quanta(capacity, decimals)
        if limit != inf and not 0 < limit < FRACTIONAL_UNLIMITED:
            raise ValueError(f"FractionalContainer.capacity must be at least 1e-{decimals} "
                             f"and below {FRACTIONAL_UNLIMITED / 10 ** decimals:g}")
        if fractional_quanta(initial, decimals) > min(limit, FRACTIONAL_UNLIMITED):
            raise ValueError("FractionalContainer.initial must not exceed capacity")
        super().__init__()
        self.initial = float(initial)
        self.capacity = float(capacity)
        self.decimals = int(decimals)

    def put(self, amount: float) -> float:
        raise NotInCompiledCode("FractionalContainer.put() requires compiled model code")

    def get(self, amount: float) -> float:
        raise NotInCompiledCode("FractionalContainer.get() requires compiled model code")

    def round(self, amount: float) -> float:
        quanta = fractional_quanta(abs(amount), self.decimals)
        return copysign(quanta / 10 ** self.decimals, amount)

    def mean_level(self) -> float:
        raise NotInCompiledCode("FractionalContainer.mean_level() requires compiled model code")

    def max_level(self) -> float:
        raise NotInCompiledCode("FractionalContainer.max_level() requires compiled model code")

    def level(self) -> float:
        raise NotInCompiledCode("FractionalContainer.level() requires compiled model code")


class Store(Entity, Generic[T]):
    def __init__(self, *, capacity: int = 1_000_000_000):
        if capacity < 1:
            raise ValueError("Store.capacity must be positive")
        super().__init__()
        self.capacity = capacity

    def put(self, value: T) -> None:
        raise NotInCompiledCode("Store.put() requires compiled model code")

    def get(self) -> T:
        raise NotInCompiledCode("Store.get() requires compiled model code")

    def length(self) -> int:
        raise NotInCompiledCode("Store.length() requires compiled model code")


class PriorityStore(Store[T]):
    def put(self, value: T, priority: int = 0) -> None:
        raise NotInCompiledCode("PriorityStore.put() requires compiled model code")

    def enqueue(self, value: T, priority: int = 0) -> int:
        raise NotInCompiledCode("PriorityStore.enqueue() requires compiled model code")

    def cancel(self, handle: int) -> bool:
        raise NotInCompiledCode("PriorityStore.cancel() requires compiled model code")

    def position(self, handle: int) -> int:
        raise NotInCompiledCode("PriorityStore.position() requires compiled model code")


class Resource(Entity):
    """A pool of ``capacity`` identical units, possibly zero.

    ``capacity`` is the capacity each trial starts with, kept as
    ``initial_capacity``. Model code reads the current capacity with
    ``capacity()`` and changes it with ``set_capacity()``.
    """

    def __init__(self, *, capacity: int = 1):
        super().__init__()
        self.initial_capacity = capacity

    def __setattr__(self, name, value):
        if name == "capacity":
            raise AttributeError("Resource.capacity() is the current capacity in "
                                 "model code; configure initial_capacity")
        if name == "initial_capacity" and (
                isinstance(value, bool) or not isinstance(value, int) or value < 0):
            raise ValueError("Resource.capacity must be a nonnegative int")
        super().__setattr__(name, value)

    def acquire(self, amount: int = 1, priority: int | None = None) -> int:
        raise NotInCompiledCode("Resource.acquire() requires compiled model code")

    def preempt(self, amount: int = 1, priority: int | None = None) -> int:
        raise NotInCompiledCode("Resource.preempt() requires compiled model code")

    def held(self, process: "Process") -> int:
        raise NotInCompiledCode("Resource.held() requires compiled model code")

    def release(self, amount: int = 1) -> None:
        raise NotInCompiledCode("Resource.release() requires compiled model code")

    def mean_in_use(self) -> float:
        raise NotInCompiledCode("Resource.mean_in_use() requires compiled model code")

    def available(self) -> int:
        raise NotInCompiledCode("Resource.available() requires compiled model code")

    def capacity(self) -> int:
        raise NotInCompiledCode("Resource.capacity() requires compiled model code")

    def set_capacity(self, capacity: int, *,
                     mode: Literal["finish", "preempt"] = "finish") -> None:
        raise NotInCompiledCode("Resource.set_capacity() requires compiled model code")

    def mean_capacity(self) -> float:
        raise NotInCompiledCode("Resource.mean_capacity() requires compiled model code")

    def utilization(self) -> float:
        raise NotInCompiledCode("Resource.utilization() requires compiled model code")


class Condition(Entity):
    """A wait for a predicate over model state.

    A waiting process resumes when a signal finds its predicate true. Model
    code signals with ``signal()``. A condition can also observe entities:
    every change to an observed entity signals it, as if ``signal()`` were
    called right after. ``observe`` takes entities of the same model tree:
    ``Resource``, ``Store``, ``PriorityStore``, ``Container`` or
    ``FractionalContainer``.
    """

    def __init__(self, *, observe: Entity | tuple[Entity, ...] | list[Entity] = ()):
        super().__init__()
        self.observed: tuple[Entity, ...] = ()
        if isinstance(observe, Entity):
            observe = (observe,)
        self.observe(*observe)

    def observe(self, *entities: Entity) -> Condition:
        """Also observe ``entities``, for those that exist only after this
        condition, such as a parent's in ``attached()``. Returns the condition."""
        for entity in entities:
            if not isinstance(entity, OBSERVABLE):
                raise TypeError("Condition can observe a Resource, Store, PriorityStore, "
                                f"Container or FractionalContainer, not {entity!r}")
            if not any(entity is seen for seen in self.observed):
                self.observed = (*self.observed, entity)
        return self

    def wait_until(self, predicate, timeout: float = inf) -> bool:
        """Wait for a predicate, returning whether it holds on return.

        A finite timeout bounds the wait in simulation time. Zero polls the
        predicate without blocking; infinity waits without a deadline.
        """
        raise NotInCompiledCode("Condition.wait_until() requires compiled model code")

    def signal(self) -> None:
        raise NotInCompiledCode("Condition.signal() requires compiled model code")


OBSERVABLE = (Resource, Store, Container, FractionalContainer)


class Dataset(Entity):
    def record(self, value: float) -> None:
        raise NotInCompiledCode("Dataset.record() requires compiled model code")

    def sample_mean(self) -> float:
        raise NotInCompiledCode("Dataset.sample_mean() requires compiled model code")

    def sample_count(self) -> int:
        raise NotInCompiledCode("Dataset.sample_count() requires compiled model code")

    def sample_max(self) -> float:
        raise NotInCompiledCode("Dataset.sample_max() requires compiled model code")


class Process:
    pointer: int

    def __init__(self, pointer: int):
        raise NotInCompiledCode("Process handles are available only in compiled model code")

    def status(self) -> int:
        raise NotInCompiledCode("Process.status() requires compiled model code")

    def timer_set(self, delay: float, signal: int) -> int:
        raise NotInCompiledCode("Process.timer_set() requires compiled model code")

    def resume(self, signal: int = 0) -> None:
        raise NotInCompiledCode("Process.resume() requires compiled model code")

    def interrupt(self, signal: int = -1, priority: int = 0) -> None:
        raise NotInCompiledCode("Process.interrupt() requires compiled model code")

    def priority_set(self, priority: int) -> None:
        raise NotInCompiledCode("Process.priority_set() requires compiled model code")

    def timers_clear(self) -> None:
        raise NotInCompiledCode("Process.timers_clear() requires compiled model code")


class Scheduled:
    def cancel(self) -> bool:
        raise NotInCompiledCode("Scheduled.cancel() requires compiled model code")

    def pending(self) -> bool:
        raise NotInCompiledCode("Scheduled.pending() requires compiled model code")


def process(function=None, *, copies: int = 1, priority: int = 0):
    if copies < 1:
        raise ValueError("process copies must be positive")

    def decorate(method):
        method.cimba_role = "process"
        method.cimba_copies = copies
        method.cimba_priority = priority
        return method

    return decorate(function) if function is not None else decorate


def _role(name):
    def decorate(method):
        method.cimba_role = name
        return method
    return decorate


on_start = _role("on_start")
on_end = _role("on_end")
predicate = _role("predicate")
event = _role("event")


def function(method):
    """Make a method callable from compiled model code, with dynamic dispatch.

    Parameters and the return value must be annotated with ``float``, ``int``,
    ``bool`` or a model class (``None`` for no return value). Subclasses may
    override it with the same signature; calls through a base-typed reference
    or list run the implementation of the model's actual class. On the host
    the method stays an ordinary Python method.
    """
    method.cimba_role = "function"
    return method


def acquire_any(resources: tuple[Resource, ...] | list[Resource],
                priority: int | None = None) -> int:
    """Wait for one unit of whichever resource grants first; return its index.

    ``resources`` is a tuple of resources, such as ``(self.clerks,
    self.seniors)``, or a ``list[cb.Ref[cb.Resource]]`` field, such as
    ``self.pool.resources``, whose members and length are configuration. A
    free unit is taken at once, from the first listed resource that has one.
    Otherwise the request waits in every resource's queue, with the place an
    ``acquire()`` would get, and the first to grant serves it. A resource
    listed twice counts at its first index. The unit is an ordinary holding
    of that resource: release it with its ``release()``. ``priority`` ranks
    the request as for ``acquire()``. Returns the negative signal instead if
    the wait is interrupted (-2) or preempted (-1), or ends with any other
    signal. An empty list fails the trial.
    """
    raise NotInCompiledCode("acquire_any() is available only in compiled model code")


def hold(duration: float) -> int:
    raise NotInCompiledCode("hold() is available only in compiled model code")


def now() -> float:
    raise NotInCompiledCode("now() is available only in compiled model code")


def suspend() -> int:
    raise NotInCompiledCode("suspend() is available only in compiled model code")


def spawn(model_class: type[M], /, **fields: Any) -> M:
    """Create a model of ``model_class`` during the trial and start it.

    Keyword arguments set its fields: scalar values, references, input
    handles to clone, and an int length for each ``cb.Array`` field.
    """
    raise NotInCompiledCode("spawn() is available only in compiled model code")


def release(model: Model) -> None:
    """Stop this model's processes, whether it is static or spawned.

    Releasing the caller's own model ends the calling process. Static records,
    children and end hooks remain; spawned models are retired as before.
    """
    raise NotInCompiledCode("release() is available only in compiled model code")


def is_dynamic(model: Model) -> bool:
    """Whether this instance was spawned, even if it has been released.

    Available only in compiled model code. Static tree instances return False.
    This reports creation mode, not whether the model is still active.
    """
    raise NotInCompiledCode("is_dynamic() is available only in compiled model code")


def schedule(event: Any, delay: float, priority: int = 0) -> Scheduled:
    raise NotInCompiledCode("schedule() is available only in compiled model code")


def this_process() -> Process:
    raise NotInCompiledCode("this_process() is available only in compiled model code")


def log(flags: int, message: str, value: float | None = None) -> None:
    raise NotInCompiledCode("log() is available only in compiled model code")


def end_trial() -> None:
    raise NotInCompiledCode("end_trial() is available only in compiled model code")


class ModelMeta(type):
    """Marker used by the compiler for static model-class arguments.

    Constructing a model gives it its own copies of the entities declared as
    class defaults, before ``__init__`` runs, so model code and configuration
    such as ``Condition(observe=...)`` refer to this instance's entities.
    """

    def __call__(cls, *args, **kwargs):
        allocate = cast("Callable[..., Model]", cls.__new__)
        model = allocate(cls, *args, **kwargs)
        defaults: dict[str, Entity] = {}
        for klass in reversed(cls.__mro__):
            for name, value in vars(klass).items():
                if isinstance(value, Entity):
                    defaults[name] = value
                elif name in defaults:
                    del defaults[name]
        if defaults:
            # One copy for all, so entities that refer to each other (a
            # condition observing a resource) refer to each other's copies
            copies = deepcopy(defaults)
            for name, value in copies.items():
                if name not in model.__dict__:
                    object.__setattr__(model, name, value)
        if isinstance(model, cls):
            model.__init__(*args, **kwargs)
        return model


class Model(metaclass=ModelMeta):
    """A configured model node; constructing it does not compile or run code."""

    def attached(self, owner: Model, field: str) -> None:
        """Host hook called after this model is assigned to an owned field.

        Each child sweep option and each owned list item receives the same
        owner and field name. Override to bind a reference back to the owner.
        """

    def describe(self):
        from cimba.schema import Assembly
        return tuple({"label": instance.label,
                      "class": instance.schema.cls.__name__,
                      "fields": tuple((field.name, field.kind)
                                      for field in instance.schema.fields)}
                     for instance in Assembly.of(self).instances)

    def __setattr__(self, name: str, value: Any) -> None:
        from cimba.inputs.sources import Source

        if getattr(getattr(type(self), name, None), "cimba_role", None) == "solver":
            raise TypeError(f"{type(self).__name__}.{name} is a solver method; override it "
                            "in a subclass to use another problem")
        declaration, optional = assignment(type(self), name)
        origin = get_origin(declaration) or declaration
        if isinstance(value, Decision) and origin is not Param:
            raise TypeError(f"{type(self).__name__}.{name}: a decision requires a Param field")
        children: tuple[Model, ...] = ()
        scalar = (get_args(declaration)[0] if origin in (Param, Output) and get_args(declaration)
                  else declaration)
        if (isinstance(scalar, type) and issubclass(scalar, Enum) and value is not None
                and not isinstance(value, Decision)):
            # Enum fields hold members: validate now and coerce a valid int value.
            from cimba.schema import check_scalar_type, enum_member
            where = f"{type(self).__name__}.{name}"
            check_scalar_type(scalar, where)     # only IntEnum passes
            kind = cast(type[IntEnum], scalar)
            if isinstance(value, Sweep) and origin is Param:
                value = value.map(lambda option: enum_member(kind, option, where))
            elif not isinstance(value, Sweep):
                value = enum_member(kind, value, where)
        if origin is Param:
            pass
        elif isinstance(origin, type) and issubclass(origin, Model):
            if value is not None or not optional:
                candidates = options(value)
                if not all(isinstance(child, origin) for child in candidates):
                    message = (f"sweep must contain {origin.__name__} models"
                               if isinstance(value, Sweep) else
                               f"expects a {origin.__name__} child")
                    raise TypeError(f"{type(self).__name__}.{name} {message}")
                children = cast(tuple[Model, ...], candidates)
        elif origin is list and get_args(declaration) and (
            isinstance(get_args(declaration)[0], type) and
            issubclass(get_args(declaration)[0], Model)
        ):
            expected = get_args(declaration)[0]
            lists = options(value)
            if isinstance(value, Sweep) and not all(isinstance(x, list) for x in lists):
                raise TypeError(f"{type(self).__name__}.{name} sweep must contain lists "
                                f"of {expected.__name__} models (cb.sweep([a], [a, b]))")
            if not all(isinstance(x, list) and all(isinstance(child, expected) for child in x)
                       for x in lists):
                raise TypeError(f"{type(self).__name__}.{name} expects a list of "
                                f"{expected.__name__} models")
            # Options may share items; each is attached once.
            children = tuple(dict.fromkeys(
                child for x in cast(tuple[list[Model], ...], lists) for child in x))
        elif origin is list and isinstance(value, Sweep):
            # A sweep of reference lists: list[cb.Ref[...]]
            if get_origin(get_args(declaration)[0] if get_args(declaration) else None) is not Ref:
                raise TypeError(f"{type(self).__name__}.{name} is not a Param, input, "
                                "child model, reference or collection")
            if not all(isinstance(x, list) for x in value.values):
                raise TypeError(f"{type(self).__name__}.{name} sweep must contain lists "
                                "of references (cb.sweep([a], [a, b]))")
        elif origin is Ref:
            pass        # options are checked against the model tree
        elif origin is Array:
            if not all(isinstance(option, Array) for option in options(value)):
                raise TypeError(f"{type(self).__name__}.{name} expects a cb.Array "
                                "(cb.Array(length) or cb.Array([values])) or a sweep of them")
        elif origin in (Input, Series, IndexedInput):
            if origin is Input and optional and value is None:
                object.__setattr__(self, name, value)
                return
            if not isinstance(value, (Source, Sweep)):
                raise TypeError(f"{type(self).__name__}.{name} expects an input source or sweep")
            if isinstance(value, Sweep) and not all(
                isinstance(x, Source) or (origin is Input and optional and x is None)
                for x in value.values
            ):
                raise TypeError(f"{type(self).__name__}.{name} sweep must contain sources")
        elif isinstance(value, Sweep):
            raise TypeError(f"{type(self).__name__}.{name} is not a Param, input, "
                            "child model, reference or collection")
        object.__setattr__(self, name, value)
        for child in children:
            child.attached(self, name)
