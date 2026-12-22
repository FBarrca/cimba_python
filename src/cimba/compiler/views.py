"""Numba record views for child models and references.

The typing template is registered once, before Numba initializes its record
attribute tables. Each class then adds only exact-record lowering rules.
"""

from __future__ import annotations

from functools import lru_cache
import operator
from typing import get_args, get_origin

from llvmlite import ir
from numba import from_dtype, types
from numba.extending import make_attribute_wrapper

from cimba.layout import HANDLE_ENTITIES, MODEL_RECORD_CLASSES, RecordLayout, entity_handle
from cimba.modeling import Model, Ref
from cimba.schema import INPUT_KINDS, ClassSchema, is_entity_reference, is_int_enum
from .arrays import ArrayViewType
from .enums import member_type
from .handles import handle_field
from .inputs import InputView
from .solvers import SolverViewType
from .numba_compat import (
    AbstractTemplate, AttributeTemplate, NumbaTypeError, RefType, cgutils, cpu_target,
    infer_getattr, infer_global, iternext_impl, lower_builtin, lower_cast, lower_getattr,
    native_function,
    lower_setattr, models, register_model,
)


SCALAR_TYPES = {int: types.int64, float: types.float64, bool: types.boolean}
_INPUT_VIEWS = {(kind, scalar): InputView(kind, element)
                for kind in INPUT_KINDS for scalar, element in SCALAR_TYPES.items()}


def input_type(field):
    return _INPUT_VIEWS[field.kind, field.value_type]


def _register_slot_view(parent, name, offset):
    """Array, input and solver views hold the address of their slot in the model record."""
    @lower_getattr(parent, name)
    def lower(context, builder, typ, value):
        base = builder.bitcast(value, ir.IntType(8).as_pointer())
        return builder.gep(base, [ir.Constant(ir.IntType(32), offset)])


def model_class_of(record):
    if not isinstance(record, types.Record):
        return None
    descriptor = record.fields.get("class_descriptor")
    if descriptor is None or descriptor.title is None:
        return None
    return MODEL_RECORD_CLASSES.get(descriptor.title)


def _entity_kind(record) -> str | None:
    """``Resource`` for a resource's handle record, and so on; else None."""
    name = handle_field(record)
    return HANDLE_ENTITIES[name] if name is not None else None


# A model handle is a record pointer. Assigning or passing a subclass's handle
# where a base class is expected keeps the pointer: base-typed views read the
# base's fields at the same offsets and call through the record's own table.
@lower_cast(types.Record, types.Record)
def _upcast_model(context, builder, fromty, toty, value):
    actual, expected = model_class_of(fromty), model_class_of(toty)
    if _entity_kind(toty) is not None:
        raise NumbaTypeError(f"cannot use a {_entity_kind(fromty) or fromty} where a "
                             f"{_entity_kind(toty)} is expected")
    if actual is None or expected is None or not issubclass(actual, expected):
        raise NumbaTypeError(f"cannot use a {actual.__name__ if actual else fromty} model "
                        f"where a {expected.__name__ if expected else toty} is expected")
    return builder.bitcast(value, context.get_value_type(toty))


@lower_cast(types.Optional, types.Record)
def _present_model(context, builder, fromty, toty, value):
    """An optional reference used as a model: a None fails the trial."""
    optional = context.make_helper(builder, fromty, value=value)
    expected = model_class_of(toty)
    with builder.if_then(builder.not_(cgutils.as_bool_bit(builder, optional.valid)),
                         likely=False):
        fail = native_function(builder, "cpy_reference_fail")
        builder.call(fail, [context.insert_const_string(
            builder.module, expected.__name__ if expected else str(toty))])
    return context.cast(builder, optional.data, fromty.type, toty)


@lower_cast(types.NoneType, types.Record)
def _none_model(context, builder, fromty, toty, value):
    expected = model_class_of(toty)
    name = expected.__name__ if expected else str(toty)
    raise NumbaTypeError(f"None is not a {name} model; declare the reference "
                    f"cb.Ref[{name}] | None to allow None")


# A missing item of a ``list[cb.Ref[M]]`` is a null handle of M's record type, so
# that items keep one type everywhere. Numba would fold the test to False.
@lower_builtin(operator.is_, types.Record, types.NoneType)
def _model_is_none(context, builder, sig, args):
    return cgutils.is_null(builder, args[0])


@lower_builtin(operator.is_, types.NoneType, types.Record)
def _none_is_model(context, builder, sig, args):
    return cgutils.is_null(builder, args[1])


def _register_reference_assignment(record_type, name, view_type, offset, label):
    """``model.field = value`` for a ``Ref`` field: store the pointer, or 0 for None."""
    @lower_setattr(record_type, name)
    def lower(context, builder, signature, arguments):
        target, value = arguments
        if isinstance(view_type, types.Optional):
            optional = context.make_helper(builder, view_type, value=value)
            pointer = builder.select(
                cgutils.as_bool_bit(builder, optional.valid),
                builder.ptrtoint(optional.data, context.get_value_type(types.intp)),
                ir.Constant(context.get_value_type(types.intp), 0))
        else:
            pointer = builder.ptrtoint(value, context.get_value_type(types.intp))
        base = builder.bitcast(target, ir.IntType(8).as_pointer())
        location = builder.bitcast(
            builder.gep(base, [ir.Constant(ir.IntType(32), offset)]),
            context.get_value_type(types.intp).as_pointer())
        builder.store(pointer, location)
        return context.get_dummy_value()


def _register_structure_assignment(record_type, name, message):
    """Children, lists and arrays are structure: reject replacing them."""
    @lower_setattr(record_type, name)
    def lower(context, builder, signature, arguments):
        raise NumbaTypeError(message)


def _abandon_if(context, builder, condition):
    with builder.if_then(condition):
        function = native_function(builder, "cimba_trial_abandon")
        builder.call(function, [])


class CollectionViewType(types.IterableType):
    def __init__(self, element: types.Record):
        self.element = element
        super().__init__(name=f"CollectionView[{element}]")

    @property
    def key(self):
        return self.element

    @property
    def iterator_type(self):  # pyright: ignore[reportIncompatibleMethodOverride]
        return CollectionIteratorType(self)


class CollectionIteratorType(types.SimpleIteratorType):
    def __init__(self, view: CollectionViewType):
        self.view = view
        super().__init__(f"iter({view})", view.element)


@register_model(CollectionViewType)
class CollectionViewModel(models.StructModel):
    def __init__(self, dmm, fe_type):
        super().__init__(dmm, fe_type,
                         [("data", types.intp), ("length", types.uintp)])


make_attribute_wrapper(CollectionViewType, "length", "length")


@register_model(CollectionIteratorType)
class CollectionIteratorModel(models.StructModel):
    def __init__(self, dmm, fe_type):
        super().__init__(dmm, fe_type, [("items", fe_type.view),
                                        ("index", types.EphemeralPointer(types.intp))])


@infer_global(operator.getitem)
class CollectionGet(AbstractTemplate):
    def generic(self, args, kws):
        if (len(args) == 2 and isinstance(args[0], CollectionViewType) and
                isinstance(args[1], (types.Integer, types.IntEnumMember))):
            return args[0].element(*args)


@lower_builtin(operator.getitem, CollectionViewType, types.Any)
def collection_item(context, builder, sig, args):
    collection, index = sig.args
    view = cgutils.create_struct_proxy(collection)(context, builder, value=args[0])
    position = context.cast(builder, args[1], index, types.uintp)
    _abandon_if(context, builder, builder.icmp_unsigned(">=", position, view.length))
    address = builder.inttoptr(view.data, context.get_value_type(types.intp).as_pointer())
    pointer = builder.load(builder.gep(address, [position]))
    return builder.inttoptr(pointer, context.get_value_type(collection.element))


@infer_global(len)
class CollectionLength(AbstractTemplate):
    def generic(self, args, kws):
        if len(args) == 1 and isinstance(args[0], CollectionViewType):
            return types.intp(args[0])


@lower_builtin(len, CollectionViewType)
def collection_length(context, builder, sig, args):
    # The ABI stores an unsigned pointer-sized length. len() is signed.
    view = cgutils.create_struct_proxy(sig.args[0])(context, builder, value=args[0])
    return context.cast(builder, view.length, types.uintp, types.intp)


@lower_builtin("getiter", CollectionViewType)
def collection_getiter(context, builder, sig, args):
    iterator = cgutils.create_struct_proxy(sig.return_type)(context, builder)
    iterator.items = args[0]
    iterator.index = cgutils.alloca_once_value(builder, context.get_constant(types.intp, 0))
    return iterator._getvalue()


@lower_builtin("iternext", CollectionIteratorType)
@iternext_impl(RefType.BORROWED)
def collection_iternext(context, builder, sig, args, result):
    view = sig.args[0].view
    iterator = cgutils.create_struct_proxy(sig.args[0])(context, builder, value=args[0])
    index = builder.load(iterator.index)
    length = context.get_function(len, types.intp(view))(builder, (iterator.items,))
    valid = builder.icmp_signed("<", index, length)
    result.set_valid(valid)
    with builder.if_then(valid):
        # ``items[index]`` itself, so a loop and an index see the same item
        getitem = context.get_function(operator.getitem, view.element(view, types.intp))
        result.yield_(getitem(builder, (iterator.items, index)))
        builder.store(cgutils.increment_index(builder, index), iterator.index)


_view_fields: dict[tuple[types.Record, str], tuple[types.Type, int, int | None]] = {}
# Installed by compiler.functions: (typing context, record, attr) -> type | None
function_resolver = None


class EventHandleType(types.Type):
    def __init__(self):
        super().__init__(name="EventHandle")


class PredicateHandleType(types.Type):
    def __init__(self):
        super().__init__(name="PredicateHandle")


class ScheduledHandleType(types.Type):
    def __init__(self):
        super().__init__(name="ScheduledHandle")


class ProcessHandleType(types.Type):
    def __init__(self):
        super().__init__(name="ProcessHandle")


EVENT_HANDLE = EventHandleType()
PREDICATE_HANDLE = PredicateHandleType()
SCHEDULED_HANDLE = ScheduledHandleType()
PROCESS_HANDLE = ProcessHandleType()


@register_model(ProcessHandleType)
class ProcessHandleModel(models.StructModel):
    def __init__(self, dmm, fe_type):
        super().__init__(dmm, fe_type, [("pointer", types.intp)])


make_attribute_wrapper(ProcessHandleType, "pointer", "pointer")


@register_model(ScheduledHandleType)
class ScheduledHandleModel(models.StructModel):
    def __init__(self, dmm, fe_type):
        super().__init__(dmm, fe_type, [("handle", types.uint64)])


make_attribute_wrapper(ScheduledHandleType, "handle", "handle")


@register_model(EventHandleType)
@register_model(PredicateHandleType)
class CallbackHandleModel(models.StructModel):
    def __init__(self, dmm, fe_type):
        super().__init__(dmm, fe_type,
                         [("callback", types.intp), ("context", types.intp)])


make_attribute_wrapper(EventHandleType, "callback", "callback")
make_attribute_wrapper(EventHandleType, "context", "context")
make_attribute_wrapper(PredicateHandleType, "callback", "callback")
make_attribute_wrapper(PredicateHandleType, "context", "context")


@infer_getattr
class ModelViewAttributes(AttributeTemplate):
    key = types.Record

    def generic_resolve(self, record, attr):
        entry = _view_fields.get((record, attr))
        if entry is not None:
            return entry[0]
        owner = model_class_of(record)
        if owner is not None:
            schema = ClassSchema.of(owner)
            field = schema.fields_by_name.get(attr)
            if ((attr in schema.slot_indices and attr not in schema.signatures_by_name) or
                    (field is not None and field.kind in {"child", "ref", "collection", "array", "solver"})):
                raise TypeError(f"no view registered for {owner.__name__}.{attr}")
        # ``@function`` methods: resolved here because this template runs
        # before Numba's own record-field lookup (see compiler.functions).
        if function_resolver is not None:
            return function_resolver(self.context, record, attr)
        return None


def register_reachable_views(schema: ClassSchema) -> None:
    """Register the declared model graph before typing any method.

    References may form cycles and name bases with no instances in the tree.
    Register views only; compiling implementations is still ``ensure``'s job.
    """
    pending = [schema]
    seen = set()
    while pending:
        current = pending.pop()
        if current.cls in seen:
            continue
        seen.add(current.cls)
        register_views(current)
        for field in current.fields:
            if field.kind not in {"child", "ref", "collection"}:
                continue
            if is_entity_reference(field):
                continue
            target = field.value_type
            if field.kind == "collection" and get_origin(target) is Ref:
                target = get_args(target)[0]
            pending.append(ClassSchema.of(target))
        # Model parameters and results can expose bases without tree instances.
        for _, signature in current.signatures:
            for target in (*signature.types, signature.returns):
                if isinstance(target, type) and issubclass(target, Model):
                    pending.append(ClassSchema.of(target))


@lru_cache(maxsize=512)
def register_views(schema: ClassSchema) -> None:
    parent_layout = RecordLayout.of(schema)
    parent_type = from_dtype(parent_layout.dtype)
    assert isinstance(parent_type, types.Record)
    for field in schema.fields:
        if field.kind in {"param", "field", "output"} and is_int_enum(field.value_type):
            # Stored as int64 and typed as the enum's members: Numba's own
            # record lowering loads and stores the value; writes must be members.
            key = (parent_type, field.name)
            entry = (member_type(field.value_type), parent_layout.offset(field.name), None)
            previous = _view_fields.get(key)
            if previous is not None and previous != entry:
                raise TypeError(f"{schema.cls.__name__}.{field.name}: model classes with "
                                "identical native records have incompatible enum fields")
            _view_fields[key] = entry
            continue
        if field.kind in {"array", "solver"} or field.kind in INPUT_KINDS:
            label = f"{schema.cls.__name__}.{field.name}"
            if field.kind == "array":
                view_type = ArrayViewType(SCALAR_TYPES[field.value_type], label)
                message = (f"{label} is an array field: assign its elements ({field.name}[i] = value); "
                           "its length is configuration (cb.Array(n), or a spawn argument)")
            elif field.kind == "solver":
                view_type = SolverViewType(label, field.default)
                message = f"{label}: assign the solver before the experiment"
            else:
                view_type = input_type(field)
                message = f"{label}: bind input sources before the experiment"
            offset = parent_layout.offset(field.name)
            entry = (view_type, offset, None)
            key = (parent_type, field.name)
            previous = _view_fields.get(key)
            if previous is not None:
                if previous != entry:
                    raise TypeError(f"{label}: model classes with identical native "
                                    f"records have incompatible {field.kind} fields")
                continue
            _view_fields[key] = entry
            _register_slot_view(parent_type, field.name, offset)
            _register_structure_assignment(parent_type, field.name, message)
            continue
        if field.kind not in {"child", "ref", "collection"}:
            continue
        value_type = field.value_type
        if field.kind == "collection" and get_origin(value_type) is Ref:
            value_type = get_args(value_type)[0]
        if is_entity_reference(field):
            # A reference to an entity points at the handle member of the
            # owning record, so it is typed as the entity itself.
            child_type = from_dtype(entity_handle(
                value_type, f"{schema.cls.__name__}.{field.name}"))
        else:
            child_type = from_dtype(RecordLayout.of(ClassSchema.of(value_type)).dtype)
        assert isinstance(child_type, types.Record)
        view_type = (CollectionViewType(child_type)
                     if field.kind == "collection" else
                     types.Optional(child_type) if field.optional else child_type)
        offset = parent_layout.offset(field.name)
        length_offset = (parent_layout.offset(f"{field.name}_length")
                         if field.kind == "collection" else None)
        key = (parent_type, field.name)
        previous = _view_fields.get(key)
        if previous is not None:
            if previous != (view_type, offset, length_offset):
                raise TypeError(
                    f"{schema.cls.__name__}.{field.name}: model classes with "
                    "identical native records have incompatible child views")
            continue
        _view_fields[key] = (view_type, offset, length_offset)

        def register_lowering(record_type, name, result_type, field_offset,
                              collection_length_offset):
            @lower_getattr(record_type, name)
            def lower(context, builder, typ, value):
                base = builder.bitcast(value, ir.IntType(8).as_pointer())
                address = builder.gep(
                    base, [ir.Constant(ir.IntType(32), field_offset)])
                location = builder.bitcast(
                    address, context.get_value_type(types.intp).as_pointer())
                pointer = builder.load(location)
                if collection_length_offset is None:
                    if isinstance(result_type, types.Optional):
                        present = builder.icmp_unsigned(
                            "!=", pointer,
                            ir.Constant(context.get_value_type(types.intp), 0))
                        with builder.if_else(present) as (yes, no):
                            with yes:
                                value = builder.inttoptr(
                                    pointer,
                                    context.get_value_type(result_type.type))
                                present_value = context.make_optional_value(
                                    builder, result_type.type, value)
                                yes_block = builder.block
                            with no:
                                missing_value = context.make_optional_none(
                                    builder, result_type.type)
                                no_block = builder.block
                        merged = builder.phi(context.get_value_type(result_type))
                        merged.add_incoming(present_value, yes_block)
                        merged.add_incoming(missing_value, no_block)
                        return merged
                    _abandon_if(context, builder,
                                builder.icmp_unsigned(
                                    "==", pointer,
                                    ir.Constant(context.get_value_type(types.intp), 0)))
                    return builder.inttoptr(
                        pointer, context.get_value_type(result_type))
                length_address = builder.gep(
                    base, [ir.Constant(ir.IntType(32), collection_length_offset)])
                length_location = builder.bitcast(
                    length_address, context.get_value_type(types.uintp).as_pointer())
                view = cgutils.create_struct_proxy(result_type)(context, builder)
                view.data = pointer
                view.length = builder.load(length_location)
                return view._getvalue()

        register_lowering(parent_type, field.name, view_type, offset, length_offset)
        label = f"{schema.cls.__name__}.{field.name}"
        if field.kind == "ref":
            _register_reference_assignment(parent_type, field.name, view_type, offset, label)
        else:
            _register_structure_assignment(
                parent_type, field.name,
                f"{label} is a {'child model' if field.kind == 'child' else 'list'} field, "
                "part of the model structure, and cannot be reassigned in model code; "
                "declare a cb.Ref field to point at a model at run time")
    callbacks = {name: EVENT_HANDLE for name in schema.events}
    callbacks.update({name: PREDICATE_HANDLE for name in schema.predicates})
    for name, view_type in callbacks.items():
        index = schema.slot_indices[name]
        key = (parent_type, name)
        entry = (view_type, index, None)
        previous = _view_fields.get(key)
        if previous is not None:
            if previous != entry:
                raise TypeError(f"{schema.cls.__name__}.{name}: callback name "
                                "conflicts with a field")
            continue
        _view_fields[key] = entry

        def register_callback_lowering(record_type, callback_name,
                                       callback_type, slot):
            @lower_getattr(record_type, callback_name)
            def lower(context, builder, typ, value):
                base = builder.bitcast(value, ir.IntType(8).as_pointer())
                descriptor = builder.load(builder.bitcast(
                    base, context.get_value_type(types.intp).as_pointer()))
                callbacks = builder.inttoptr(
                    descriptor, context.get_value_type(types.intp).as_pointer())
                callback = builder.load(builder.gep(
                    callbacks, [ir.Constant(ir.IntType(32), slot)]))
                view = cgutils.create_struct_proxy(callback_type)(context, builder)
                view.callback = callback
                view.context = builder.ptrtoint(
                    value, context.get_value_type(types.intp))
                return view._getvalue()

        register_callback_lowering(parent_type, name, view_type, index)
    getattr(cpu_target.typing_context, "refresh")()
    getattr(cpu_target.target_context, "refresh")()
