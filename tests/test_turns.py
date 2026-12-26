"""Waiting requests are served in turn (turn.c): a unit released or put goes to
the request at the front of the line, even if another process asks for it at
the same instant, before the granted process has woken up."""

import pytest

import cimba as cb

RESOURCE, ANY, CONTAINER, FRACTIONAL, STORE, PRIORITY_STORE = range(6)
KINDS = {"resource": RESOURCE, "acquire_any": ANY, "container": CONTAINER,
         "fractional": FRACTIONAL, "store": STORE, "priority_store": PRIORITY_STORE}


def run(model, **kwargs):
    kwargs.setdefault("window", cb.Window(duration=100.0))
    result = cb.Experiment(model, **kwargs).run(workers=1)
    assert not result.failed.any(), result.failure_reasons
    return result[model]


def value(output):
    return output.values.tolist()[0][0]


class Shared(cb.Model):
    """One unit of each kind, taken and given back through the same verbs."""
    kind: cb.Param[int] = RESOURCE
    machine: cb.Resource = cb.Resource(capacity=1)
    spare: cb.Resource = cb.Resource(capacity=0)
    level: cb.Container = cb.Container(initial=1)
    tank: cb.FractionalContainer = cb.FractionalContainer(initial=1.0)
    items: cb.Store[int]
    ranked: cb.PriorityStore[int]

    @cb.function
    def fill(self) -> None:
        self.items.put(1)
        self.ranked.put(1, 0)

    @cb.function
    def take(self) -> None:
        if self.kind == RESOURCE:
            self.machine.acquire()
        elif self.kind == ANY:
            cb.acquire_any((self.spare, self.machine))
        elif self.kind == CONTAINER:
            self.level.get(1)
        elif self.kind == FRACTIONAL:
            self.tank.get(1.0)
        elif self.kind == STORE:
            self.items.get()
        else:
            self.ranked.get()

    @cb.function
    def give(self) -> None:
        if self.kind == RESOURCE or self.kind == ANY:
            self.machine.release()
        elif self.kind == CONTAINER:
            self.level.put(1)
        elif self.kind == FRACTIONAL:
            self.tank.put(1.0)
        elif self.kind == STORE:
            self.items.put(1)
        else:
            self.ranked.put(1, 0)


class Greedy(Shared):
    """Greedy uses the unit for 2 and asks for it again at once, five times.
    First and Second arrive at t=1 and t=1.5 and use it for 1."""
    first_at: cb.Output[float]
    second_at: cb.Output[float]
    greedy_done: cb.Output[float]

    @cb.process(priority=1)
    def greedy(self):
        self.fill()
        for _ in range(5):
            self.take()
            cb.hold(2.0)
            self.give()
        self.greedy_done = cb.now()

    @cb.process(priority=1)
    def first(self):
        cb.hold(1.0)
        self.take()
        self.first_at = cb.now()
        cb.hold(1.0)
        self.give()

    @cb.process(priority=1)
    def second(self):
        cb.hold(1.5)
        self.take()
        self.second_at = cb.now()
        cb.hold(1.0)
        self.give()


@pytest.mark.parametrize("kind", KINDS.values(), ids=KINDS.keys())
def test_asking_again_goes_behind_those_waiting(kind):
    model = Greedy()
    model.kind = kind
    out = run(model)
    assert value(out.first_at) == 2.0
    assert value(out.second_at) == 3.0
    assert value(out.greedy_done) == 12.0  # ten of use, two of waiting


class Overtaken(cb.Model):
    """Waiter (request priority 0) is granted the unit at t=2, when Rival asks
    for it at `rank` before Waiter wakes. Late queues behind Waiter."""
    machine: cb.Resource = cb.Resource(capacity=1)
    rank: cb.Param[int] = 0
    waiter_at: cb.Output[float]
    rival_at: cb.Output[float]
    late_at: cb.Output[float]

    @cb.process
    def holder(self):
        self.machine.acquire()
        cb.hold(2.0)
        self.machine.release()
        self.machine.acquire(priority=self.rank)
        self.rival_at = cb.now()
        cb.hold(5.0)
        self.machine.release()

    @cb.process
    def waiter(self):
        cb.hold(1.0)
        self.machine.acquire(priority=0)
        self.waiter_at = cb.now()
        cb.hold(1.0)
        self.machine.release()

    @cb.process
    def late(self):
        cb.hold(1.5)
        self.machine.acquire(priority=0)
        self.late_at = cb.now()
        cb.hold(1.0)
        self.machine.release()


@pytest.mark.parametrize("rank, waiter, late, rival", [
    (-1, 2.0, 3.0, 4.0), (0, 2.0, 3.0, 4.0), (1, 7.0, 8.0, 2.0)])
def test_only_a_higher_priority_takes_a_granted_unit(rank, waiter, late, rival):
    model = Overtaken()
    model.rank = rank
    out = run(model)
    # Overtaken, Waiter keeps its place ahead of Late
    assert [value(out.waiter_at), value(out.late_at), value(out.rival_at)] \
        == [waiter, late, rival]


class Swap(cb.Model):
    """The store is full. Waiter wants to put 2 from t=1. At t=2 Swapper takes
    the 1 and puts a 3 at once: Waiter's 2 goes in first."""
    items: cb.Store[int] = cb.Store(capacity=1)
    order: cb.Output[int] = 0

    @cb.process
    def swapper(self):
        self.items.put(1)
        cb.hold(2.0)
        self.order = self.items.get()
        self.items.put(3)

    @cb.process
    def waiter(self):
        cb.hold(1.0)
        self.items.put(2)

    @cb.process
    def reader(self):
        cb.hold(3.0)
        for _ in range(2):
            self.order = 10 * self.order + self.items.get()


def test_putting_goes_behind_those_waiting_for_space():
    assert value(run(Swap()).order) == 123


STOPPED, INTERRUPTED, TIMED_OUT = range(3)


class Visitor(cb.Model):
    shared: cb.Ref["Leaving"]

    @cb.process
    def visit(self):
        self.shared.visitor = cb.this_process().pointer
        if self.shared.how == TIMED_OUT:
            cb.this_process().timer_set(1.0, 7)
        self.shared.take()
        if self.shared.how != STOPPED:
            self.shared.left_at = cb.now()


class Leaving(Shared):
    """Visitor waits from t=1, Next from t=1.5. Holder gives the unit back at
    t=2, so Visitor is granted it, but leaves at that instant before waking.
    The unit goes to Next, ahead of Holder, who asks for it again."""
    how: cb.Param[int] = STOPPED
    visitor: int = 0
    left_at: cb.Output[float]
    next_at: cb.Output[float]
    holder_at: cb.Output[float]

    @cb.process
    def holder(self):
        self.fill()
        self.take()
        cb.hold(1.0)
        visitor = cb.spawn(Visitor, shared=self)
        cb.hold(1.0)
        self.give()
        if self.how == STOPPED:
            cb.release(visitor)
        elif self.how == INTERRUPTED:
            cb.Process(self.visitor).interrupt(7, 10)
        self.take()
        self.holder_at = cb.now()

    @cb.process
    def next(self):
        cb.hold(1.5)
        self.take()
        self.next_at = cb.now()
        cb.hold(1.0)
        self.give()


@pytest.mark.parametrize("how", [STOPPED, INTERRUPTED, TIMED_OUT],
                         ids=["stopped", "interrupted", "timed_out"])
@pytest.mark.parametrize("kind", KINDS.values(), ids=KINDS.keys())
def test_leaving_after_a_grant_passes_it_on(kind, how):
    model = Leaving()
    model.kind = kind
    model.how = how
    out = run(model)
    assert value(out.next_at) == 2.0
    assert value(out.holder_at) == 3.0


class Preempting(cb.Model):
    """Of two units, Low holds one until t=2 and Victim (priority -5) the
    other. Waiter is granted Low's unit at t=2, when Low preempts one: it gets
    Victim's, not the one granted to Waiter."""
    machine: cb.Resource = cb.Resource(capacity=2)
    waiter_at: cb.Output[float]
    low_at: cb.Output[float]
    victim_signal: cb.Output[int]

    @cb.process
    def low(self):
        self.machine.acquire()
        cb.hold(2.0)
        self.machine.release()
        self.machine.preempt()
        self.low_at = cb.now()

    @cb.process(priority=-5)
    def victim(self):
        self.machine.acquire()
        self.victim_signal = cb.hold(50.0)

    @cb.process
    def waiter(self):
        cb.hold(1.0)
        self.machine.acquire()
        self.waiter_at = cb.now()


def test_preempting_leaves_a_granted_unit_alone():
    out = run(Preempting())
    assert value(out.waiter_at) == 2.0
    assert value(out.low_at) == 2.0
    assert value(out.victim_signal) == -1


class Leftovers(cb.Model):
    """Waiter is granted one of the three units given back at t=2. The other
    two are free for Holder at once."""
    machine: cb.Resource = cb.Resource(capacity=3)
    level: cb.Container = cb.Container(initial=3)
    in_place: cb.Output[int]

    @cb.process
    def holder(self):
        self.machine.acquire(3)
        self.level.get(3)
        cb.hold(2.0)
        self.machine.release(3)
        self.level.put(3)
        self.machine.acquire(2)
        self.level.get(2)
        self.in_place = self.machine.available() + 10 * self.level.level()

    @cb.process
    def waiter(self):
        cb.hold(1.0)
        self.machine.acquire()
        self.level.get(1)


def test_units_nobody_ahead_needs_are_free():
    # Holder ran on without waiting: Waiter has yet to take its units
    assert value(run(Leftovers()).in_place) == 11


class Reranked(Shared):
    """Waiter and Other queue from t=1 and t=1.5 for the unit Holder gives
    back at t=2. Waiter is granted it, and before it wakes its priority
    changes. It takes the unit, unless it is a Resource's and Waiter now ranks
    below Other, which then goes first."""
    priority: cb.Param[int] = 0
    pointer: int = 0
    seq: int = 0
    waiter_seq: cb.Output[int]
    mark_seq: cb.Output[int]
    waiter_at: cb.Output[float]
    other_at: cb.Output[float]

    @cb.event
    def mark(self):
        self.seq += 1
        self.mark_seq = self.seq

    @cb.process(priority=9)
    def holder(self):
        self.fill()
        self.take()
        cb.hold(2.0)
        self.give()
        cb.schedule(self.mark, 0.0)
        cb.Process(self.pointer).priority_set(self.priority)

    @cb.process
    def waiter(self):
        self.pointer = cb.this_process().pointer
        cb.hold(1.0)
        self.take()
        self.waiter_at = cb.now()
        self.seq += 1
        self.waiter_seq = self.seq
        cb.hold(1.0)
        self.give()

    @cb.process
    def other(self):
        cb.hold(1.5)
        self.take()
        self.other_at = cb.now()
        cb.hold(1.0)
        self.give()


@pytest.mark.parametrize("priority", [5, -5])
@pytest.mark.parametrize("kind", KINDS.values(), ids=KINDS.keys())
def test_priority_of_a_granted_process_can_change(kind, priority):
    model = Reranked()
    model.kind = kind
    model.priority = priority
    out = run(model)
    if priority > 0 or kind not in (RESOURCE, ANY):
        assert (value(out.waiter_seq), value(out.mark_seq)) == (1, 2)
        assert (value(out.waiter_at), value(out.other_at)) == (2.0, 3.0)
    else:
        assert (value(out.waiter_seq), value(out.mark_seq)) == (2, 1)
        assert (value(out.waiter_at), value(out.other_at)) == (3.0, 2.0)


class GrantedCondition(cb.Model):
    """The same change to a process that a condition has just woken."""
    ready: bool = False
    gate: cb.Condition
    pointer: int = 0
    passed_at: cb.Output[float]

    @cb.predicate
    def is_ready(self):
        return self.ready

    @cb.process
    def waiter(self):
        self.pointer = cb.this_process().pointer
        self.gate.wait_until(self.is_ready)
        self.passed_at = cb.now()

    @cb.process
    def opener(self):
        cb.hold(2.0)
        self.ready = True
        self.gate.signal()
        cb.Process(self.pointer).priority_set(5)


def test_priority_of_a_process_woken_by_a_condition_can_change():
    assert value(run(GrantedCondition()).passed_at) == 2.0


class EmptyPut(cb.Model):
    level: cb.Container = cb.Container(initial=2)
    after: cb.Output[int]

    @cb.process
    def go(self):
        self.level.put(0)
        self.level.get(0)
        self.after = self.level.level()


def test_putting_nothing_does_nothing():
    assert value(run(EmptyPut()).after) == 2


class Several(Shared):
    """First waits from t=1. At t=2 Maker gives two, and Second asks before
    First has woken. There is one for each."""
    first_at: cb.Output[float]
    second_at: cb.Output[float]

    @cb.process(priority=9)
    def maker(self):
        self.fill()
        self.take()
        cb.hold(2.0)
        self.give()
        self.give()

    @cb.process
    def first(self):
        cb.hold(1.0)
        self.take()
        self.first_at = cb.now()

    @cb.process(priority=5)
    def second(self):
        cb.hold(2.0)
        self.take()
        self.second_at = cb.now()


STOCKS = [kind for kind in KINDS if kind not in ("resource", "acquire_any")]


@pytest.mark.parametrize("kind", STOCKS)
def test_what_is_left_goes_to_the_next(kind):
    model = Several()
    model.kind = KINDS[kind]
    out = run(model)
    assert (value(out.first_at), value(out.second_at)) == (2.0, 2.0)


class Snatched(Shared):
    """At t=2 an event gives one, which Waiter is granted, and takes it before
    Waiter wakes. Waiter gets the one given at t=3."""
    waiter_at: cb.Output[float]

    @cb.event
    def snatch(self):
        self.give()
        self.take()

    @cb.event
    def provide(self):
        self.give()

    @cb.process
    def waiter(self):
        self.fill()
        self.take()
        cb.schedule(self.snatch, 2.0)
        cb.schedule(self.provide, 3.0)
        self.take()
        self.waiter_at = cb.now()


@pytest.mark.parametrize("kind", STOCKS)
def test_an_event_takes_what_is_there(kind):
    model = Snatched()
    model.kind = KINDS[kind]
    assert value(run(model).waiter_at) == 3.0
