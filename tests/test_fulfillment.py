"""The large benchmark must exercise the whole network on every run."""

import numpy as np

import cimba as cb
from benchmark.fulfillment import configure, validate
from cimba.compiler import ensure
from cimba.schema import ClassSchema


def test_fulfillment_conserves_parcels_across_workers_and_full_replay():
    model, window, outputs = configure(16)
    experiment = cb.Experiment(model, window=window, replications=4, seed=42)
    one = experiment.run(workers=1, on_failure="raise")
    many = experiment.run(workers=4, on_failure="raise")
    validate(model, one)
    validate(model, many)
    for owner, name in outputs:
        np.testing.assert_array_equal(getattr(one[owner], name), getattr(many[owner], name))
    for lanes in (model.lanes[::2], model.lanes[1::2]):
        assert sum(one[lane].delivered.values.sum() for lane in lanes) > 0
        assert sum(one[lane].retries.values.sum() for lane in lanes) > 0
    assert (one[model].overflow_uses.values > 0).all()
    assert (one[model].reworks.values > 0).all()
    assert many.meta.compile.misses == 0

    # Freeze one replication across all 67 input slots. The model includes
    # dynamic parcels, competing processes and calls through carrier refs.
    rep = 2
    for field in ("gaps", "attributes", "service"):
        setattr(model, field, getattr(one[model], field).realization(0, rep))
    for lane in model.lanes:
        lane.road = one[lane].road.realization(0, rep)
        lane.attempt = one[lane].attempt.realization(0, rep)
    replay = cb.Experiment(model, window=window, seeds=one.seeds[0, rep:rep + 1])
    repeated = replay.run(workers=1, on_failure="raise")
    validate(model, repeated)
    assert repeated.meta.compile.misses == 0
    for owner, name in outputs:
        assert getattr(repeated[owner], name)[0, 0] == getattr(one[owner], name)[0, rep]


def test_carriers_share_inherited_entries_and_keep_distinct_policy_code():
    model, window, _ = configure(3)
    result = cb.Experiment(model, window=window, seed=42).run(workers=1, on_failure="raise")
    validate(model, result)
    entries = [ensure(ClassSchema.of(type(lane))).entries for lane in model.lanes]
    for name in ("traffic", "full", "score", "send", "receive", "load", "start_day", "summarize"):
        assert len({table[name] for table in entries}) == 1, name
    for name in ("price", "transit"):
        assert len({table[name] for table in entries}) == len(model.lanes), name
